from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from autoresearch.agent_adapter import AgentAdapter
from autoresearch.config import AblationConfig, Config, SearchConfig
from autoresearch.db import Store, population
from autoresearch.log import emit
from autoresearch.metrics import Direction, is_better, signed_improvement
from autoresearch.task import EnsembleResult, Task, evaluate_task_ensemble


VALID_ACTIONS = frozenset({"seed", "deepen", "transfer", "pivot", "ensemble_polish"})

DIRECTOR_SYSTEM_PROMPT = """You are the Portfolio Director of an autonomous ML research system operating under a tight evaluation budget (typically <= 30 full CV evaluations) with a strong coding agent.

You control the entire portfolio across active tracks. Your job is to maximize the FINAL ENSEMBLE OOF score (and single-model quality) on the task's true evaluation metric within the remaining budget.

Available actions in `work_orders`:
- `seed`: Opening Phase-1 build from baseline with a distinct, genuine standalone model paradigm (`paradigm` required; gets a 2-round grace window so it does NOT need to beat baseline on round 1 or wrap baseline P1).
- `deepen`: Focused single-hypothesis improvement on a track's current champion (`parent_id`).
- `transfer`: Asymmetric cross-track transfer — graft a specific feature, preprocessing step, loss, or post-processing idea from `partner_id` (often the global leader) into `track_id`'s `parent_id` WITHOUT replacing `track_id`'s model family.
- `pivot`: Clean restart of a stagnant / 0%-weight / redundant track back to baseline under a brand-new orthogonal standalone `paradigm` (gets a 2-round grace window to establish and tune the new paradigm without wrapping P1). Only use when `remaining >= 5` and `grace_remaining == 0`.
- `ensemble_polish`: Phase-3 targeted iteration to fix the current ensemble's worst high-volume residual slices or add orthogonal ensemble diversity.

You may also list redundant dead tracks in `prune_tracks` (respecting the active-track diversity floor) to concentrate remaining budget on higher-ROI tracks.

Core principles:
1. Diagnose from actual champion code, task-native ensemble weights, LOO drops, pairwise OOF correlations, runtime share, and sample-weighted slice impacts. Never optimize tiny rare slices (`<3%` share).
2. Break weak-track quarantine: if one track pulls ahead early, actively issue `transfer` orders from the leader's best ideas into lagging orthogonal tracks so they close the metric gap while staying diverse.
3. Enforce runtime discipline: if a track consistently exceeds `soft_runtime_s` without strong ensemble LOO contribution, either simplify/speed it up, pivot it to a faster orthogonal family, or prune it.
4. Keep every `goal` concrete, single-focus, and grounded in exact code/evidence (2-4 sentences). Never assign two work orders to the same track in one batch, and never assign an inflight track.

Return ONLY a valid JSON object matching the requested schema (no prose outside JSON)."""


@dataclass(frozen=True)
class Route:
    island: int
    generation: int
    parent_id: int
    partner_id: int | None
    tier: str
    reason: str
    work_order_id: int | None = None


def _slice_metric_key(entry: dict) -> str | None:
    for key, value in entry.items():
        if key in {"count", "pred_count", "exact_acc", "mean_pred", "delta_vs_parent", "mae_delta_vs_parent"}:
            continue
        if isinstance(value, (int, float)):
            return key
    return None


def _slice_direction(metric_key: str, task_direction: Direction) -> Direction:
    if metric_key in {"mae", "rmse", "rmsle", "mse", "logloss"}:
        return Direction.MINIMIZE
    return task_direction


def _filter_tiny_slices(items: list[dict]) -> list[dict]:
    """Filter out tiny tail slices (count < 50 and share < 0.03) when larger slices exist."""
    if not items:
        return []
    substantial = [item for item in items if not (item["count"] < 50 and item["share"] < 0.03)]
    return substantial if substantial else items


def slice_comparison(
    store: Store,
    track_champions: list[dict],
    direction: Direction,
    *,
    limit: int = 8,
) -> list[dict]:
    """Rank cross-track slice metric spreads by sample-weighted impact (spread * share)."""
    loaded: list[tuple[int, dict]] = []
    for item in track_champions:
        diag_path = item.get("diagnostics_path")
        if not diag_path:
            continue
        path = store.root / diag_path
        if not path.is_file():
            continue
        try:
            slices = json.loads(path.read_text()).get("slices")
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(slices, dict):
            loaded.append((int(item["track_id"]), slices))
    if len(loaded) < 2:
        return []

    rows: list[dict] = []
    first_slices = loaded[0][1]
    for group, buckets in first_slices.items():
        if not isinstance(buckets, dict):
            continue
        group_total = sum(
            int(b.get("count") or 0) for b in buckets.values() if isinstance(b, dict)
        )
        for name, ref_entry in buckets.items():
            if not isinstance(ref_entry, dict):
                continue
            mkey = _slice_metric_key(ref_entry)
            if mkey is None:
                continue
            count = int(ref_entry.get("count") or 0)
            if count <= 0:
                continue
            share = count / group_total if group_total > 0 else 0.0
            vals: dict[int, float] = {}
            for tid, sl in loaded:
                entry = sl.get(group, {}).get(name)
                if isinstance(entry, dict) and isinstance(entry.get(mkey), (int, float)):
                    vals[tid] = float(entry[mkey])
            if len(vals) < 2:
                continue
            sdir = _slice_direction(mkey, direction)
            best_tid = min(vals, key=lambda t: sdir.sign * vals[t])
            worst_tid = max(vals, key=lambda t: sdir.sign * vals[t])
            spread = abs(vals[worst_tid] - vals[best_tid])
            if spread <= 1e-6:
                continue
            rows.append({
                "slice": f"{group}/{name}",
                "metric": mkey,
                "count": count,
                "share": round(share, 4),
                "spread": round(spread, 5),
                "impact": round(spread * share, 6),
                "best_track": best_tid,
                "best_val": round(vals[best_tid], 5),
                "worst_track": worst_tid,
                "worst_val": round(vals[worst_tid], 5),
                "by_track": {f"T{t}": round(v, 5) for t, v in sorted(vals.items())},
            })
    filtered = _filter_tiny_slices(rows)
    filtered.sort(key=lambda item: (-item["impact"], -item["spread"], item["slice"]))
    return filtered[:limit]


def partner_slice_gaps(
    parent_diag: dict | None,
    partner_diag: dict | None,
    direction: Direction,
    *,
    limit: int = 5,
) -> list[dict]:
    """Return high-volume slices where partner materially outperforms parent."""
    if not isinstance(parent_diag, dict) or not isinstance(partner_diag, dict):
        return []
    p_slices = parent_diag.get("slices")
    q_slices = partner_diag.get("slices")
    if not isinstance(p_slices, dict) or not isinstance(q_slices, dict):
        return []
    gaps: list[dict] = []
    for group, buckets in p_slices.items():
        if not isinstance(buckets, dict) or not isinstance(q_slices.get(group), dict):
            continue
        group_total = sum(
            int(b.get("count") or 0) for b in buckets.values() if isinstance(b, dict)
        )
        for name, p_entry in buckets.items():
            q_entry = q_slices[group].get(name)
            if not isinstance(p_entry, dict) or not isinstance(q_entry, dict):
                continue
            mkey = _slice_metric_key(p_entry)
            if mkey is None:
                continue
            p_val, q_val = p_entry.get(mkey), q_entry.get(mkey)
            if not isinstance(p_val, (int, float)) or not isinstance(q_val, (int, float)):
                continue
            count = int(p_entry.get("count") or 0)
            if count <= 0:
                continue
            share = count / group_total if group_total > 0 else 0.0
            sdir = _slice_direction(mkey, direction)
            advantage = signed_improvement(float(q_val), float(p_val), sdir)
            if advantage <= 1e-6:
                continue
            gaps.append({
                "slice": f"{group}/{name}",
                "metric": mkey,
                "count": count,
                "share": round(share, 4),
                "parent": round(float(p_val), 5),
                "partner": round(float(q_val), 5),
                "partner_advantage": round(advantage, 5),
                "impact": round(advantage * share, 6),
            })
    filtered = _filter_tiny_slices(gaps)
    filtered.sort(key=lambda item: (-item["impact"], -item["partner_advantage"], item["slice"]))
    return filtered[:limit]


def ensemble_weak_slices(ens_diag: dict | None, direction: Direction, *, limit: int = 6) -> list[dict]:
    """Identify the highest-impact weak slices of the current blended ensemble."""
    if not isinstance(ens_diag, dict):
        return []
    slices = ens_diag.get("slices")
    overall = ens_diag.get("primary_metric")
    if not isinstance(slices, dict) or not isinstance(overall, (int, float)):
        return []
    items: list[dict] = []
    for group, buckets in slices.items():
        if not isinstance(buckets, dict):
            continue
        group_total = sum(
            int(b.get("count") or 0) for b in buckets.values() if isinstance(b, dict)
        )
        for name, entry in buckets.items():
            if not isinstance(entry, dict):
                continue
            mkey = _slice_metric_key(entry)
            if mkey is None or not isinstance(entry.get(mkey), (int, float)):
                continue
            count = int(entry.get("count") or 0)
            if count <= 0:
                continue
            share = count / group_total if group_total > 0 else 0.0
            val = float(entry[mkey])
            sdir = _slice_direction(mkey, direction)
            # Excess error relative to overall when on the same metric, else raw error severity.
            if sdir is direction and mkey not in {"mae"}:
                gap = max(0.0, sdir.sign * (val - float(overall)))
                impact = gap * share
            else:
                gap = val if sdir is Direction.MINIMIZE else max(0.0, 1.0 - val)
                impact = gap * share
            items.append({
                "slice": f"{group}/{name}",
                "metric": mkey,
                "count": count,
                "share": round(share, 4),
                "value": round(val, 5),
                "impact": round(impact, 6),
            })
    filtered = _filter_tiny_slices(items)
    filtered.sort(key=lambda item: (-item["impact"], item["slice"]))
    return filtered[:limit]


def _full_code(path: Path, max_chars: int = 12_000) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n# ... truncated {len(text) - max_chars} chars (file exceeds {max_chars} chars) ...\n"


def _campaign_phase(completed: int, remaining_to_schedule: int, search: SearchConfig) -> str:
    opening_target = min(search.islands, search.max_evaluations)
    if completed < opening_target:
        return "phase1_opening"
    polish_window = max(4, search.max_evaluations // 5)
    if remaining_to_schedule <= polish_window:
        return "phase3_polish"
    return "phase2_adaptive"


def _load_oof_candidates(store: Store, rows: list) -> list[dict]:
    cands: list[dict] = []
    for row in rows:
        if not row["oof_path"]:
            continue
        path = store.root / row["oof_path"]
        if not path.is_file():
            continue
        oof = np.load(path, allow_pickle=False).astype(np.float64, copy=False)
        cands.append({
            "program_id": int(row["id"]),
            "island": row["island"],
            "oof": oof,
            "primary_metric": float(row["primary_metric"]) if row["primary_metric"] is not None else None,
        })
    return cands


def _evaluate_portfolio_ensemble(
    store: Store, task: Task, data: object | None, *, include_archive: bool = True,
) -> tuple[EnsembleResult | None, list[dict]]:
    if data is None:
        return None, []
    rows = store.archive_ensemble_pool() if include_archive else store.current_track_champions()
    cands = _load_oof_candidates(store, rows)
    if not cands:
        return None, []
    try:
        ens = evaluate_task_ensemble(task, data, cands)
    except Exception:
        return None, cands
    return ens, cands


def _collect_portfolio_snapshot(
    store: Store, config: Config, task: Task, data: object | None,
) -> dict:
    direction = task.direction
    search = config.search
    counts = store.job_counts()
    completed = counts["done"]
    remaining_to_schedule = max(0, search.max_evaluations - counts["total"])
    inflight = store.inflight_tracks()
    phase = _campaign_phase(completed, remaining_to_schedule, search)

    baseline = store.baseline()
    winner = store.winner() if baseline is not None else None
    ens, _ = _evaluate_portfolio_ensemble(store, task, data, include_archive=True)
    ens_diag = None
    if ens is not None and len(ens.weights) >= 2 and task.ensemble_diagnostics is not None and data is not None:
        try:
            ens_diag = task.ensemble_diagnostics(data, ens.blended_oof)
        except Exception:
            ens_diag = None

    with store.connection() as conn:
        tracks = conn.execute("SELECT * FROM islands ORDER BY id").fetchall()
        done_jobs = conn.execute(
            """SELECT j.*, b.axis AS b_axis, b.hypothesis AS b_hyp, b.rationale AS b_rat,
                      p.id AS prog_id, p.primary_metric AS p_metric, p.fold_std AS p_std
               FROM jobs j
               LEFT JOIN beliefs b ON b.job_id = j.id
               LEFT JOIN programs p ON p.job_id = j.id
               WHERE j.state='done'
               ORDER BY j.finished_order"""
        ).fetchall()

        total_eval_runtime = 0.0
        track_runtimes: dict[int, list[float]] = {}
        track_gen_evals: dict[tuple[int, int], int] = {}
        track_total_evals: dict[int, int] = {}
        ledger: list[dict] = []
        for job in done_jobs:
            tid = int(job["island"])
            gen = int(job["generation"] or 0)
            res = json.loads(job["result"]) if job["result"] else {}
            dur = float(res.get("duration_s") or 0.0)
            total_eval_runtime += dur
            track_runtimes.setdefault(tid, []).append(dur)
            track_gen_evals[(tid, gen)] = track_gen_evals.get((tid, gen), 0) + 1
            track_total_evals[tid] = track_total_evals.get(tid, 0) + 1
            ledger.append({
                "job_id": int(job["id"]),
                "track_id": tid,
                "generation": gen,
                "action": job["reason"] or "deepen",
                "parent_id": job["parent_id"],
                "partner_id": job["partner_id"],
                "program_id": job["prog_id"],
                "status": job["status"],
                "disposition": res.get("disposition", "keep" if job["accepted"] else "revert"),
                "metric": round(float(job["p_metric"]), 5) if job["p_metric"] is not None else None,
                "duration_s": round(dur, 1),
                "axis": job["b_axis"] or "",
                "hypothesis": (job["b_hyp"] or "")[:140],
            })

        active_track_info: list[dict] = []
        retired_track_info: list[dict] = []
        for tr in tracks:
            tid = int(tr["id"])
            gen = int(tr["generation"])
            pop = population(conn, tr, direction)
            best_in_gen = next((p for p in pop if p["id"] != tr["seed_id"]), None)
            champ = best_in_gen if best_in_gen is not None else pop[0]
            diag = {}
            if champ["diagnostics_path"]:
                dpath = store.root / champ["diagnostics_path"]
                if dpath.is_file():
                    try:
                        diag = json.loads(dpath.read_text())
                    except json.JSONDecodeError:
                        diag = {}
            durs = track_runtimes.get(tid, [])
            avg_rt = sum(durs) / len(durs) if durs else 0.0
            rt_share = (sum(durs) / total_eval_runtime) if total_eval_runtime > 0 else 0.0
            cid = int(champ["id"])
            info = {
                "track_id": tid,
                "status": tr["status"],
                "generation": gen,
                "paradigm": tr["paradigm"] or "",
                "grace_remaining": int(tr["grace_remaining"] or 0),
                "stagnation": int(tr["stagnation"] or 0),
                "last_status": tr["last_status"],
                "inflight": tid in inflight,
                "evals_in_gen": track_gen_evals.get((tid, gen), 0),
                "total_evals": track_total_evals.get(tid, 0),
                "has_non_seed": best_in_gen is not None,
                "champion_id": cid,
                "solution_path": champ["solution_path"],
                "diagnostics_path": champ["diagnostics_path"],
                "primary_metric": float(champ["primary_metric"]) if champ["primary_metric"] is not None else None,
                "fold_std": float(champ["fold_std"]) if champ["fold_std"] is not None else None,
                "overfit_gap": diag.get("overfit_gap"),
                "objective": float(champ["objective"]) if champ["objective"] is not None else None,
                "avg_runtime_s": round(avg_rt, 1),
                "runtime_share_pct": round(100.0 * rt_share, 1),
                "ensemble_weight": round(float(ens.weights.get(cid, 0.0)), 4) if ens is not None else 0.0,
                "loo_drop": round(float(ens.loo_drops.get(cid, 0.0)), 5) if ens is not None else 0.0,
            }
            if tr["status"] == "active":
                active_track_info.append(info)
            else:
                retired_track_info.append(info)

    available_tracks = [t["track_id"] for t in active_track_info if not t["inflight"]]
    return {
        "phase": phase,
        "completed": completed,
        "total_jobs": counts["total"],
        "inflight_count": counts["inflight"],
        "max_evaluations": search.max_evaluations,
        "remaining_to_schedule": remaining_to_schedule,
        "inflight_tracks": sorted(inflight),
        "available_tracks": available_tracks,
        "baseline": dict(baseline) if baseline is not None else None,
        "winner": dict(winner) if winner is not None else None,
        "active_tracks": active_track_info,
        "retired_tracks": retired_track_info,
        "ensemble": ens,
        "ensemble_diag": ens_diag,
        "slices": slice_comparison(store, [t for t in active_track_info if t["has_non_seed"]], direction),
        "ledger": ledger,
    }


def _desired_batch_size(snapshot: dict, search: SearchConfig) -> int:
    remaining = snapshot["remaining_to_schedule"]
    available = len(snapshot["available_tracks"])
    if remaining <= 0 or available <= 0:
        return 0
    if snapshot["phase"] == "phase1_opening":
        return min(remaining, available, search.islands)
    return min(remaining, available, max(1, search.num_evaluators))


def build_director_prompt(
    store: Store, config: Config, task: Task, snapshot: dict, batch_size: int,
) -> str:
    search = config.search
    direction = task.direction
    program_md = task.program_md_path.read_text(encoding="utf-8", errors="replace").strip()
    if len(program_md) > 3500:
        program_md = program_md[:3500] + "\n..."

    baseline = snapshot["baseline"]
    winner = snapshot["winner"]
    min_active = 3 if (search.islands >= 3 and snapshot["phase"] != "phase3_polish") else min(2, search.islands)

    parts = [
        f"# Portfolio Director Decision ({snapshot['phase']})",
        f"- task: {task.name} | metric: {task.metric_name} ({direction.value})",
        f"- progress: {snapshot['completed']}/{search.max_evaluations} evaluated | "
        f"{snapshot['remaining_to_schedule']} jobs left to schedule | islands: {search.islands}",
        f"- requested batch_size: {batch_size} work order(s)",
        f"- available_tracks (assignable now): {snapshot['available_tracks']}",
        f"- inflight_tracks (DO NOT assign or prune): {snapshot['inflight_tracks']}",
        f"- soft_runtime_s: {search.soft_runtime_s}s (hard timeout: {config.execution.timeout_s}s)",
        f"- diversity floor: keep at least {min_active} active track(s)",
        "",
        "## Task Specification (program.md)",
        program_md,
    ]

    if baseline is not None:
        parts.extend([
            "",
            f"## Baseline & Current Global Best",
            f"- Baseline: P{baseline['id']} {task.metric_name}={baseline['primary_metric']:.5f} "
            f"(fold_std={baseline['fold_std']:.4f})",
        ])
        if winner is not None:
            parts.append(
                f"- Global Winner: P{winner['id']} (T{winner['island']} gen{winner['generation']}) "
                f"{task.metric_name}={winner['primary_metric']:.5f} (fold_std={winner['fold_std']:.4f})"
            )

    if snapshot["phase"] == "phase1_opening":
        base_code = _full_code(store.root / baseline["solution_path"], max_chars=8_000) if baseline is not None else ""
        parts.extend([
            "",
            "## Baseline Solution Source (P1)",
            "```python",
            base_code,
            "```",
            "",
            "## Phase-1 Opening Tournament Instructions",
            f"Issue exactly {batch_size} `seed` work orders (one per track in {snapshot['available_tracks']}) "
            f"starting from baseline P{baseline['id']}. Assign genuinely orthogonal, well-engineered standalone "
            "model families / representations across tracks (e.g., strong distinct GBDT paradigms such as LightGBM / "
            "XGBoost with task-aligned objectives like ordinal/quantile/Huber, neural/MLP/ResNet or linear/ridge/splines, "
            "or domain-specific structural models) so the portfolio starts with maximum ensemble diversity. "
            "Each track starts with a 2-round grace window, so seeds do NOT need to wrap P1 or beat baseline on round 1 — "
            "build clean standalone foundations that can be deepened in Phase 2.",
        ])
    else:
        ens: EnsembleResult | None = snapshot["ensemble"]
        if ens is not None:
            parts.extend([
                "",
                "## Task-Native Ensemble Status (Archive Pool)",
                f"- Best single: P{ens.best_single_id} {task.metric_name}={ens.best_single_metric:.5f}",
                f"- Current ensemble: {task.metric_name}={ens.ensemble_metric:.5f} "
                f"(gain={ens.gain:+.5f}, active_members={len(ens.weights)})",
                "- Member weights & LOO drops: " + json.dumps([
                    {
                        "program_id": pid,
                        "weight": round(w, 4),
                        "single_metric": round(ens.single_metrics.get(pid, 0.0), 5),
                        "loo_drop": round(ens.loo_drops.get(pid, 0.0), 5),
                    }
                    for pid, w in sorted(ens.weights.items(), key=lambda kv: -kv[1])
                ]),
            ])
            if ens.pairwise_corr:
                high_corr = [p for p in ens.pairwise_corr if abs(float(p["corr"])) >= 0.90]
                shown = high_corr if high_corr else ens.pairwise_corr[:10]
                parts.append("- Pairwise OOF error correlations: " + json.dumps(shown))

        if snapshot["ensemble_diag"] is not None:
            weak = ensemble_weak_slices(snapshot["ensemble_diag"], direction)
            if weak:
                parts.extend([
                    "",
                    "## Current Ensemble Weakest High-Volume Slices (Phase-3 Polish Targets)",
                    json.dumps(weak, indent=2),
                ])

        if snapshot["slices"]:
            parts.extend([
                "",
                "## Cross-Track Slice Comparison (Ranked by Sample-Weighted Impact)",
                json.dumps(snapshot["slices"], indent=2),
            ])

        parts.extend(["", "## Active Tracks & Full Champion Source"])
        for t in snapshot["active_tracks"]:
            header = (
                f"### Track {t['track_id']} (gen={t['generation']}, paradigm={t['paradigm'] or 'unassigned'}, "
                f"champ=P{t['champion_id']}, {task.metric_name}={t['primary_metric']:.5f}, "
                f"fold_std={t['fold_std']:.4f}, overfit={t['overfit_gap']}, "
                f"ens_w={t['ensemble_weight']:.3f}, loo_drop={t['loo_drop']:.5f}, "
                f"stagnation={t['stagnation']}, grace={t['grace_remaining']}, "
                f"evals_in_gen={t['evals_in_gen']}, total_evals={t['total_evals']}, "
                f"avg_rt={t['avg_runtime_s']}s, rt_share={t['runtime_share_pct']}%"
                f"{', INFLIGHT' if t['inflight'] else ''})"
            )
            code = _full_code(store.root / t["solution_path"], max_chars=12_000)
            parts.extend([header, "```python", code, "```"])

        if snapshot["retired_tracks"]:
            parts.extend([
                "",
                "## Retired Tracks (historical champions remain in archive ensemble pool)",
                json.dumps([
                    {
                        "track_id": t["track_id"],
                        "paradigm": t["paradigm"],
                        "champion_id": t["champion_id"],
                        "primary_metric": t["primary_metric"],
                        "ensemble_weight": t["ensemble_weight"],
                    }
                    for t in snapshot["retired_tracks"]
                ]),
            ])

        if snapshot["ledger"]:
            parts.extend(["", "## Compact Experiment Ledger (All Completed Jobs)"])
            for row in snapshot["ledger"]:
                partner_s = f"+P{row['partner_id']}" if row["partner_id"] is not None else ""
                m_s = f"{row['metric']:.5f}" if row["metric"] is not None else "n/a"
                parts.append(
                    f"- J{row['job_id']} T{row['track_id']} g{row['generation']} {row['action']} "
                    f"par=P{row['parent_id']}{partner_s} -> {row['status']}/{row['disposition']} "
                    f"{task.metric_name}={m_s} ({row['duration_s']}s) [{row['axis']}] {row['hypothesis']}"
                )

    parts.extend([
        "",
        "## Required JSON Output Schema",
        "Return ONLY valid JSON matching:",
        "```json",
        json.dumps({
            "portfolio_assessment": "2-3 sentence diagnosis of current portfolio diversity, bottlenecks, and runtime.",
            "global_lessons": ["concise empirical lesson grounded in observed OOF/slice evidence"],
            "prune_tracks": [],
            "work_orders": [
                {
                    "action": "seed" if snapshot["phase"] == "phase1_opening" else "deepen",
                    "track_id": snapshot["available_tracks"][0],
                    "parent_id": int(baseline["id"]) if snapshot["phase"] == "phase1_opening" else int(snapshot["active_tracks"][0]["champion_id"]),
                    "partner_id": None,
                    "paradigm": "Distinct model family name (required for seed/pivot)",
                    "goal": "Concrete single-focus engineering directive grounded in code & slice evidence.",
                    "runtime_budget_s": search.soft_runtime_s,
                }
            ],
        }, indent=2),
        "```",
        f"IMPORTANT: Emit exactly {batch_size} work_orders targeting distinct track_ids from {snapshot['available_tracks']}.",
    ])
    return "\n".join(parts)


def parse_director_json(text: str) -> dict:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start:end + 1]
    try:
        raw = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Director output is not valid JSON object: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Director output must be a valid JSON object")

    assessment = str(raw.get("portfolio_assessment") or "").strip()
    lessons = [str(item).strip() for item in (raw.get("global_lessons") or []) if str(item).strip()][:6]
    prune_raw = raw.get("prune_tracks") or []
    prune_tracks: list[dict] = []
    if isinstance(prune_raw, list):
        for item in prune_raw:
            if isinstance(item, dict) and item.get("track_id") is not None:
                try:
                    tid = int(item["track_id"])
                except (TypeError, ValueError):
                    continue
                prune_tracks.append({
                    "track_id": tid,
                    "reason": str(item.get("reason") or "redundant/low-ROI track").strip(),
                })
    orders_raw = raw.get("work_orders") or []
    if not isinstance(orders_raw, list):
        raise ValueError("Director output work_orders must be a list")
    work_orders: list[dict] = []
    for item in orders_raw:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").strip().lower()
        if action not in VALID_ACTIONS:
            continue
        try:
            track_id = int(item["track_id"])
        except (KeyError, TypeError, ValueError):
            continue
        parent_id = item.get("parent_id")
        try:
            parent_id = int(parent_id) if parent_id is not None else None
        except (TypeError, ValueError):
            parent_id = None
        partner_id = item.get("partner_id")
        try:
            partner_id = int(partner_id) if partner_id is not None else None
        except (TypeError, ValueError):
            partner_id = None
        rt = item.get("runtime_budget_s")
        try:
            rt = int(rt) if rt is not None else None
        except (TypeError, ValueError):
            rt = None
        goal = str(item.get("goal") or "").strip()
        if not goal:
            continue
        work_orders.append({
            "action": action,
            "track_id": track_id,
            "parent_id": parent_id,
            "partner_id": partner_id,
            "paradigm": str(item.get("paradigm") or "").strip() or None,
            "goal": goal,
            "runtime_budget_s": rt,
        })
    return {
        "portfolio_assessment": assessment,
        "global_lessons": lessons,
        "prune_tracks": prune_tracks,
        "work_orders": work_orders,
    }


def _fallback_work_orders(
    store: Store,
    config: Config,
    task: Task,
    snapshot: dict,
    batch_size: int,
    *,
    exclude_tracks: set[int] | None = None,
) -> list[dict]:
    """Deterministic UCB + asymmetric-transfer + pivot policy (powers --no-planning & API fallback)."""
    search = config.search
    enable_planning = config.ablation.enable_planning
    excluded = set(exclude_tracks or ()) | set(snapshot["inflight_tracks"])
    baseline = snapshot["baseline"]
    baseline_id = int(baseline["id"])
    winner = snapshot["winner"]
    winner_id = int(winner["id"]) if winner is not None else baseline_id
    winner_track = winner["island"] if winner is not None else None
    remaining = snapshot["remaining_to_schedule"]
    phase = snapshot["phase"]

    candidates = [t for t in snapshot["active_tracks"] if t["track_id"] not in excluded]
    if not candidates or batch_size <= 0:
        return []

    if phase == "phase1_opening":
        default_paradigms = [
            "Gradient boosted decision trees (LightGBM/XGBoost) with rich engineered features",
            "Regularized linear / spline / target-encoded tabular representation model",
            "Alternative gradient boosting family (CatBoost / HistGradientBoosting) with distinct loss/encoding",
            "Neural MLP / residual tabular network or kNN/kernel distance-weighted residual model",
        ]
        orders: list[dict] = []
        for t in candidates[:batch_size]:
            tid = t["track_id"]
            paradigm = default_paradigms[tid % len(default_paradigms)] if enable_planning else None
            goal = (
                f"Build a strong initial solution for track {tid} from baseline P{baseline_id}"
                + (f" using paradigm: {paradigm}." if paradigm else ".")
            )
            orders.append({
                "action": "seed",
                "track_id": tid,
                "parent_id": baseline_id,
                "partner_id": None,
                "paradigm": paradigm,
                "goal": goal,
                "runtime_budget_s": search.soft_runtime_s,
            })
        return orders

    # Rank available tracks: prioritize grace-window tracks, then ensemble weight + quality + UCB exploration.
    direction = task.direction
    metrics = [t["primary_metric"] for t in candidates if t["primary_metric"] is not None]
    best_m = min(metrics) if (metrics and direction is Direction.MINIMIZE) else (max(metrics) if metrics else 0.0)
    worst_m = max(metrics) if (metrics and direction is Direction.MINIMIZE) else (min(metrics) if metrics else 1.0)
    span = max(abs(best_m - worst_m), 1e-6)

    def ucb_score(t: dict) -> tuple[int, float, int]:
        grace_boost = 1 if t["grace_remaining"] > 0 else 0
        m = t["primary_metric"] if t["primary_metric"] is not None else worst_m
        quality = 1.0 - abs(m - best_m) / span
        ens_bonus = 0.6 * float(t["ensemble_weight"])
        explore = 0.5 / math.sqrt(t["total_evals"] + 1.0)
        stag_penalty = 0.15 * float(t["stagnation"]) if t["ensemble_weight"] == 0.0 else 0.05 * float(t["stagnation"])
        return (grace_boost, quality + ens_bonus + explore - stag_penalty, -t["track_id"])

    ranked = sorted(candidates, key=ucb_score, reverse=True)
    orders = []
    for t in ranked[:batch_size]:
        tid = t["track_id"]
        champ_id = int(t["champion_id"])
        is_leader_track = (winner_track == tid)
        can_pivot = (
            enable_planning
            and not is_leader_track
            and t["grace_remaining"] == 0
            and t["evals_in_gen"] >= 2
            and remaining >= 5
            and t["stagnation"] >= search.pivot_stagnation_threshold
            and t["ensemble_weight"] == 0.0
        )
        can_transfer = (
            enable_planning
            and not is_leader_track
            and winner is not None
            and winner_id != champ_id
            and winner["oof_path"] is not None
            and t["has_non_seed"]
            and t["stagnation"] >= 2
        )
        if can_pivot:
            new_paradigm = f"Orthogonal restart gen{t['generation'] + 1} (fast diverse model family)"
            orders.append({
                "action": "pivot",
                "track_id": tid,
                "parent_id": baseline_id,
                "partner_id": None,
                "paradigm": new_paradigm,
                "goal": (
                    f"Pivot track {tid} cleanly from baseline P{baseline_id} into a genuinely distinct, "
                    f"fast model paradigm uncorrelated with leader P{winner_id}."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
        elif can_transfer:
            orders.append({
                "action": "transfer",
                "track_id": tid,
                "parent_id": champ_id,
                "partner_id": winner_id,
                "paradigm": None,
                "goal": (
                    f"Inspect leader P{winner_id} and transfer its highest-impact feature engineering, "
                    f"preprocessing, or calibration ideas into track {tid}'s champion P{champ_id} "
                    "while preserving track diversity."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
        elif phase == "phase3_polish" and enable_planning:
            orders.append({
                "action": "ensemble_polish",
                "track_id": tid,
                "parent_id": champ_id,
                "partner_id": None,
                "paradigm": None,
                "goal": (
                    f"Improve track {tid} (parent P{champ_id}) targeting the current ensemble's weakest "
                    "high-volume slices while keeping validation variance and runtime low."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
        else:
            orders.append({
                "action": "deepen",
                "track_id": tid,
                "parent_id": champ_id,
                "partner_id": None,
                "paradigm": None,
                "goal": (
                    f"Propose a focused, high-leverage improvement over P{champ_id} on track {tid} "
                    "grounded in validation slice diagnostics."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
    return orders


def apply_director_decision(
    store: Store,
    config: Config,
    task: Task,
    snapshot: dict,
    parsed: dict,
    batch_size: int,
    *,
    plan_id: int | None,
) -> list[dict]:
    """Validate LLM decision against deterministic guardrails, execute prunes/pivots, and queue orders."""
    search = config.search
    baseline_id = int(snapshot["baseline"]["id"])
    winner = snapshot["winner"]
    winner_track = winner["island"] if winner is not None else None
    inflight = set(snapshot["inflight_tracks"])
    remaining = snapshot["remaining_to_schedule"]
    phase = snapshot["phase"]

    active_by_id = {t["track_id"]: t for t in snapshot["active_tracks"]}
    min_active = 3 if (search.islands >= 3 and phase != "phase3_polish") else min(2, search.islands)

    # 1. Execute validated prunes (non-consuming).
    for item in parsed.get("prune_tracks", []):
        tid = item["track_id"]
        t = active_by_id.get(tid)
        if t is None or tid in inflight:
            continue
        if len(active_by_id) <= min_active:
            continue
        if winner_track == tid or t["grace_remaining"] > 0 or t["evals_in_gen"] < 2:
            continue
        store.retire_track(tid, item["reason"], plan_id=plan_id)
        del active_by_id[tid]
        emit(store.root, f"PRUNE T{tid} retired (active={len(active_by_id)}): {item['reason']}")

    with store.connection() as conn:
        accepted_progs = {
            int(row["id"]): dict(row)
            for row in conn.execute("SELECT id, island, oof_path FROM programs WHERE accepted=1")
        }

    # 2. Validate work orders.
    accepted_orders: list[dict] = []
    used_tracks: set[int] = set()
    for raw_order in parsed.get("work_orders", []):
        if len(accepted_orders) >= batch_size:
            break
        tid = raw_order["track_id"]
        if tid in used_tracks or tid in inflight or tid not in active_by_id:
            continue
        t = active_by_id[tid]
        action = raw_order["action"]
        parent_id = raw_order["parent_id"]
        partner_id = raw_order["partner_id"]
        paradigm = raw_order["paradigm"]
        goal = raw_order["goal"]
        rt = raw_order["runtime_budget_s"]
        rt = max(30, min(config.execution.timeout_s, int(rt))) if rt is not None else search.soft_runtime_s

        if phase == "phase1_opening":
            action = "seed"
            parent_id = baseline_id
            partner_id = None
            if paradigm:
                store.update_track_paradigm(tid, paradigm)
        elif action == "seed":
            # After opening phase, treat seed as deepen unless track has no non-seed yet.
            if t["has_non_seed"]:
                action = "deepen"
                parent_id = int(t["champion_id"])
            else:
                parent_id = baseline_id
            partner_id = None
        elif action == "pivot":
            can_pivot = (
                winner_track != tid
                and t["grace_remaining"] == 0
                and t["evals_in_gen"] >= 2
                and remaining >= 5
            )
            if not can_pivot:
                action = "deepen"
                parent_id = int(t["champion_id"])
                partner_id = None
            else:
                new_paradigm = paradigm or f"Orthogonal paradigm gen{t['generation'] + 1}"
                new_gen, seed_id = store.pivot_track(tid, new_paradigm, grace_rounds=2, plan_id=plan_id)
                emit(store.root, f"PIVOT T{tid} -> gen{new_gen} ({new_paradigm})")
                parent_id = seed_id
                partner_id = None
                paradigm = new_paradigm
        else:
            if parent_id not in accepted_progs:
                parent_id = int(t["champion_id"])
            if action == "transfer":
                partner = accepted_progs.get(partner_id) if partner_id is not None else None
                if partner is None or partner_id == parent_id or partner["oof_path"] is None:
                    action = "deepen"
                    partner_id = None
            else:
                partner_id = None

        used_tracks.add(tid)
        accepted_orders.append({
            "action": action,
            "track_id": tid,
            "parent_id": parent_id,
            "partner_id": partner_id,
            "paradigm": paradigm,
            "goal": goal,
            "runtime_budget_s": rt,
        })

    # 3. Deterministic top-up if LLM returned fewer valid orders than batch_size.
    if len(accepted_orders) < batch_size:
        # Refresh active_tracks in snapshot view after any prunes.
        filtered_snapshot = {**snapshot, "active_tracks": list(active_by_id.values())}
        top_up = _fallback_work_orders(
            store, config, task, filtered_snapshot, batch_size - len(accepted_orders),
            exclude_tracks=used_tracks,
        )
        for order in top_up:
            tid = order["track_id"]
            if order["action"] == "pivot":
                new_gen, seed_id = store.pivot_track(
                    tid, order["paradigm"] or f"Orthogonal gen{active_by_id[tid]['generation'] + 1}",
                    grace_rounds=2, plan_id=plan_id,
                )
                emit(store.root, f"PIVOT T{tid} -> gen{new_gen} ({order['paradigm']})")
                order["parent_id"] = seed_id
            elif order["action"] == "seed" and order.get("paradigm"):
                store.update_track_paradigm(tid, order["paradigm"])
            accepted_orders.append(order)

    if accepted_orders:
        store.enqueue_work_orders(plan_id, accepted_orders, replace_queued=True)
    return accepted_orders


def ensure_work_orders(
    store: Store,
    config: Config,
    adapter: AgentAdapter,
    task: Task,
    data: object | None,
    plan_lock: Lock,
) -> str:
    """Ensure the work_orders queue has runnable orders, invoking the Portfolio Director when needed.

    Returns one of: 'ready', 'wait', 'exhausted'.
    """
    with plan_lock:
        counts = store.job_counts()
        if counts["total"] >= config.search.max_evaluations:
            return "exhausted"
        if store.queued_work_orders():
            return "ready"

        opening_target = min(config.search.islands, config.search.max_evaluations)
        # Phase-1 opening synchronization: once all opening seed jobs are launched,
        # wait until every opening seed finishes evaluating before Phase-2 planning.
        if counts["total"] >= opening_target and counts["done"] < opening_target:
            return "wait"

        # Freshness barrier: in Phase 2/3, never fire a new Director call until at least
        # one new evaluation has completed since the previous batch was planned (unless idle).
        latest = store.latest_plan(ok_only=False)
        if counts["total"] > 0 and counts["inflight"] > 0 and latest is not None:
            if counts["done"] <= int(latest["at_completed"]):
                return "wait"

        snapshot = _collect_portfolio_snapshot(store, config, task, data)
        batch_size = _desired_batch_size(snapshot, config.search)
        if batch_size <= 0:
            return "wait" if counts["inflight"] > 0 else "exhausted"

        phase = snapshot["phase"]
        if not config.ablation.enable_planning:
            orders = _fallback_work_orders(store, config, task, snapshot, batch_size)
            for order in orders:
                if order["action"] == "seed" and order.get("paradigm"):
                    store.update_track_paradigm(order["track_id"], order["paradigm"])
            plan_id = store.record_plan(
                trigger=f"{phase}_no_plan", at_completed=counts["done"], tier="fallback",
                model_id="deterministic", status="ok",
                plan={"portfolio_assessment": "Planning disabled; deterministic fallback.",
                      "global_lessons": [], "prune_tracks": [], "work_orders": orders},
                error=None, input_tokens=0, output_tokens=0, cost_usd=0.0, simulated=True,
            )
            store.enqueue_work_orders(plan_id, orders, replace_queued=True)
            return "ready"

        model = config.director_model
        tier = config.director_tier
        prompt = build_director_prompt(store, config, task, snapshot, batch_size)
        plan_seq = len(store.plans()) + 1
        trace_dir = store.root / "plans" / f"{plan_seq:03d}_{phase}"
        emit(
            store.root,
            f"DIRECTOR({tier}:{model.model_id}) {phase} @ {counts['done']}/{config.search.max_evaluations} "
            f"(batch={batch_size}, avail={snapshot['available_tracks']})...",
        )
        try:
            call_res = adapter.plan(prompt, model, system_prompt=DIRECTOR_SYSTEM_PROMPT, trace_dir=trace_dir)
            parsed = parse_director_json(call_res.text)
            plan_id = store.record_plan(
                trigger=phase, at_completed=counts["done"], tier=tier, model_id=model.model_id,
                status="ok", plan=parsed, error=None,
                input_tokens=call_res.input_tokens, output_tokens=call_res.output_tokens,
                cost_usd=call_res.cost_usd, simulated=call_res.simulated,
            )
            applied = apply_director_decision(
                store, config, task, snapshot, parsed, batch_size, plan_id=plan_id,
            )
            summary = ", ".join(
                f"T{o['track_id']}:{o['action']}(P{o['parent_id']}"
                + (f"+P{o['partner_id']})" if o["partner_id"] is not None else ")")
                for o in applied
            )
            emit(
                store.root,
                f"DIRECTOR #{plan_id} ready -> [{summary}] "
                f"(tok={call_res.input_tokens}/{call_res.output_tokens})",
            )
            return "ready"
        except Exception as exc:
            plan_id = store.record_plan(
                trigger=phase, at_completed=counts["done"], tier=tier, model_id=model.model_id,
                status="failed", plan=None, error=str(exc),
                input_tokens=0, output_tokens=0, cost_usd=0.0, simulated=False,
            )
            emit(store.root, f"DIRECTOR #{plan_id} failed ({exc}); using instant fallback policy")
            orders = _fallback_work_orders(store, config, task, snapshot, batch_size)
            applied = apply_director_decision(
                store, config, task, snapshot,
                {"portfolio_assessment": "fallback", "global_lessons": [], "prune_tracks": [], "work_orders": orders},
                batch_size, plan_id=plan_id,
            )
            return "ready" if applied else "wait"


def build_brief_for_order(
    store: Store,
    job_id: int,
    order,
    config: Config,
    task: Task,
    data: object | None,
    *,
    has_check_script: bool = False,
) -> tuple[Route, str, str]:
    """Resolve parent/partner artifacts for a claimed work order and render the 3-section round_brief.md."""
    ablation = config.ablation
    direction = task.direction
    track_id = int(order["track_id"])
    action = str(order["action"])
    parent_id = int(order["parent_id"])
    partner_id = int(order["partner_id"]) if order["partner_id"] is not None else None
    runtime_budget_s = int(order["runtime_budget_s"] or config.search.soft_runtime_s)

    with store.connection() as conn:
        track = conn.execute("SELECT * FROM islands WHERE id=?", (track_id,)).fetchone()
        generation = int(track["generation"])
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (parent_id,)).fetchone()
        partner = conn.execute("SELECT * FROM programs WHERE id=?", (partner_id,)).fetchone() if partner_id is not None else None

        # Recent track history & top global wins for Context & Evidence (if memory enabled).
        recent_rows = conn.execute(
            """SELECT b.axis, b.hypothesis, b.rationale, b.status, b.accepted, b.delta, p.primary_metric
               FROM beliefs b LEFT JOIN programs p ON p.job_id = b.job_id
               WHERE b.island=? AND b.generation=?
               ORDER BY b.job_id DESC LIMIT 6""",
            (track_id, generation),
        ).fetchall()
        global_rows = conn.execute(
            f"""SELECT b.island, b.axis, b.hypothesis, b.delta, p.primary_metric
                FROM beliefs b JOIN programs p ON p.job_id = b.job_id
                WHERE b.accepted=1 AND p.job_id IS NOT NULL
                ORDER BY p.primary_metric {direction.sql_order}, b.job_id DESC LIMIT 5""",
        ).fetchall()
        peer_tracks = conn.execute(
            "SELECT * FROM islands WHERE id!=? AND status='active' ORDER BY id", (track_id,),
        ).fetchall()
        peer_summaries = []
        for peer in peer_tracks:
            pop = population(conn, peer, direction)
            best = next((p for p in pop if p["id"] != peer["seed_id"]), None)
            if best is None:
                continue
            b_row = conn.execute(
                "SELECT axis, hypothesis FROM beliefs WHERE job_id=?", (best["job_id"],)
            ).fetchone()
            entry: dict[str, object] = {
                "track_id": int(peer["id"]),
                "paradigm": peer["paradigm"] or "",
                "axis": b_row["axis"] if b_row else "",
                "hypothesis": b_row["hypothesis"] if b_row else "",
            }
            if ablation.enable_feedback and best["primary_metric"] is not None:
                entry["primary_metric"] = round(float(best["primary_metric"]), 5)
            peer_summaries.append(entry)

    parent_diag = None
    if parent["diagnostics_path"]:
        dpath = store.root / parent["diagnostics_path"]
        if dpath.is_file():
            parent_diag = json.loads(dpath.read_text())

    partner_source = None
    partner_gaps: list[dict] = []
    if action == "transfer" and partner is not None and ablation.enable_planning:
        sp = store.root / partner["solution_path"]
        if sp.is_file():
            partner_source = sp.read_text(encoding="utf-8", errors="replace")
        if ablation.enable_feedback and partner["diagnostics_path"]:
            pd_path = store.root / partner["diagnostics_path"]
            if pd_path.is_file():
                partner_gaps = partner_slice_gaps(parent_diag, json.loads(pd_path.read_text()), direction)

    ens_weak: list[dict] = []
    if action == "ensemble_polish" and ablation.enable_planning and ablation.enable_feedback:
        ens, _ = _evaluate_portfolio_ensemble(store, task, data, include_archive=True)
        if ens is not None and len(ens.weights) >= 2 and task.ensemble_diagnostics is not None and data is not None:
            try:
                ens_weak = ensemble_weak_slices(task.ensemble_diagnostics(data, ens.blended_oof), direction)
            except Exception:
                ens_weak = []

    global_lessons: list[str] = []
    if ablation.enable_planning:
        latest = store.latest_plan(ok_only=True)
        if latest is not None and latest["plan_json"]:
            try:
                global_lessons = json.loads(latest["plan_json"]).get("global_lessons") or []
            except json.JSONDecodeError:
                global_lessons = []

    recent_history = []
    for r in recent_rows:
        item: dict[str, object] = {
            "axis": r["axis"],
            "hypothesis": r["hypothesis"],
            "rationale": r["rationale"],
            "status": r["status"],
            "accepted": bool(r["accepted"]),
        }
        if ablation.enable_feedback and r["primary_metric"] is not None:
            item["primary_metric"] = round(float(r["primary_metric"]), 5)
        recent_history.append(item)

    global_confirmed = []
    for r in global_rows:
        item = {"track_id": int(r["island"]), "axis": r["axis"], "hypothesis": r["hypothesis"]}
        if ablation.enable_feedback and r["primary_metric"] is not None:
            item["primary_metric"] = round(float(r["primary_metric"]), 5)
        global_confirmed.append(item)

    route = Route(
        island=track_id,
        generation=generation,
        parent_id=parent_id,
        partner_id=partner_id if (action == "transfer" and ablation.enable_planning) else None,
        tier="main",
        reason=action,
        work_order_id=int(order["id"]),
    )
    brief = render_round_brief(
        route=route,
        metric_name=task.metric_name,
        direction=direction,
        goal=str(order["goal"]),
        paradigm=order["paradigm"] or track["paradigm"] or None,
        grace_remaining=int(track["grace_remaining"] or 0),
        runtime_budget_s=runtime_budget_s,
        timeout_s=config.execution.timeout_s,
        parent=dict(parent),
        parent_diag=parent_diag,
        partner_source=partner_source,
        partner_gaps=partner_gaps,
        ensemble_weak=ens_weak,
        recent_history=recent_history,
        global_confirmed=global_confirmed,
        peer_summaries=peer_summaries,
        global_lessons=global_lessons,
        ablation=ablation,
        has_check_script=has_check_script,
    )
    return route, parent["solution_path"], brief


def render_round_brief(
    *,
    route: Route,
    metric_name: str,
    direction: Direction,
    goal: str,
    paradigm: str | None,
    grace_remaining: int,
    runtime_budget_s: int,
    timeout_s: int,
    parent: dict,
    parent_diag: dict | None,
    partner_source: str | None,
    partner_gaps: list[dict],
    ensemble_weak: list[dict],
    recent_history: list[dict],
    global_confirmed: list[dict],
    peer_summaries: list[dict],
    global_lessons: list[str],
    ablation: AblationConfig,
    has_check_script: bool,
) -> str:
    """Render an unambiguous 3-section brief: Mission -> Context & Evidence -> Contract."""
    parts: list[str] = [
        "## Mission",
        f"- Action: `{route.reason}` | Track: `T{route.island}` (gen `{route.generation}`) | Parent: `P{route.parent_id}`",
        f"- Metric: `{metric_name}` ({direction.value})",
        f"- Target full-CV runtime: `<= {runtime_budget_s}s` (hard wall-clock timeout `{timeout_s}s`)",
    ]
    if ablation.enable_planning and paradigm:
        parts.append(f"- Track paradigm: {paradigm}")
    if route.reason in {"seed", "pivot"} or grace_remaining > 0:
        parts.append(
            f"- Grace window active ({max(grace_remaining, 1)} round(s) remaining): "
            "build a genuine, clean standalone implementation of this track's paradigm "
            "(do NOT wrap or blend with baseline P1 just to clear baseline on round 1; "
            "a valid paradigm seed within the non-catastrophic floor is kept and deepened next)."
        )
    parts.extend(["", "**Directive:**", goal])

    if route.reason == "transfer" and ablation.enable_planning and partner_source is not None:
        parts.extend([
            "",
            f"### Transfer Partner (`P{route.partner_id}`)",
            "This round's SOLE objective is to selectively transfer the high-impact components from the partner "
            "below into your parent solution while preserving this track's distinct model paradigm. "
            "Never copy-paste the partner wholesale.",
        ])
        if ablation.enable_feedback and partner_gaps:
            parts.extend([
                "High-volume slices where partner outperforms parent:",
                "```json",
                json.dumps(partner_gaps, indent=2),
                "```",
            ])
        parts.extend(["```python", partner_source, "```"])

    if route.reason == "ensemble_polish" and ablation.enable_planning and ablation.enable_feedback and ensemble_weak:
        parts.extend([
            "",
            "### Current Ensemble Weakest High-Volume Slices",
            "Target improvements on these high-volume ensemble bottlenecks without duplicating peer predictions:",
            "```json",
            json.dumps(ensemble_weak, indent=2),
            "```",
        ])

    context_blocks: list[str] = []
    if ablation.enable_feedback:
        parent_summary = {
            "program_id": parent["id"],
            "primary_metric": parent["primary_metric"],
            "objective": parent["objective"],
            "fold_std": parent["fold_std"],
        }
        fb_lines = ["### Parent Evaluation Feedback", "```json", json.dumps(parent_summary, indent=2), "```"]
        if parent_diag is not None:
            fb_lines.extend(["```json", json.dumps(parent_diag, indent=2), "```"])
        context_blocks.append("\n".join(fb_lines))

    if ablation.enable_memory:
        mem_lines = ["### Experiment Memory"]
        if recent_history:
            mem_lines.extend(["Recent attempts on this track:", "```json", json.dumps(recent_history, indent=2), "```"])
        if global_confirmed:
            mem_lines.extend(["Top confirmed improvements across portfolio:", "```json", json.dumps(global_confirmed, indent=2), "```"])
        if peer_summaries:
            mem_lines.extend([
                "Active peer tracks (keep this track orthogonal to peers):",
                "```json",
                json.dumps(peer_summaries, indent=2),
                "```",
            ])
        if len(mem_lines) > 1:
            context_blocks.append("\n".join(mem_lines))

    if ablation.enable_planning and global_lessons and route.reason != "transfer":
        lesson_lines = ["### Portfolio Guardrails & Lessons"]
        for lesson in global_lessons:
            lesson_lines.append(f"- {lesson}")
        context_blocks.append("\n".join(lesson_lines))

    if context_blocks:
        parts.extend(["", "## Context & Evidence", "", *context_blocks])

    contract_lines = [
        "",
        "## Contract",
        "- Read `program.md` and `workspace/solution.py` before editing.",
        "- Edit ONLY `workspace/solution.py` and write `workspace/hypothesis.json` with keys: "
        "`hypothesis`, `rationale`, `axis`, `expected_slice_impact`.",
        "- Make ONE cohesive, testable change aligned with the Mission directive above. Keep code single-threaded "
        "(`n_jobs=1` / `nthread=1` / `thread_count=1`) and strictly leak-free (fit every encoder/scaler/calibrator "
        "inside `fit_and_predict` using `train_df` only).",
        f"- Keep full CV runtime within `<= {runtime_budget_s}s` (hard kill at `{timeout_s}s`).",
    ]
    if has_check_script:
        contract_lines.append(
            "- Before finishing, run `python check_solution.py` to verify output contract, dev score, runtime, "
            "and `workspace/hypothesis.json`."
        )
    parts.extend(contract_lines)
    return "\n".join(parts) + "\n"
