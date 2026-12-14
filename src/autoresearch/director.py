from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from autoresearch.agent_adapter import AgentAdapter, ProviderQuotaError
from autoresearch.config import AblationConfig, Config, SearchConfig
from autoresearch.db import Store
from autoresearch.log import emit
from autoresearch.metrics import Direction, signed_improvement
from autoresearch.task import EnsembleResult, Task, evaluate_task_ensemble


VALID_ACTIONS = frozenset({"branch", "iterate", "synthesize"})

DIRECTOR_SYSTEM_PROMPT = """You are the Experiment Tree Director of an autonomous ML research system operating under a tight evaluation budget (typically 15-30 full CV evaluations) with a strong coding agent.

Every valid completed experiment is archived in a dynamic experiment tree and automatically eligible for the outer task-native OOF ensemble. There are NO fixed islands or minimum-track quotas. Your sole objective is to maximize the FINAL ARCHIVE ENSEMBLE OOF score (and single-model generalization) within the remaining budget.

Available actions in `work_orders`:
- `branch`: Fork a new named branch (`branch` slug) from `parent_id` (baseline P1 or a strong feature-pipeline node) to build a genuinely distinct, high-ceiling model family or problem formulation (e.g., distinct boosting library, distinct loss/objective, ordinal/multiclass probabilistic decomposition, or radically different feature representation).
- `iterate`: Execute a cohesive, module-level upgrade on `parent_id` within its branch (e.g., an entire domain feature group, leak-free inner-CV early stopping + regularization + multi-seed protocol, or target/objective refinement).
- `synthesize`: Combine specific validated components from `partner_id` into `parent_id` (e.g., grafting winning features/encodings from the leader into a complementary model family, or targeting the archive ensemble's worst high-volume slices) while keeping the model family clean and distinct.

Core principles:
1. High-ceiling orthogonal portfolio (ROI-first, zero charity budget): Concentrate evaluations on 2-3 genuinely strong, competitive model families/formulations that can each reach near-leader accuracy with low OOF error correlation (< 0.96). Abandon weak branches that lag far behind and contribute 0% ensemble weight immediately. If a branch fails to improve either its own best OOF or archive ensemble OOF across 2 consecutive attempts, stop investing in it and reallocate budget to higher-ROI branches or a fresh orthogonal family.
2. Cohesive module-level upgrades (no micro-tweaks): Budget is scarce. Never spend a whole round adding 1 minor feature or nudging 1 parameter. Each order must deliver a complete, cohesive engineering upgrade grounded in the actual champion code and slice diagnostics (e.g., an entire domain feature group, model/loss architecture, full-fold capacity and learning-rate schedule, or targeted generalization tuning).
3. Bias-variance discipline (avoid BOTH overfitting AND underfitting): Monitor `overfit_gap` (penalized ONLY above `overfit_margin`), `fold_std`, and `avg_runtime_s` vs `soft_runtime_s`. Only add heavy regularization, shallower trees, or pruning when a branch actually exceeds `overfit_margin`. Conversely, if a branch is underfitting (`overfit_gap` well below `overfit_margin`, e.g. `< 0.5 * overfit_margin`) while using far less than `soft_runtime_s`, DO NOT starve model capacity with overly shallow trees, coarse histogram bins, tiny subsampled inner fits, or low round caps — train at full-fold capacity with sensible learning rates and enough boosting rounds (or full-fold 80/20 holdout early stopping, never tiny subsamples).
4. Clean single-family specialists: The outer archive automatically blends branches using task-native OOF optimization. Keep each branch a clean, fast single-family specialist (or lightweight multi-seed bag of one family) within `soft_runtime_s` rather than cramming slow multi-family stacks into one script.
5. Respect diagnostics & concurrency: Use sample-weighted slice impacts (never chase tiny <3% tail slices). Check `In-Flight Jobs` carefully and never duplicate an in-flight experiment or assign conflicting orders in the same batch.

Return ONLY a valid JSON object matching the requested schema (no prose outside JSON)."""


@dataclass(frozen=True)
class Route:
    branch: str
    parent_id: int
    partner_id: int | None
    tier: str
    action: str
    work_order_id: int | None = None


def _sanitize_branch(raw: str | None, fallback: str) -> str:
    if not raw:
        return fallback
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(raw).strip().lower()).strip("-_")
    if not slug or slug == "baseline":
        return fallback
    return slug[:32]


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
    branch_leaders: list[dict],
    direction: Direction,
    *,
    limit: int = 8,
) -> list[dict]:
    """Rank cross-branch slice metric spreads by sample-weighted impact (spread * share)."""
    loaded: list[tuple[str, dict]] = []
    for item in branch_leaders:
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
            loaded.append((str(item["branch"]), slices))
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
            vals: dict[str, float] = {}
            for branch, sl in loaded:
                entry = sl.get(group, {}).get(name)
                if isinstance(entry, dict) and isinstance(entry.get(mkey), (int, float)):
                    vals[branch] = float(entry[mkey])
            if len(vals) < 2:
                continue
            sdir = _slice_direction(mkey, direction)
            best_branch = min(vals, key=lambda b: sdir.sign * vals[b])
            worst_branch = max(vals, key=lambda b: sdir.sign * vals[b])
            spread = abs(vals[worst_branch] - vals[best_branch])
            if spread <= 1e-6:
                continue
            rows.append({
                "slice": f"{group}/{name}",
                "metric": mkey,
                "count": count,
                "share": round(share, 4),
                "spread": round(spread, 5),
                "impact": round(spread * share, 6),
                "best_branch": best_branch,
                "best_val": round(vals[best_branch], 5),
                "worst_branch": worst_branch,
                "worst_val": round(vals[worst_branch], 5),
                "by_branch": {b: round(v, 5) for b, v in sorted(vals.items())},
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


def _load_diag(store: Store, diag_path: str | None) -> dict:
    if not diag_path:
        return {}
    path = store.root / diag_path
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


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
            "branch": row["branch"],
            "oof": oof,
            "primary_metric": float(row["primary_metric"]) if row["primary_metric"] is not None else None,
        })
    return cands


def _evaluate_archive_ensemble(
    store: Store, task: Task, data: object | None,
) -> tuple[EnsembleResult | None, list[dict]]:
    if data is None:
        return None, []
    rows = store.archive_ensemble_pool()
    cands = _load_oof_candidates(store, rows)
    if not cands:
        return None, []
    try:
        ens = evaluate_task_ensemble(task, data, cands)
    except Exception:
        return None, cands
    return ens, cands


def _trigger_name(completed: int, remaining_to_schedule: int, search: SearchConfig) -> str:
    if completed == 0:
        return "opening"
    endgame_window = max(3, search.max_evaluations // 5)
    if remaining_to_schedule <= endgame_window:
        return "endgame"
    return "adaptive"


def _collect_tree_snapshot(
    store: Store, config: Config, task: Task, data: object | None,
) -> dict:
    direction = task.direction
    search = config.search
    counts = store.job_counts()
    completed = counts["done"]
    remaining_to_schedule = max(0, search.max_evaluations - counts["total"])
    trigger = _trigger_name(completed, remaining_to_schedule, search)

    baseline = store.baseline()
    winner = store.winner() if baseline is not None else None
    ens, _ = _evaluate_archive_ensemble(store, task, data)
    ens_diag = None
    if ens is not None and len(ens.weights) >= 2 and task.ensemble_diagnostics is not None and data is not None:
        try:
            ens_diag = task.ensemble_diagnostics(data, ens.blended_oof)
        except Exception:
            ens_diag = None

    inflight = [dict(r) for r in store.inflight_jobs()]
    branch_champs = store.branch_champions(include_baseline=False)

    with store.connection() as conn:
        done_jobs = conn.execute(
            """SELECT j.*, b.axis AS b_axis, b.hypothesis AS b_hyp,
                      p.id AS prog_id, p.primary_metric AS p_metric, p.fold_std AS p_std,
                      p.objective AS p_obj, p.diagnostics_path AS p_diag, p.solution_path AS p_sol
               FROM jobs j
               LEFT JOIN beliefs b ON b.job_id = j.id
               LEFT JOIN programs p ON p.job_id = j.id
               WHERE j.state='done'
               ORDER BY j.finished_order"""
        ).fetchall()
        prog_by_id = {
            int(r["id"]): dict(r)
            for r in conn.execute("SELECT * FROM programs WHERE accepted=1")
        }

    branch_runtimes: dict[str, list[float]] = {}
    branch_evals: dict[str, int] = {}
    ledger: list[dict] = []
    for job in done_jobs:
        branch = str(job["branch"] or "main")
        res = json.loads(job["result"]) if job["result"] else {}
        dur = float(res.get("duration_s") or 0.0)
        branch_runtimes.setdefault(branch, []).append(dur)
        branch_evals[branch] = branch_evals.get(branch, 0) + 1
        gap = res.get("overfit_gap")
        ledger.append({
            "job_id": int(job["id"]),
            "program_id": job["prog_id"],
            "branch": branch,
            "action": job["action"] or "iterate",
            "parent_id": job["parent_id"],
            "partner_id": job["partner_id"],
            "status": job["status"],
            "disposition": res.get("disposition", "archived" if job["accepted"] else job["status"]),
            "metric": round(float(job["p_metric"]), 5) if job["p_metric"] is not None else None,
            "fold_std": round(float(job["p_std"]), 4) if job["p_std"] is not None else None,
            "overfit_gap": round(float(gap), 4) if isinstance(gap, (int, float)) else None,
            "duration_s": round(dur, 1),
            "axis": job["b_axis"] or "",
            "hypothesis": (job["b_hyp"] or "")[:140],
        })

    # Build branch leader summaries (for cross-branch slice comparison and code display).
    branch_leaders: list[dict] = []
    for row in branch_champs:
        pid = int(row["id"])
        branch = str(row["branch"] or f"p{pid}")
        diag = _load_diag(store, row["diagnostics_path"])
        durs = branch_runtimes.get(branch, [])
        avg_rt = sum(durs) / len(durs) if durs else 0.0
        branch_leaders.append({
            "branch": branch,
            "program_id": pid,
            "solution_path": row["solution_path"],
            "diagnostics_path": row["diagnostics_path"],
            "primary_metric": float(row["primary_metric"]) if row["primary_metric"] is not None else None,
            "fold_std": float(row["fold_std"]) if row["fold_std"] is not None else None,
            "overfit_gap": diag.get("overfit_gap"),
            "objective": float(row["objective"]) if row["objective"] is not None else None,
            "evals": branch_evals.get(branch, 0),
            "avg_runtime_s": round(avg_rt, 1),
            "ensemble_weight": round(float(ens.weights.get(pid, 0.0)), 4) if ens is not None else 0.0,
            "loo_drop": round(float(ens.loo_drops.get(pid, 0.0)), 5) if ens is not None else 0.0,
        })

    # Select up to 5 highest-value programs to display full source code:
    # 1) global winner, 2) active ensemble members, 3) top distinct branch champions.
    featured_ids: list[int] = []
    if winner is not None and winner["job_id"] is not None:
        featured_ids.append(int(winner["id"]))
    if ens is not None:
        for pid, _ in sorted(ens.weights.items(), key=lambda kv: -kv[1]):
            if pid not in featured_ids and pid in prog_by_id:
                featured_ids.append(pid)
    for leader in branch_leaders:
        pid = int(leader["program_id"])
        if pid not in featured_ids:
            featured_ids.append(pid)
    featured_programs: list[dict] = []
    for pid in featured_ids[:5]:
        row = prog_by_id.get(pid)
        if row is None:
            continue
        branch = str(row["branch"] or f"p{pid}")
        diag = _load_diag(store, row["diagnostics_path"])
        durs = branch_runtimes.get(branch, [])
        featured_programs.append({
            "branch": branch,
            "program_id": pid,
            "solution_path": row["solution_path"],
            "primary_metric": float(row["primary_metric"]) if row["primary_metric"] is not None else None,
            "fold_std": float(row["fold_std"]) if row["fold_std"] is not None else None,
            "overfit_gap": diag.get("overfit_gap"),
            "objective": float(row["objective"]) if row["objective"] is not None else None,
            "evals": branch_evals.get(branch, 0),
            "avg_runtime_s": round(sum(durs) / len(durs), 1) if durs else 0.0,
            "ensemble_weight": round(float(ens.weights.get(pid, 0.0)), 4) if ens is not None else 0.0,
            "loo_drop": round(float(ens.loo_drops.get(pid, 0.0)), 5) if ens is not None else 0.0,
        })

    baseline_diag = _load_diag(store, baseline["diagnostics_path"]) if baseline is not None else {}
    winner_diag = _load_diag(store, winner["diagnostics_path"]) if winner is not None else {}

    return {
        "trigger": trigger,
        "completed": completed,
        "total_jobs": counts["total"],
        "inflight_count": counts["inflight"],
        "max_evaluations": search.max_evaluations,
        "remaining_to_schedule": remaining_to_schedule,
        "baseline": dict(baseline) if baseline is not None else None,
        "baseline_gap": baseline_diag.get("overfit_gap"),
        "winner": dict(winner) if winner is not None else None,
        "winner_gap": winner_diag.get("overfit_gap"),
        "inflight": inflight,
        "branch_leaders": branch_leaders,
        "featured_programs": featured_programs,
        "ensemble": ens,
        "ensemble_diag": ens_diag,
        "slices": slice_comparison(store, branch_leaders[:6], direction),
        "ledger": ledger,
        "prog_branches": {pid: str(r["branch"]) for pid, r in prog_by_id.items()},
    }


def build_director_prompt(
    store: Store, config: Config, task: Task, snapshot: dict, batch_size: int,
) -> str:
    search = config.search
    direction = task.direction
    program_md = task.program_md_path.read_text(encoding="utf-8", errors="replace").strip()
    if len(program_md) > 4000:
        program_md = program_md[:4000] + "\n..."

    baseline = snapshot["baseline"]
    winner = snapshot["winner"]
    trigger = snapshot["trigger"]

    parts = [
        f"# Experiment Tree Director ({trigger})",
        f"- task: {task.name} | metric: {task.metric_name} ({direction.value})",
        f"- progress: {snapshot['completed']}/{search.max_evaluations} evaluated | "
        f"{snapshot['remaining_to_schedule']} jobs left to schedule",
        f"- requested batch_size: {batch_size} work order(s)",
        f"- runtime budget: soft_runtime_s={search.soft_runtime_s}s (hard timeout={config.execution.timeout_s}s)",
        f"- generalization penalties: fold_std_weight={search.fold_std_weight}, "
        f"overfit_weight={search.overfit_weight}, overfit_margin={search.overfit_margin}",
        "",
        "## Task Specification (program.md)",
        program_md,
    ]

    if baseline is not None:
        parts.extend([
            "",
            "## Baseline & Current Global Winner",
            f"- Baseline: P{baseline['id']} {task.metric_name}={baseline['primary_metric']:.5f} "
            f"(fold_std={baseline['fold_std']:.4f}, overfit_gap={snapshot['baseline_gap']})",
        ])
        if winner is not None:
            parts.append(
                f"- Global Winner: P{winner['id']} [{winner['branch']}] "
                f"{task.metric_name}={winner['primary_metric']:.5f} "
                f"(fold_std={winner['fold_std']:.4f}, overfit_gap={snapshot['winner_gap']}, "
                f"obj={winner['objective']:.5f})"
            )

    if snapshot["completed"] == 0:
        base_code = _full_code(store.root / baseline["solution_path"], max_chars=8_000) if baseline is not None else ""
        parts.extend([
            "",
            "## Baseline Solution Source (P1)",
            "```python",
            base_code,
            "```",
            "",
            "## Opening Instructions",
            f"Issue exactly {batch_size} orthogonal `branch` work order(s) starting from baseline P{baseline['id']}. "
            f"At least one opening branch MUST establish a strong, full-capacity anchor (full-fold training, standard "
            f"tree width/bins, moderate learning rate, cohesive domain features) designed to clearly beat baseline "
            f"P{baseline['id']} on round 1. Additional opening branches should launch genuinely distinct, high-ceiling "
            "model families or problem formulations that can each compete near the leader while giving strong OOF "
            "ensemble diversity (do NOT waste opening rounds on weak toy models, and do NOT cripple opening models "
            "with tiny inner subsamples, overly shallow trees, coarse bins, or artificially low round caps).",
        ])
    else:
        ens: EnsembleResult | None = snapshot["ensemble"]
        if ens is not None:
            prog_branches = snapshot["prog_branches"]
            parts.extend([
                "",
                "## Archive OOF Ensemble Status",
                f"- Best single: P{ens.best_single_id} [{prog_branches.get(ens.best_single_id, '?')}] "
                f"{task.metric_name}={ens.best_single_metric:.5f}",
                f"- Current ensemble: {task.metric_name}={ens.ensemble_metric:.5f} "
                f"(gain={ens.gain:+.5f}, active_members={len(ens.weights)})",
                "- Member weights & LOO drops: " + json.dumps([
                    {
                        "program_id": pid,
                        "branch": prog_branches.get(pid, "?"),
                        "weight": round(w, 4),
                        "single_metric": round(ens.single_metrics.get(pid, 0.0), 5),
                        "loo_drop": round(ens.loo_drops.get(pid, 0.0), 5),
                    }
                    for pid, w in sorted(ens.weights.items(), key=lambda kv: -kv[1])
                ]),
            ])
            if ens.pairwise_corr:
                shown = sorted(ens.pairwise_corr, key=lambda p: -abs(float(p["corr"])))[:12]
                parts.append("- Pairwise OOF error correlations: " + json.dumps(shown))

        if snapshot["ensemble_diag"] is not None:
            weak = ensemble_weak_slices(snapshot["ensemble_diag"], direction)
            if weak:
                parts.extend([
                    "",
                    "## Ensemble Weakest High-Volume Slices",
                    json.dumps(weak, indent=2),
                ])

        if snapshot["slices"]:
            parts.extend([
                "",
                "## Cross-Branch Slice Comparison (Ranked by Sample-Weighted Impact)",
                json.dumps(snapshot["slices"], indent=2),
            ])

        if snapshot["inflight"]:
            parts.extend(["", "## In-Flight Jobs (DO NOT duplicate)"])
            for j in snapshot["inflight"]:
                partner_s = f"+P{j['partner_id']}" if j["partner_id"] is not None else ""
                goal_s = (j["order_goal"] or "")[:160]
                parts.append(
                    f"- J{j['id']} ({j['state']}) [{j['branch']}] {j['action']} "
                    f"par=P{j['parent_id']}{partner_s} | {goal_s}"
                )

        if snapshot["ledger"]:
            parts.extend(["", "## Full Experiment Tree (All Completed Evaluations)"])
            for row in snapshot["ledger"]:
                partner_s = f"+P{row['partner_id']}" if row["partner_id"] is not None else ""
                p_tag = f"->P{row['program_id']}" if row["program_id"] is not None else ""
                m_s = f"{row['metric']:.5f}" if row["metric"] is not None else "n/a"
                std_s = f"{row['fold_std']:.4f}" if row["fold_std"] is not None else "n/a"
                gap_s = f"{row['overfit_gap']:.4f}" if row["overfit_gap"] is not None else "n/a"
                parts.append(
                    f"- J{row['job_id']}{p_tag} (par=P{row['parent_id']}{partner_s}) "
                    f"[{row['branch']}] {row['action']} {row['status']}/{row['disposition']} "
                    f"{task.metric_name}={m_s} std={std_s} gap={gap_s} rt={row['duration_s']}s | "
                    f"[{row['axis']}] {row['hypothesis']}"
                )

        if snapshot["featured_programs"]:
            parts.extend(["", "## Full Source Code of Top Branch Leaders"])
            for item in snapshot["featured_programs"]:
                header = (
                    f"### Branch `{item['branch']}` (best=P{item['program_id']}, "
                    f"{task.metric_name}={item['primary_metric']:.5f}, "
                    f"fold_std={item['fold_std']:.4f}, overfit_gap={item['overfit_gap']}, "
                    f"ens_w={item['ensemble_weight']:.3f}, loo_drop={item['loo_drop']:.5f}, "
                    f"evals={item['evals']}, avg_rt={item['avg_runtime_s']}s)"
                )
                code = _full_code(store.root / item["solution_path"], max_chars=12_000)
                parts.extend([header, "```python", code, "```"])

        if trigger == "endgame":
            parts.extend([
                "",
                "## Endgame Guidance",
                "Few evaluations remain. Focus on high-ROI upgrades to top ensemble-active branches, "
                "cross-branch `synthesize` of validated features into complementary model families, "
                "or generalization tightening (regularization/early-stopping/multi-seed) rather than speculative branches.",
            ])

    example_parent = int(winner["id"]) if winner is not None else (int(baseline["id"]) if baseline is not None else 1)
    example_action = "branch" if snapshot["completed"] == 0 else "iterate"
    example_branch = "lgbm-core" if snapshot["completed"] == 0 else (
        str(winner["branch"]) if (winner is not None and winner["branch"] != "baseline") else "lgbm-core"
    )
    parts.extend([
        "",
        "## Required JSON Output Schema",
        "Return ONLY valid JSON matching:",
        "```json",
        json.dumps({
            "portfolio_assessment": "2-3 sentence diagnosis of archive ensemble bottlenecks, branch ROI, generalization (overfit_gap/fold_std), and runtime.",
            "global_lessons": ["concise empirical lesson grounded in observed OOF/slice evidence"],
            "work_orders": [
                {
                    "action": example_action,
                    "branch": example_branch,
                    "parent_id": example_parent,
                    "partner_id": None,
                    "goal": "Concrete cohesive module-level engineering directive grounded in exact code & slice evidence.",
                    "runtime_budget_s": search.soft_runtime_s,
                }
            ],
        }, indent=2),
        "```",
        f"IMPORTANT: Emit exactly {batch_size} distinct, non-overlapping work_order(s) referencing valid accepted parent_id values.",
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
        branch = str(item.get("branch") or "").strip()
        work_orders.append({
            "action": action,
            "branch": branch,
            "parent_id": parent_id,
            "partner_id": partner_id,
            "goal": goal,
            "runtime_budget_s": rt,
        })
    return {
        "portfolio_assessment": assessment,
        "global_lessons": lessons,
        "work_orders": work_orders,
    }


def _fallback_work_orders(
    store: Store,
    config: Config,
    task: Task,
    snapshot: dict,
    batch_size: int,
    *,
    used_branches: set[str] | None = None,
) -> list[dict]:
    """Deterministic fallback policy (powers --no-planning and transient API failure recovery)."""
    if batch_size <= 0:
        return []
    search = config.search
    baseline = snapshot["baseline"]
    baseline_id = int(baseline["id"])
    winner = snapshot["winner"]
    winner_id = int(winner["id"]) if winner is not None else baseline_id
    inflight_branches = {str(j["branch"]) for j in snapshot["inflight"] if j.get("branch")}
    avoid = set(used_branches or ()) | inflight_branches
    orders: list[dict] = []

    if snapshot["completed"] == 0:
        default_names = ["branch-1", "branch-2", "branch-3", "branch-4"]
        idx = 0
        while len(orders) < batch_size:
            cand = default_names[idx] if idx < len(default_names) else f"branch-{idx + 1}"
            idx += 1
            if cand in avoid:
                continue
            avoid.add(cand)
            orders.append({
                "action": "branch",
                "branch": cand,
                "parent_id": baseline_id,
                "partner_id": None,
                "goal": (
                    f"Build a strong, clean standalone solution on branch `{cand}` from baseline P{baseline_id} "
                    "with cohesive feature engineering, inner-CV early stopping, and regularization."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
        return orders

    # Prefer iterating on top distinct branch leaders not currently in flight, then fork/iterate winner.
    leaders = [b for b in snapshot["branch_leaders"] if b["branch"] not in avoid]
    for leader in leaders:
        if len(orders) >= batch_size:
            break
        branch = str(leader["branch"])
        pid = int(leader["program_id"])
        avoid.add(branch)
        orders.append({
            "action": "iterate",
            "branch": branch,
            "parent_id": pid,
            "partner_id": None,
            "goal": (
                f"Execute a cohesive module-level upgrade on branch `{branch}` from P{pid} "
                "grounded in validation slice diagnostics and generalization control."
            ),
            "runtime_budget_s": search.soft_runtime_s,
        })

    # If still short, iterate on global winner or fork a new branch.
    seq = snapshot["total_jobs"] + len(orders) + 1
    while len(orders) < batch_size:
        win_branch = str(winner["branch"]) if (winner is not None and winner["branch"] != "baseline") else "branch-1"
        if win_branch not in avoid:
            avoid.add(win_branch)
            orders.append({
                "action": "iterate",
                "branch": win_branch,
                "parent_id": winner_id,
                "partner_id": None,
                "goal": (
                    f"Execute a cohesive module-level upgrade on leader P{winner_id} (`{win_branch}`) "
                    "improving validation score and controlling overfit_gap."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
        else:
            new_branch = f"branch-{seq}"
            while new_branch in avoid:
                seq += 1
                new_branch = f"branch-{seq}"
            avoid.add(new_branch)
            orders.append({
                "action": "branch",
                "branch": new_branch,
                "parent_id": winner_id,
                "partner_id": None,
                "goal": (
                    f"Fork orthogonal branch `{new_branch}` from P{winner_id} using a complementary "
                    "model family or objective to improve archive ensemble diversity."
                ),
                "runtime_budget_s": search.soft_runtime_s,
            })
            seq += 1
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
    """Validate LLM work orders against tree integrity rules and enqueue them."""
    search = config.search
    baseline_id = int(snapshot["baseline"]["id"])
    winner = snapshot["winner"]
    winner_id = int(winner["id"]) if winner is not None else baseline_id

    with store.connection() as conn:
        accepted_progs = {
            int(row["id"]): dict(row)
            for row in conn.execute("SELECT id, branch, oof_path FROM programs WHERE accepted=1")
        }

    accepted_orders: list[dict] = []
    used_branches: set[str] = set()
    used_keys: set[tuple[str, int, str]] = set()
    for idx, raw_order in enumerate(parsed.get("work_orders", []), start=1):
        if len(accepted_orders) >= batch_size:
            break
        action = raw_order["action"]
        if action not in VALID_ACTIONS:
            continue
        parent_id = raw_order["parent_id"]
        if parent_id not in accepted_progs:
            parent_id = baseline_id if action == "branch" else winner_id
        parent_branch = str(accepted_progs[parent_id]["branch"] or "")
        default_branch = (
            f"branch-{snapshot['total_jobs'] + idx}"
            if (action == "branch" or parent_branch in {"", "baseline"})
            else parent_branch
        )
        branch = _sanitize_branch(raw_order.get("branch"), default_branch)

        partner_id = raw_order["partner_id"]
        if action == "synthesize":
            partner = accepted_progs.get(partner_id) if partner_id is not None else None
            if partner is None or partner_id == parent_id or partner["oof_path"] is None:
                action = "iterate"
                partner_id = None
        else:
            partner_id = None

        key = (branch, parent_id, action)
        if key in used_keys:
            if action == "branch":
                branch = _sanitize_branch(f"{branch}-{idx}", f"branch-{snapshot['total_jobs'] + idx}")
                key = (branch, parent_id, action)
            else:
                continue

        rt = raw_order["runtime_budget_s"]
        rt = max(30, min(config.execution.timeout_s, int(rt))) if rt is not None else search.soft_runtime_s
        used_keys.add(key)
        used_branches.add(branch)
        accepted_orders.append({
            "action": action,
            "branch": branch,
            "parent_id": int(parent_id),
            "partner_id": int(partner_id) if partner_id is not None else None,
            "goal": str(raw_order["goal"]),
            "runtime_budget_s": rt,
        })

    if len(accepted_orders) < batch_size:
        top_up = _fallback_work_orders(
            store, config, task, snapshot, batch_size - len(accepted_orders),
            used_branches=used_branches,
        )
        accepted_orders.extend(top_up)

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
    """Ensure work_orders has runnable orders, invoking the Experiment Tree Director when needed.

    Returns one of: 'ready', 'wait', 'exhausted'.
    """
    with plan_lock:
        counts = store.job_counts()
        if counts["total"] >= config.search.max_evaluations:
            return "exhausted"
        if store.queued_work_orders():
            return "ready"

        # Freshness barrier: while jobs are in flight, wait until at least one new evaluation
        # completes after the last plan so every subsequent order sees fresh results.
        latest = store.latest_plan(ok_only=False)
        if counts["total"] > 0 and counts["inflight"] > 0 and latest is not None:
            if counts["done"] <= int(latest["at_completed"]):
                return "wait"

        remaining = max(0, config.search.max_evaluations - counts["total"])
        slots_free = config.search.max_pending_jobs - counts["inflight"]
        if slots_free <= 0:
            return "wait" if counts["inflight"] > 0 else "exhausted"
        batch_size = min(remaining, config.search.num_agents, slots_free)
        if batch_size <= 0:
            return "wait" if counts["inflight"] > 0 else "exhausted"

        snapshot = _collect_tree_snapshot(store, config, task, data)
        trigger = snapshot["trigger"]
        if not config.ablation.enable_planning:
            orders = _fallback_work_orders(store, config, task, snapshot, batch_size)
            plan_id = store.record_plan(
                trigger=f"{trigger}_no_plan", at_completed=counts["done"], tier="fallback",
                model_id="deterministic", status="ok",
                plan={"portfolio_assessment": "Planning disabled; deterministic fallback.",
                      "global_lessons": [], "work_orders": orders},
                error=None, input_tokens=0, output_tokens=0, cost_usd=0.0, simulated=True,
            )
            store.enqueue_work_orders(plan_id, orders, replace_queued=True)
            return "ready"

        model = config.director_model
        tier = config.director_tier
        prompt = build_director_prompt(store, config, task, snapshot, batch_size)
        plan_seq = len(store.plans()) + 1
        trace_dir = store.root / "plans" / f"{plan_seq:03d}_{trigger}"
        emit(
            store.root,
            f"DIRECTOR({tier}:{model.model_id}) {trigger} @ {counts['done']}/{config.search.max_evaluations} "
            f"(batch={batch_size}, inflight={counts['inflight']})...",
        )
        try:
            call_res = adapter.plan(prompt, model, system_prompt=DIRECTOR_SYSTEM_PROMPT, trace_dir=trace_dir)
            parsed = parse_director_json(call_res.text)
            plan_id = store.record_plan(
                trigger=trigger, at_completed=counts["done"], tier=tier, model_id=model.model_id,
                status="ok", plan=parsed, error=None,
                input_tokens=call_res.input_tokens, output_tokens=call_res.output_tokens,
                cost_usd=call_res.cost_usd, simulated=call_res.simulated,
            )
            applied = apply_director_decision(
                store, config, task, snapshot, parsed, batch_size, plan_id=plan_id,
            )
            summary = ", ".join(
                f"[{o['branch']}]:{o['action']}(P{o['parent_id']}"
                + (f"+P{o['partner_id']})" if o["partner_id"] is not None else ")")
                for o in applied
            )
            emit(
                store.root,
                f"DIRECTOR #{plan_id} ready -> [{summary}] "
                f"(tok={call_res.input_tokens}/{call_res.output_tokens})",
            )
            return "ready"
        except ProviderQuotaError:
            raise
        except Exception as exc:
            plan_id = store.record_plan(
                trigger=trigger, at_completed=counts["done"], tier=tier, model_id=model.model_id,
                status="failed", plan=None, error=str(exc),
                input_tokens=0, output_tokens=0, cost_usd=0.0, simulated=False,
            )
            emit(store.root, f"DIRECTOR #{plan_id} failed ({exc}); using instant fallback policy")
            orders = _fallback_work_orders(store, config, task, snapshot, batch_size)
            applied = apply_director_decision(
                store, config, task, snapshot,
                {"portfolio_assessment": "fallback", "global_lessons": [], "work_orders": orders},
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
    """Resolve parent/partner artifacts for a claimed work order and render round_brief.md."""
    ablation = config.ablation
    direction = task.direction
    branch = str(order["branch"] or "main")
    action = str(order["action"] or "iterate")
    parent_id = int(order["parent_id"])
    partner_id = int(order["partner_id"]) if order["partner_id"] is not None else None
    runtime_budget_s = int(order["runtime_budget_s"] or config.search.soft_runtime_s)

    with store.connection() as conn:
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (parent_id,)).fetchone()
        partner = conn.execute("SELECT * FROM programs WHERE id=?", (partner_id,)).fetchone() if partner_id is not None else None

        recent_rows = conn.execute(
            """SELECT b.axis, b.hypothesis, b.rationale, b.status, b.accepted, b.delta, p.primary_metric
               FROM beliefs b LEFT JOIN programs p ON p.job_id = b.job_id
               WHERE b.branch=?
               ORDER BY b.job_id DESC LIMIT 6""",
            (branch,),
        ).fetchall()
        global_rows = conn.execute(
            f"""SELECT b.branch, b.axis, b.hypothesis, b.delta, p.primary_metric
                FROM beliefs b JOIN programs p ON p.job_id = b.job_id
                WHERE b.accepted=1 AND p.job_id IS NOT NULL
                ORDER BY p.primary_metric {direction.sql_order}, b.job_id DESC LIMIT 6""",
        ).fetchall()

    peer_summaries = []
    for peer in store.branch_champions(include_baseline=False):
        if str(peer["branch"]) == branch:
            continue
        with store.connection() as conn:
            b_row = conn.execute(
                "SELECT axis, hypothesis FROM beliefs WHERE job_id=?", (peer["job_id"],)
            ).fetchone()
        entry: dict[str, object] = {
            "branch": str(peer["branch"]),
            "program_id": int(peer["id"]),
            "axis": b_row["axis"] if b_row else "",
            "hypothesis": b_row["hypothesis"] if b_row else "",
        }
        if ablation.enable_feedback and peer["primary_metric"] is not None:
            entry["primary_metric"] = round(float(peer["primary_metric"]), 5)
        peer_summaries.append(entry)

    parent_diag = _load_diag(store, parent["diagnostics_path"]) if parent["diagnostics_path"] else None

    partner_source = None
    partner_gaps: list[dict] = []
    if action == "synthesize" and partner is not None and ablation.enable_planning:
        sp = store.root / partner["solution_path"]
        if sp.is_file():
            partner_source = sp.read_text(encoding="utf-8", errors="replace")
        if ablation.enable_feedback and partner["diagnostics_path"]:
            partner_gaps = partner_slice_gaps(
                parent_diag, _load_diag(store, partner["diagnostics_path"]), direction,
            )

    ens_weak: list[dict] = []
    if ablation.enable_planning and ablation.enable_feedback and action in {"iterate", "synthesize"}:
        ens, _ = _evaluate_archive_ensemble(store, task, data)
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
        item = {"branch": str(r["branch"]), "axis": r["axis"], "hypothesis": r["hypothesis"]}
        if ablation.enable_feedback and r["primary_metric"] is not None:
            item["primary_metric"] = round(float(r["primary_metric"]), 5)
        global_confirmed.append(item)

    route = Route(
        branch=branch,
        parent_id=parent_id,
        partner_id=partner_id if (action == "synthesize" and ablation.enable_planning) else None,
        tier="main",
        action=action,
        work_order_id=int(order["id"]),
    )
    brief = render_round_brief(
        route=route,
        metric_name=task.metric_name,
        direction=direction,
        goal=str(order["goal"]),
        runtime_budget_s=runtime_budget_s,
        timeout_s=config.execution.timeout_s,
        overfit_margin=config.search.overfit_margin,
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
    runtime_budget_s: int,
    timeout_s: int,
    overfit_margin: float,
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
        f"- Action: `{route.action}` | Branch: `{route.branch}` | Parent: `P{route.parent_id}`",
        f"- Metric: `{metric_name}` ({direction.value})",
        f"- Target full-CV runtime: `<= {runtime_budget_s}s` (hard wall-clock timeout `{timeout_s}s`)",
        f"- Generalization & capacity balance: `overfit_gap` is penalized only above `{overfit_margin}` "
        f"(avoid underfitting — do not starve tree capacity, histogram bins, or boosting rounds with tiny inner "
        f"subsamples; tighten regularization only when `overfit_gap > {overfit_margin}`, while keeping `fold_std` low)",
    ]
    if route.action == "branch":
        parts.append(
            "- New branch: build a clean, genuine standalone specialist implementation of the requested "
            "model family or formulation (do NOT wrap baseline P1; every valid candidate is archived "
            "automatically for the outer OOF ensemble)."
        )
    parts.extend(["", "**Directive:**", goal])

    if route.action == "synthesize" and ablation.enable_planning and partner_source is not None:
        parts.extend([
            "",
            f"### Synthesis Partner (`P{route.partner_id}`)",
            "Selectively integrate the high-impact components from the partner below into your parent "
            "solution while keeping this branch's model family clean and distinct. Never copy-paste wholesale.",
        ])
        if ablation.enable_feedback and partner_gaps:
            parts.extend([
                "High-volume slices where partner outperforms parent:",
                "```json",
                json.dumps(partner_gaps, indent=2),
                "```",
            ])
        parts.extend(["```python", partner_source, "```"])

    if ablation.enable_planning and ablation.enable_feedback and ensemble_weak:
        parts.extend([
            "",
            "### Current Archive Ensemble Weakest High-Volume Slices",
            "High-volume slices where the current blended ensemble has the largest residual error:",
            "```json",
            json.dumps(ensemble_weak, indent=2),
            "```",
        ])

    context_blocks: list[str] = []
    if ablation.enable_feedback:
        parent_summary = {
            "program_id": parent["id"],
            "branch": parent.get("branch"),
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
            mem_lines.extend(["Recent attempts on this branch:", "```json", json.dumps(recent_history, indent=2), "```"])
        if global_confirmed:
            mem_lines.extend(["Top archived programs across tree:", "```json", json.dumps(global_confirmed, indent=2), "```"])
        if peer_summaries:
            mem_lines.extend([
                "Other active branches in the archive (stay complementary):",
                "```json",
                json.dumps(peer_summaries, indent=2),
                "```",
            ])
        if len(mem_lines) > 1:
            context_blocks.append("\n".join(mem_lines))

    if ablation.enable_planning and global_lessons and route.action != "synthesize":
        lesson_lines = ["### Director Guardrails & Lessons"]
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
        "- Implement the full cohesive module-level upgrade specified in the Mission directive above "
        "(do not waste an entire evaluation round on a trivial single-column tweak). Keep each script as "
        "a clean, fast single-family specialist (or lightweight multi-seed bag of one family); the outer "
        "archive automatically ensembles complementary branches.",
        "- Keep code single-threaded (`n_jobs=1` / `nthread=1` / `thread_count=1`) and strictly leak-free "
        "(fit every encoder, scaler, selector, and inner-CV early-stopping split inside `fit_and_predict` "
        "using `train_df` only).",
        f"- Keep full CV runtime within `<= {runtime_budget_s}s` (hard kill at `{timeout_s}s`).",
    ]
    if has_check_script:
        contract_lines.append(
            "- Before finishing, run `python check_solution.py` to verify output contract, dev score, runtime, "
            "and `workspace/hypothesis.json`."
        )
    parts.extend(contract_lines)
    return "\n".join(parts) + "\n"
