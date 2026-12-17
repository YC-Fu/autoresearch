"""Low-frequency Milestone Advisor and Agent-Native round brief builder (v5)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from threading import Lock

import numpy as np

from autoresearch.agent_adapter import AgentAdapter, ProviderQuotaError
from autoresearch.config import (
    DEFAULT_ENSEMBLE_CORR_THRESHOLD,
    DEFAULT_ENSEMBLE_MAX_MEMBERS,
    DEFAULT_ENSEMBLE_MAX_POOL,
    DEFAULT_ENSEMBLE_MIN_WEIGHT,
    AblationConfig,
    Config,
    SearchConfig,
)
from autoresearch.db import Store, event
from autoresearch.log import emit
from autoresearch.metrics import Direction, signed_improvement
from autoresearch.task import EnsembleResult, Task, evaluate_task_ensemble


ADVISOR_SYSTEM_PROMPT = """You are the low-frequency Milestone Research Advisor for an autonomous ML research team.

Each Research Agent is a capable ML engineer with its own branch experiment ledger (Validated Wins & Dead Ends), Fold-0 fast screening, multi-core CPU threads, and GPU access. You do NOT micromanage individual rounds. Instead, you intervene only at strategic milestones (opening, periodic portfolio reviews, and final feature confluence).

Your responsibilities:
1. Opening (`opening`): Read `program.md`, `eda_report.md`, and baseline P1 diagnostics carefully (sample size, feature types, spatial/temporal/sequential structure, missingness, target distribution, and evaluation contract). Define up to `max_active_branches` (prefer utilizing `max_active_branches` when budget >= 20) genuinely complementary modeling paradigms matched to the data structure, drawing freely across the full modeling spectrum (gradient-boosted trees with distinct builders/objectives, neural architectures suited to tabular/sequential/spatial inputs, bagged/random/extra trees, regularized linear/spline/GAM models, kernel/neighbor/local nonparametric estimators, or custom probabilistic/structural models). Never fill the opening portfolio with near-identical variants of a single paradigm, and never spawn multiple branches of the same model family. For ordinal or multi-class tasks where the evaluation contract supports 2D probability outputs, prefer probabilistic/ordinal formulations over plain 1D regression whenever they better align with the metric.
2. Milestone review (`milestone` / `stagnation`): Review branch ledgers (Validated Wins / Dead Ends), OOF error correlation matrix, current ensemble/stacking weights & LOO drops, and runtime efficiency.
   - Branches flagged as `STAGNANT` MUST either be retired (`retire_branches`) or receive an explicit paradigm `pivot` (`next_action: "pivot"`, resetting to baseline P1 when `next_parent_id` is omitted, updating `strategy`, and giving a concrete `next_directive`). The engine enforces automatic stop-loss retirement on persistently stagnant branches that are neither retired nor pivoted.
   - Use pairwise OOF error correlations (`HIGH_CORR` pairs) as an explicit diversity signal: NEVER assign `synthesize` feature-copying between already high-correlation tracks; instead differentiate their loss functions, feature representations, or model paradigms.
   - Update branch priorities and high-level strategic direction.
   - Only when clearly warranted, assign a one-shot `next_action` (`pivot`, `backtrack` with historical `next_parent_id`, or `synthesize` with `next_partner_id` to graft proven features across genuinely complementary branches).
   - Distill up to 6 concise cross-branch `global_lessons` grounded in observed CV evidence.
3. Final feature confluence (`confluence`): In the closing ~15% of budget, summarize the strongest validated features/encodings from the leading branches and assign one-shot `confluence` directives (with `next_partner_id` pointing to the strongest complementary feature pipeline) so each strong heterogeneous family absorbs the shared winning features and retrains.

Hard constraints on directives and strategies:
- Research Agents run in an isolated sandbox and can ONLY edit `workspace/solution.py` and run `check_solution.py`. They do NOT have access to archived OOF `.npy` files of other programs; offline ensemble/stacking selection is performed automatically by the engine.
- NEVER instruct a Research Agent to "compare archived OOF predictions", "verify blend weights locally", or "hold evaluation without editing code". Every directive must specify a concrete code/modeling/feature change to `workspace/solution.py`.
- NEVER put one-shot experiment instructions or "keep X fixed" micro-constraints into persistent `branch.strategy`. Put one-shot experiments ONLY in `next_directive` (which is consumed once). Keep `branch.strategy` high-level (model family, target formulation, and broad exploration themes) so agents do not repeat failed experiments and remain free to explore model capacity, features, and objectives.

Return ONLY a valid JSON object matching the requested schema (no prose outside JSON)."""


def _sanitize_slug(raw: str | None, fallback: str) -> str:
    if not raw:
        return fallback
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(raw).strip().lower()).strip("-_")
    if not slug or slug == "baseline":
        return fallback
    return slug[:32]


_EXACT_FAMILY_MAP: dict[str, str] = {
    "lgb": "lightgbm",
    "lgbm": "lightgbm",
    "lightgbm": "lightgbm",
    "xgb": "xgboost",
    "xgboost": "xgboost",
    "cb": "catboost",
    "catboost": "catboost",
    "torch": "pytorch",
    "pytorch": "pytorch",
    "mlp": "pytorch",
    "resnet": "pytorch",
    "tabnet": "pytorch",
    "neural": "pytorch",
    "neuralnet": "pytorch",
    "nn": "pytorch",
    "linear": "linear",
    "ridge": "linear",
    "lasso": "linear",
    "elasticnet": "linear",
    "logreg": "linear",
    "logistic": "linear",
    "logisticregression": "linear",
    "rf": "trees",
    "randomforest": "trees",
    "et": "trees",
    "extratrees": "trees",
    "histgb": "trees",
    "histgradientboosting": "trees",
}

_FRAMEWORK_TOKEN_MAP: dict[str, str] = {
    "lgb": "lightgbm",
    "lgbm": "lightgbm",
    "lightgbm": "lightgbm",
    "xgb": "xgboost",
    "xgboost": "xgboost",
    "catboost": "catboost",
    "torch": "pytorch",
    "pytorch": "pytorch",
    "tabnet": "pytorch",
}


def _normalize_family(raw: str | None) -> str:
    """Canonicalize model-family labels via exact/token matching without substring collisions."""
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", str(raw or "").lower()) if tok]
    if not tokens:
        return "custom"
    joined = "".join(tokens)
    if joined in _EXACT_FAMILY_MAP:
        return _EXACT_FAMILY_MAP[joined]
    for tok in tokens:
        if tok in _FRAMEWORK_TOKEN_MAP:
            return _FRAMEWORK_TOKEN_MAP[tok]
    return "-".join(tokens)[:24] or "custom"


def _load_diag(store: Store, diag_path: str | None) -> dict:
    if not diag_path:
        return {}
    path = store.root / diag_path
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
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
        item: dict[str, object] = {
            "program_id": int(row["id"]),
            "branch": row["branch"],
            "oof": oof,
            "primary_metric": float(row["primary_metric"]) if row["primary_metric"] is not None else None,
        }
        proba_rel = row["oof_proba_path"] if "oof_proba_path" in row.keys() else None
        if proba_rel:
            proba_path = store.root / proba_rel
            if proba_path.is_file():
                item["oof_proba"] = np.load(proba_path, allow_pickle=False).astype(np.float64, copy=False)
        cands.append(item)
    return cands


def evaluate_archive_ensemble(
    store: Store,
    task: Task,
    data: object | None,
    *,
    search: SearchConfig | None = None,
) -> tuple[EnsembleResult | None, list[dict]]:
    if data is None:
        return None, []
    max_pool = search.ensemble_max_pool if search is not None else DEFAULT_ENSEMBLE_MAX_POOL
    corr_threshold = search.ensemble_corr_threshold if search is not None else DEFAULT_ENSEMBLE_CORR_THRESHOLD
    min_weight = search.ensemble_min_weight if search is not None else DEFAULT_ENSEMBLE_MIN_WEIGHT
    max_members = search.ensemble_max_members if search is not None else DEFAULT_ENSEMBLE_MAX_MEMBERS
    rows = store.archive_ensemble_pool(max_pool=max_pool, corr_threshold=corr_threshold)
    cands = _load_oof_candidates(store, rows)
    if not cands:
        return None, []
    try:
        ens = evaluate_task_ensemble(task, data, cands, min_weight=min_weight, max_members=max_members)
    except Exception:
        return None, cands
    return ens, cands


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
    if not items:
        return []
    substantial = [item for item in items if not (item["count"] < 50 and item["share"] < 0.03)]
    return substantial if substantial else items


def ensemble_weak_slices(ens_diag: dict | None, direction: Direction, *, limit: int = 6) -> list[dict]:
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
        group_total = sum(int(b.get("count") or 0) for b in buckets.values() if isinstance(b, dict))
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
            if sdir is direction and mkey != "mae":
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


def partner_slice_gaps(
    parent_diag: dict | None,
    partner_diag: dict | None,
    direction: Direction,
    *,
    limit: int = 5,
) -> list[dict]:
    if not isinstance(parent_diag, dict) or not isinstance(partner_diag, dict):
        return []
    p_slices, q_slices = parent_diag.get("slices"), partner_diag.get("slices")
    if not isinstance(p_slices, dict) or not isinstance(q_slices, dict):
        return []
    gaps: list[dict] = []
    for group, buckets in p_slices.items():
        if not isinstance(buckets, dict) or not isinstance(q_slices.get(group), dict):
            continue
        group_total = sum(int(b.get("count") or 0) for b in buckets.values() if isinstance(b, dict))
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


def detect_advisor_trigger(store: Store, search: SearchConfig) -> str | None:
    """Return 'opening' | 'confluence' | 'milestone' | 'stagnation' | None."""
    active_branches = store.branches(active_only=True)
    counts = store.job_counts()
    completed = counts["done"]
    remaining = max(0, search.max_evaluations - counts["total"])

    if not active_branches:
        return "opening"
    if remaining <= 0:
        return None

    # Final feature confluence milestone: last ~15% of budget, triggered once.
    confluence_window = max(3, round(search.max_evaluations * 0.15))
    if (
        completed >= 3
        and remaining <= confluence_window
        and not store.has_advisory_trigger("confluence")
    ):
        return "confluence"

    latest = store.latest_advisory(ok_only=False)
    last_completed = int(latest["at_completed"]) if latest is not None else 0
    since_last = completed - last_completed
    milestone_every = search.resolved_milestone_every

    # Don't trigger another routine milestone once inside the confluence window.
    if remaining <= confluence_window:
        return None

    # Grid-aligned milestone checkpoints prevent cumulative phase drift when concurrent jobs finish together.
    last_milestone = store.latest_advisory(ok_only=False, trigger="milestone")
    last_milestone_at = int(last_milestone["at_completed"]) if last_milestone is not None else 0
    next_milestone_at = ((last_milestone_at // milestone_every) + 1) * milestone_every
    milestone_cooldown = min(milestone_every, max(2, milestone_every // 2))
    if completed >= next_milestone_at and since_last >= milestone_cooldown:
        return "milestone"

    # Trigger early when any active branch reaches the stagnation threshold after cooldown.
    min_cooldown = max(3, milestone_every // 2)
    stagnation_limit = max(1, int(search.stagnation_limit))
    if (
        completed >= min_cooldown
        and since_last >= min_cooldown
        and any(int(b["stagnation"] or 0) >= stagnation_limit for b in active_branches)
    ):
        return "stagnation"

    return None


def _default_opening_branches(max_active: int) -> list[dict]:
    templates = [
        (
            "track-1",
            "paradigm-1",
            "Primary modeling paradigm selected from program.md and eda_report.md with strong leak-free domain features.",
        ),
        (
            "track-2",
            "paradigm-2",
            "Complementary second modeling paradigm with distinct inductive bias, loss formulation, or data representation.",
        ),
        (
            "track-3",
            "paradigm-3",
            "Third distinct modeling paradigm targeting residual error patterns not captured by peer tracks.",
        ),
        (
            "track-4",
            "paradigm-4",
            "Fourth complementary modeling paradigm exploring alternative structure, feature views, or nonparametric/neural representations.",
        ),
    ]
    cap = max(1, min(len(templates), max_active))
    return [
        {"name": name, "family": fam, "strategy": strat, "priority": max(1, cap - i)}
        for i, (name, fam, strat) in enumerate(templates[:cap])
    ]


def _default_no_planning_branches() -> list[dict]:
    return [
        {"name": "track-1", "family": "autonomous", "strategy": "Autonomous modeling and feature engineering track 1.", "priority": 1},
        {"name": "track-2", "family": "autonomous", "strategy": "Autonomous modeling and feature engineering track 2.", "priority": 1},
        {"name": "track-3", "family": "autonomous", "strategy": "Autonomous modeling and feature engineering track 3.", "priority": 1},
    ]


def _full_code(path: Path, max_chars: int = 10_000) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n# ... truncated {len(text) - max_chars} chars ...\n"


def build_advisor_prompt(
    store: Store,
    config: Config,
    task: Task,
    data: object | None,
    trigger: str,
    *,
    ens: EnsembleResult | None = None,
) -> str:
    search = config.search
    ablation = config.ablation
    counts = store.job_counts()
    baseline = store.baseline()
    winner = store.winner() if baseline is not None else None
    remaining = max(0, search.max_evaluations - counts["total"])

    program_md = task.program_md_path.read_text(encoding="utf-8", errors="replace").strip()
    if len(program_md) > 4000:
        program_md = program_md[:4000] + "\n..."

    eda_path = store.root / "eda_report.md"
    eda_md = eda_path.read_text(encoding="utf-8", errors="replace").strip() if eda_path.is_file() else ""
    if len(eda_md) > 4500:
        eda_md = eda_md[:4500] + "\n..."

    parts = [
        f"# Milestone Research Advisor ({trigger})",
        f"- Task: `{task.name}` | Metric: `{task.metric_name}` ({task.direction.value})",
        f"- Progress: `{counts['done']}/{search.max_evaluations}` evaluated | `{remaining}` remaining",
        f"- Max active branches: `{search.max_active_branches}` (target genuinely heterogeneous model families)",
        f"- Hardware: `{config.resolved_evaluator_threads}` CPU threads/evaluator + NVIDIA GPU available | hard timeout=`{config.execution.timeout_s}s`",
        "",
        "## Task Specification (program.md)",
        program_md,
    ]

    if baseline is not None:
        base_extra = (
            f" (fold_std={baseline['fold_std']:.4f}, overfit_gap={baseline['overfit_gap']})"
            if ablation.enable_feedback
            else ""
        )
        parts.extend([
            "",
            "## Baseline & Current Global Winner",
            f"- Baseline: `P{baseline['id']}` {task.metric_name}=`{baseline['primary_metric']:.5f}`{base_extra}",
        ])
        if winner is not None and int(winner["id"]) != int(baseline["id"]):
            win_extra = (
                f" (fold_std={winner['fold_std']:.4f}, overfit_gap={winner['overfit_gap']})"
                if ablation.enable_feedback
                else ""
            )
            parts.append(
                f"- Global Winner: `P{winner['id']}` [`{winner['branch']}`] "
                f"{task.metric_name}=`{winner['primary_metric']:.5f}`{win_extra}"
            )

    if trigger == "opening":
        if eda_md:
            parts.extend(["", "## Initialization EDA Report (Step 0)", eda_md])
        if baseline is not None:
            base_code = _full_code(store.root / baseline["solution_path"], max_chars=6_000)
            parts.extend(["", "## Baseline Solution Source (P1)", "```python", base_code, "```"])
        parts.extend([
            "",
            "## Opening Milestone Task",
            f"Design {min(3, search.max_active_branches)} to {search.max_active_branches} genuinely complementary "
            "model-family branches grounded in `program.md` and `eda_report.md` (no duplicate families and no "
            "redundant copies of a single paradigm). Select each paradigm, target formulation, and high-level "
            "research thesis from the task's actual data structure; the Research Agents will autonomously design "
            "and iterate experiments within each branch.",
        ])
    else:
        if ablation.enable_feedback and ens is None:
            ens, _ = evaluate_archive_ensemble(store, task, data, search=search)
        with store.connection() as conn:
            prog_branches = {
                int(r["id"]): str(r["branch"])
                for r in conn.execute("SELECT id, branch FROM programs WHERE accepted=1")
            }
            done_by_branch = {
                str(r["branch"]): (int(r["cnt"]), float(r["avg_rt"] or 0.0))
                for r in conn.execute(
                    """SELECT branch, COUNT(*) AS cnt,
                              AVG(CAST(json_extract(result, '$.duration_s') AS REAL)) AS avg_rt
                       FROM jobs WHERE state='done' GROUP BY branch"""
                ).fetchall()
            }

        if ablation.enable_feedback and ens is not None:
            method = ens.extra.get("method", "linear_blend")
            parts.extend([
                "",
                "## Current Archive Ensemble / Stacking Status",
                f"- Method: `{method}` | Best single: `P{ens.best_single_id}` [`{prog_branches.get(ens.best_single_id, '?')}`] = `{ens.best_single_metric:.5f}`",
                f"- Ensemble/Stacking score: `{ens.ensemble_metric:.5f}` (gain=`{ens.gain:+.5f}`, active_members=`{len(ens.weights)}`)",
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
                high_corr = [
                    {
                        "a": int(p["a"]),
                        "a_branch": prog_branches.get(int(p["a"]), "?"),
                        "b": int(p["b"]),
                        "b_branch": prog_branches.get(int(p["b"]), "?"),
                        "corr": round(float(p["corr"]), 5),
                    }
                    for p in shown
                    if float(p["corr"]) >= search.high_corr_threshold
                ]
                if high_corr:
                    parts.append(
                        f"- HIGH_CORR warning (corr >= {search.high_corr_threshold:.3f}; "
                        "do NOT assign `synthesize` between these pairs — differentiate loss/features/paradigm instead): "
                        + json.dumps(high_corr[:8])
                    )

        section_title = "## Branch Status & Experiment Ledgers" if ablation.enable_memory else "## Branch Status"
        parts.extend(["", section_title])
        for br in store.branches(active_only=False):
            bname = str(br["name"])
            best = store.branch_best_program(bname)
            evals, avg_rt = done_by_branch.get(bname, (0, 0.0))
            best_pid = int(best["id"]) if best is not None else None
            best_metric = f"{best['primary_metric']:.5f}" if best is not None and best["primary_metric"] is not None else "n/a"
            ens_tag = ""
            if ablation.enable_feedback:
                ens_w = round(float(ens.weights.get(best_pid, 0.0)), 4) if (ens is not None and best_pid is not None) else 0.0
                ens_tag = f", ens_w={ens_w}"
            stag = int(br["stagnation"] or 0)
            stag_flag = ""
            if br["state"] == "active" and stag >= search.stagnation_limit + 1:
                stag_flag = " [STAGNANT: AUTO-RETIRE IF NOT RETIRED OR PIVOTED]"
            elif br["state"] == "active" and stag >= search.stagnation_limit:
                stag_flag = " [STAGNANT: retire or pivot required]"
            parts.append(
                f"### Branch `{bname}` ({br['state']}, family=`{br['family']}`, priority={br['priority']}, "
                f"evals={evals}, stagnation={stag}, avg_rt={avg_rt:.1f}s, "
                f"best=P{best_pid}:{best_metric}{ens_tag}){stag_flag}"
            )
            parts.append(f"- Strategy: {br['strategy']}")
            if ablation.enable_memory:
                ledger = store.branch_ledger(bname, limit_wins=8, limit_dead_ends=6)
                if ledger["validated_wins"]:
                    parts.append("- Validated Wins:")
                    for row in ledger["validated_wins"]:
                        changes = json.loads(row["changes_json"])
                        delta_s = f"{row['delta_vs_parent']:+.5f}" if row["delta_vs_parent"] is not None else "n/a"
                        eg_s = f" ens_gain=+{row['ensemble_gain']:.5f}" if (ablation.enable_feedback and row["ensemble_gain"]) else ""
                        gap_s = f" gap={row['overfit_gap']:.4f}" if (ablation.enable_feedback and row["overfit_gap"] is not None) else ""
                        parts.append(
                            f"  - P{row['program_id']} ({row['reason']} delta={delta_s}{eg_s}{gap_s}): "
                            f"{'; '.join(changes[:3])}"
                        )
                else:
                    parts.append("- Validated Wins: (none yet)")
                if ledger["dead_ends"]:
                    parts.append("- Dead Ends:")
                    for row in ledger["dead_ends"]:
                        delta_s = f"{row['delta_vs_parent']:+.5f}" if row["delta_vs_parent"] is not None else "n/a"
                        parts.append(f"  - J{row['job_id']} ({row['reason']}, delta={delta_s}): {row['hypothesis'][:120]}")

        if trigger == "confluence":
            parts.extend([
                "",
                "## Final Feature Confluence Milestone",
                f"Only `{remaining}` evaluation(s) remain. Issue a confluence directive for each strong active "
                "heterogeneous branch, setting `next_action: 'confluence'`, `next_partner_id` to a strong "
                "complementary branch program, and `next_directive` guiding feature/encoding integration while "
                "keeping each branch's model family distinct.",
            ])
        else:
            review_bits = ["Evaluate portfolio ROI and branch efficiency."]
            if ablation.enable_feedback:
                review_bits.append("Account for OOF diversity and ensemble contributions.")
            review_bits.append(
                "Retire weak branches if exhausted, or issue a one-shot `pivot` for underperforming high-potential "
                "families whose formulation needs replacement; adjust priorities/strategies and optionally assign "
                "`backtrack` or `synthesize`."
            )
            if ablation.enable_memory:
                review_bits.append("Distill up to 6 concise cross-branch `global_lessons`.")
            parts.extend(["", "## Milestone Review Task", " ".join(review_bits)])

    example_schema = {
        "assessment": "2-3 sentence strategic assessment of portfolio performance and bottlenecks.",
        "global_lessons": (
            ["Up to 6 empirical cross-branch lessons grounded in observed 5-fold CV results."]
            if ablation.enable_memory
            else []
        ),
        "retire_branches": [],
        "branches": [
            {
                "name": "track-alpha",
                "family": "model-family",
                "priority": 3,
                "strategy": "High-level modeling and feature thesis for this paradigm.",
                "next_action": None,
                "next_parent_id": None,
                "next_partner_id": None,
                "next_directive": None,
            }
        ],
    }
    parts.extend([
        "",
        "## Required JSON Output Schema",
        "Return ONLY valid JSON matching:",
        "```json",
        json.dumps(example_schema, indent=2),
        "```",
    ])
    return "\n".join(parts)


def parse_advisor_json(text: str) -> dict:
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
        raise ValueError(f"Advisor output is not a valid JSON object: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Advisor output must be a JSON object")

    assessment = str(raw.get("assessment") or "").strip()
    lessons = [str(item).strip() for item in (raw.get("global_lessons") or []) if str(item).strip()][:6]
    retire = [str(item).strip() for item in (raw.get("retire_branches") or []) if str(item).strip()]
    branches_raw = raw.get("branches") or []
    if not isinstance(branches_raw, list):
        raise ValueError("Advisor output 'branches' must be a list")

    branches: list[dict] = []
    for item in branches_raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        strategy = str(item.get("strategy") or "").strip()
        family = str(item.get("family") or name or "custom").strip()
        if not name or not strategy:
            continue
        try:
            priority = max(1, min(5, int(item.get("priority") or 1)))
        except (TypeError, ValueError):
            priority = 1
        next_action = item.get("next_action")
        if next_action is not None:
            next_action = str(next_action).strip().lower()
            if next_action not in {"backtrack", "synthesize", "confluence", "pivot"}:
                next_action = None
        next_parent_id = item.get("next_parent_id")
        try:
            next_parent_id = int(next_parent_id) if next_parent_id is not None else None
        except (TypeError, ValueError):
            next_parent_id = None
        next_partner_id = item.get("next_partner_id")
        try:
            next_partner_id = int(next_partner_id) if next_partner_id is not None else None
        except (TypeError, ValueError):
            next_partner_id = None
        next_directive = item.get("next_directive")
        next_directive = str(next_directive).strip() if next_directive else None
        branches.append({
            "name": name,
            "family": family,
            "priority": priority,
            "strategy": strategy,
            "next_action": next_action,
            "next_parent_id": next_parent_id,
            "next_partner_id": next_partner_id,
            "next_directive": next_directive,
        })
    return {
        "assessment": assessment,
        "global_lessons": lessons,
        "retire_branches": retire,
        "branches": branches,
    }


def apply_advisor_decision(
    store: Store,
    config: Config,
    task: Task,
    parsed: dict,
    *,
    trigger: str,
    advisory_id: int | None,
    ens: EnsembleResult | None = None,
) -> list[str]:
    """Validate and apply Advisor branch portfolio decisions, enforcing active bounds, heterogeneity, and guardrails."""
    max_active = max(1, int(config.search.max_active_branches))
    high_corr_threshold = float(config.search.high_corr_threshold)
    hard_stagnation_limit = max(2, int(config.search.stagnation_limit) + 1)
    with store.connection() as conn:
        accepted_progs = {
            int(r["id"]): dict(r)
            for r in conn.execute("SELECT id, branch, oof_path FROM programs WHERE accepted=1")
        }

    pair_corr: dict[tuple[int, int], float] = {}
    if ens is not None and ens.pairwise_corr:
        for pair in ens.pairwise_corr:
            try:
                a, b = int(pair["a"]), int(pair["b"])
                pair_corr[(min(a, b), max(a, b))] = float(pair["corr"])
            except (KeyError, TypeError, ValueError):
                continue

    existing_active = {str(r["name"]): dict(r) for r in store.branches(active_only=True)}
    best_prog_by_branch: dict[str, int] = {}
    for bname in existing_active:
        best_row = store.branch_best_program(bname)
        if best_row is not None:
            best_prog_by_branch[bname] = int(best_row["id"])

    # 1. Process retirements while protecting at least 1 active branch.
    retired_set: set[str] = set()
    if trigger != "opening":
        for raw_name in parsed.get("retire_branches", []):
            slug = _sanitize_slug(raw_name, "")
            if slug in existing_active and len(existing_active) - len(retired_set) > 1:
                store.retire_branch(slug)
                retired_set.add(slug)

    # 2. Apply branch creates/updates with active-count convergence, family dedup, and high-corr guardrails.
    current_active_names = {name for name in existing_active if name not in retired_set}
    seen_families: set[str] = {
        _normalize_family(existing_active[name]["family"]) for name in current_active_names
    } if trigger != "opening" else set()
    applied_names: list[str] = []
    pivoted_or_changed: set[str] = set()
    guardrail_notes: list[dict[str, object]] = []

    for idx, item in enumerate(parsed.get("branches", []), start=1):
        slug = _sanitize_slug(item["name"], f"track-{idx}")
        if slug in retired_set:
            continue
        is_new = slug not in current_active_names
        fam_key = _normalize_family(item["family"])

        if is_new:
            if len(current_active_names) >= max_active:
                continue
            # Prevent same-family proliferation when opening or adding tracks.
            if fam_key != "custom" and fam_key in seen_families:
                continue

        next_parent_id = item["next_parent_id"]
        if next_parent_id is not None and next_parent_id not in accepted_progs:
            next_parent_id = None
        next_partner_id = item["next_partner_id"]
        if next_partner_id is not None:
            partner = accepted_progs.get(next_partner_id)
            if partner is None or partner["oof_path"] is None or next_partner_id == next_parent_id:
                next_partner_id = None
        next_action = item["next_action"]
        if next_action == "synthesize" and next_partner_id is not None:
            eff_parent = next_parent_id if next_parent_id is not None else best_prog_by_branch.get(slug)
            if eff_parent is not None:
                corr = pair_corr.get((min(eff_parent, next_partner_id), max(eff_parent, next_partner_id)))
                if corr is not None and corr >= high_corr_threshold:
                    guardrail_notes.append({
                        "action": "blocked_high_corr_synthesize",
                        "branch": slug,
                        "parent_id": eff_parent,
                        "partner_id": next_partner_id,
                        "corr": round(corr, 5),
                    })
                    next_action = None
                    next_partner_id = None
        if next_action == "synthesize" and next_partner_id is None:
            next_action = None
        if next_action == "backtrack" and next_parent_id is None:
            next_action = None

        prev_fam = _normalize_family(existing_active[slug]["family"]) if slug in existing_active else None
        family_changed = prev_fam is not None and fam_key != prev_fam
        if next_action == "pivot" or family_changed:
            pivoted_or_changed.add(slug)

        store.upsert_branch(
            name=slug,
            family=item["family"],
            strategy=item["strategy"],
            priority=item["priority"],
            state="active",
            next_parent_id=next_parent_id,
            next_partner_id=next_partner_id,
            next_action=next_action,
            next_directive=item["next_directive"],
            reset_stagnation=(next_action == "pivot" or family_changed),
        )
        current_active_names.add(slug)
        seen_families.add(fam_key)
        applied_names.append(slug)

    # 2b. Engine-enforced stagnation stop-loss: auto-retire branches at stagnation >= stagnation_limit + 1
    #     that were neither retired nor pivoted/family-changed during milestone/stagnation reviews.
    if trigger in {"milestone", "stagnation"} and len(current_active_names) > 1:
        stagnant_candidates = [
            (name, int(existing_active[name]["stagnation"] or 0), int(existing_active[name]["priority"] or 1))
            for name in current_active_names
            if name in existing_active
            and name not in pivoted_or_changed
            and int(existing_active[name]["stagnation"] or 0) >= hard_stagnation_limit
        ]
        stagnant_candidates.sort(key=lambda item: (-item[1], item[2], item[0]))
        for name, stag, _ in stagnant_candidates:
            if len(current_active_names) <= 1:
                break
            store.retire_branch(name)
            current_active_names.discard(name)
            guardrail_notes.append({
                "action": "auto_retire_stagnant",
                "branch": name,
                "stagnation": stag,
                "limit": hard_stagnation_limit,
            })

    if guardrail_notes:
        with store.connection(write=True) as conn:
            for note in guardrail_notes:
                event(conn, "advisor_guardrail", {"advisory_id": advisory_id, "trigger": trigger, **note})

    # 3. On opening, ensure we have at least 3 heterogeneous tracks (up to max_active).
    if trigger == "opening" and len(current_active_names) < min(3, max_active):
        for tpl in _default_opening_branches(max_active):
            if len(current_active_names) >= min(3, max_active):
                break
            fam_key = _normalize_family(tpl["family"])
            if tpl["name"] in current_active_names or fam_key in seen_families:
                continue
            store.upsert_branch(
                name=tpl["name"],
                family=tpl["family"],
                strategy=tpl["strategy"],
                priority=tpl["priority"],
                state="active",
            )
            current_active_names.add(tpl["name"])
            seen_families.add(fam_key)
            applied_names.append(tpl["name"])

    # Guarantee at least one active branch exists.
    if not store.branches(active_only=True):
        fallback_list = _default_opening_branches(max_active)
        for tpl in fallback_list:
            store.upsert_branch(
                name=tpl["name"],
                family=tpl["family"],
                strategy=tpl["strategy"],
                priority=tpl["priority"],
                state="active",
            )
            current_active_names.add(tpl["name"])
            applied_names.append(tpl["name"])

    # 4. Update Global Lessons (Layer 3 memory, max 6) only when memory is enabled.
    if config.ablation.enable_memory and parsed.get("global_lessons"):
        store.replace_global_lessons(advisory_id, parsed["global_lessons"])

    return sorted(current_active_names)


def maybe_run_advisor(
    store: Store,
    config: Config,
    adapter: AgentAdapter,
    task: Task,
    data: object | None,
    advisor_lock: Lock,
) -> str | None:
    """Invoke the low-frequency Milestone Advisor ONLY on opening, milestone/stagnation, or confluence.

    Returns the trigger name if an advisory ran, else None.
    """
    with advisor_lock:
        counts = store.job_counts()
        if counts["total"] >= config.search.max_evaluations:
            return None

        if not config.ablation.enable_planning:
            if not store.branches(active_only=True):
                defaults = _default_no_planning_branches()
                for item in defaults:
                    store.upsert_branch(
                        name=item["name"],
                        family=item["family"],
                        strategy=item["strategy"],
                        priority=item["priority"],
                        state="active",
                    )
                store.record_advisory(
                    trigger="opening_no_plan",
                    at_completed=0,
                    tier="fallback",
                    model_id="deterministic",
                    status="ok",
                    payload={"assessment": "Planning disabled; initialized deterministic tracks.",
                             "global_lessons": [], "retire_branches": [], "branches": defaults},
                    error=None,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    simulated=True,
                )
                return "opening_no_plan"
            return None

        trigger = detect_advisor_trigger(store, config.search)
        if trigger is None:
            return None

        model = config.advisor_model
        tier = config.advisor_tier
        ens = None
        if trigger != "opening" and config.ablation.enable_feedback:
            ens, _ = evaluate_archive_ensemble(store, task, data, search=config.search)
        prompt = build_advisor_prompt(store, config, task, data, trigger, ens=ens)
        seq = len(store.advisories()) + 1
        trace_dir = store.root / "advisories" / f"{seq:03d}_{trigger}"
        emit(
            store.root,
            f"ADVISOR({tier}:{model.model_id}) {trigger} @ {counts['done']}/{config.search.max_evaluations}...",
        )
        try:
            call_res = adapter.plan(prompt, model, system_prompt=ADVISOR_SYSTEM_PROMPT, trace_dir=trace_dir)
            parsed = parse_advisor_json(call_res.text)
            adv_id = store.record_advisory(
                trigger=trigger,
                at_completed=counts["done"],
                tier=tier,
                model_id=model.model_id,
                status="ok",
                payload=parsed,
                error=None,
                input_tokens=call_res.input_tokens,
                output_tokens=call_res.output_tokens,
                cost_usd=call_res.cost_usd,
                simulated=call_res.simulated,
            )
            active_names = apply_advisor_decision(
                store, config, task, parsed, trigger=trigger, advisory_id=adv_id, ens=ens,
            )
            emit(
                store.root,
                f"ADVISOR #{adv_id} ({trigger}) -> active={active_names} "
                f"(tok={call_res.input_tokens}/{call_res.output_tokens})",
            )
            return trigger
        except ProviderQuotaError:
            raise
        except Exception as exc:
            adv_id = store.record_advisory(
                trigger=trigger,
                at_completed=counts["done"],
                tier=tier,
                model_id=model.model_id,
                status="failed",
                payload=None,
                error=str(exc),
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                simulated=False,
            )
            emit(store.root, f"ADVISOR #{adv_id} ({trigger}) failed ({exc}); applying deterministic fallback")
            if trigger == "opening":
                defaults = _default_opening_branches(config.search.max_active_branches)
                apply_advisor_decision(
                    store, config, task,
                    {"assessment": "fallback", "global_lessons": [], "retire_branches": [], "branches": defaults},
                    trigger=trigger,
                    advisory_id=adv_id,
                )
            return trigger


def resolve_branch_ensemble_reference(
    store: Store,
    branch: str,
    parent_id: int,
    ens: EnsembleResult | None,
    *,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
) -> dict | None:
    """Return the branch's highest-ensemble-weight program if it differs from parent_id."""
    if ens is None or not ens.weights:
        return None
    with store.connection() as conn:
        rows = conn.execute(
            "SELECT * FROM programs WHERE accepted=1 AND branch=?",
            (branch,),
        ).fetchall()
    best_row = None
    best_weight = 0.0
    for row in rows:
        pid = int(row["id"])
        w = float(ens.weights.get(pid, 0.0))
        if w >= min_weight and w > best_weight:
            best_weight = w
            best_row = row
    if best_row is None or int(best_row["id"]) == parent_id:
        return None
    return {
        "program_id": int(best_row["id"]),
        "solution_path": best_row["solution_path"],
        "primary_metric": float(best_row["primary_metric"]) if best_row["primary_metric"] is not None else None,
        "ensemble_weight": round(best_weight, 4),
    }


def build_round_brief(
    store: Store,
    job_id: int,
    assignment: dict,
    config: Config,
    task: Task,
    data: object | None,
    *,
    has_check_script: bool = False,
) -> tuple[str, str, Path | None, Path | None]:
    """Assemble round_brief.md and optional read-only sandbox reference paths for one Research Agent round.

    Returns (parent_solution_rel_path, brief_markdown, partner_solution_abs_path, ensemble_ref_abs_path).
    """
    ablation = config.ablation
    direction = task.direction
    branch = str(assignment["branch"])
    family = str(assignment["family"])
    strategy = str(assignment["strategy"])
    action = str(assignment["action"])
    parent_id = int(assignment["parent_id"])
    partner_id = int(assignment["partner_id"]) if assignment.get("partner_id") is not None else None
    directive = assignment.get("directive")

    with store.connection() as conn:
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (parent_id,)).fetchone()
        partner = conn.execute("SELECT * FROM programs WHERE id=?", (partner_id,)).fetchone() if partner_id is not None else None

    parent_diag = _load_diag(store, parent["diagnostics_path"]) if parent["diagnostics_path"] else None

    ens: EnsembleResult | None = None
    ens_weak: list[dict] = []
    ens_ref: dict | None = None
    ens_ref_path: Path | None = None
    if ablation.enable_feedback:
        ens, _ = evaluate_archive_ensemble(store, task, data, search=config.search)
        if ens is not None:
            ens_ref = resolve_branch_ensemble_reference(
                store, branch, parent_id, ens, min_weight=config.search.ensemble_min_weight,
            )
            if ens_ref is not None:
                cand_path = store.root / ens_ref["solution_path"]
                if cand_path.is_file():
                    ens_ref_path = cand_path
            if len(ens.weights) >= 2 and task.ensemble_diagnostics is not None and data is not None:
                try:
                    ens_weak = ensemble_weak_slices(task.ensemble_diagnostics(data, ens.blended_oof), direction)
                except Exception:
                    ens_weak = []

    partner_path: Path | None = None
    partner_gaps: list[dict] = []
    if partner is not None and ablation.enable_planning and action in {"synthesize", "confluence"}:
        cand_partner = store.root / partner["solution_path"]
        if cand_partner.is_file():
            partner_path = cand_partner
        if ablation.enable_feedback and partner["diagnostics_path"]:
            partner_gaps = partner_slice_gaps(
                parent_diag, _load_diag(store, partner["diagnostics_path"]), direction,
            )

    ledger = store.branch_ledger(branch, limit_wins=10, limit_dead_ends=8) if ablation.enable_memory else {
        "validated_wins": [], "dead_ends": [],
    }
    global_lessons = store.global_lessons() if (ablation.enable_memory and ablation.enable_planning) else []

    peers: list[dict] = []
    if ablation.enable_memory:
        for br in store.branches(active_only=True):
            if str(br["name"]) == branch:
                continue
            b_best = store.branch_best_program(str(br["name"]))
            peer_entry: dict[str, object] = {
                "branch": str(br["name"]),
                "family": str(br["family"]),
                "strategy": str(br["strategy"]),
            }
            if b_best is not None:
                peer_entry["best_program_id"] = int(b_best["id"])
                if b_best["primary_metric"] is not None:
                    peer_entry["primary_metric"] = round(float(b_best["primary_metric"]), 5)
            peers.append(peer_entry)

    brief = render_round_brief(
        branch=branch,
        family=family,
        strategy=strategy,
        action=action,
        parent_id=parent_id,
        partner_id=partner_id if partner_path is not None else None,
        directive=directive if ablation.enable_planning else None,
        metric_name=task.metric_name,
        direction=direction,
        timeout_s=config.execution.timeout_s,
        evaluator_threads=config.resolved_evaluator_threads,
        sandbox_threads=config.execution.sandbox_threads,
        parent=dict(parent),
        parent_diag=parent_diag,
        partner_gaps=partner_gaps,
        ensemble_result=ens,
        ensemble_weak=ens_weak,
        ensemble_ref=ens_ref if ens_ref_path is not None else None,
        ledger=ledger,
        global_lessons=global_lessons,
        peers=peers,
        ablation=ablation,
        has_check_script=has_check_script,
    )
    return str(parent["solution_path"]), brief, partner_path, ens_ref_path


def render_round_brief(
    *,
    branch: str,
    family: str,
    strategy: str,
    action: str,
    parent_id: int,
    partner_id: int | None,
    directive: str | None,
    metric_name: str,
    direction: Direction,
    timeout_s: int,
    evaluator_threads: int,
    sandbox_threads: int,
    parent: dict,
    parent_diag: dict | None,
    partner_gaps: list[dict],
    ensemble_result: EnsembleResult | None,
    ensemble_weak: list[dict],
    ensemble_ref: dict | None,
    ledger: dict[str, list[dict]],
    global_lessons: list[str],
    peers: list[dict],
    ablation: AblationConfig,
    has_check_script: bool,
) -> str:
    """Render an Agent-Native round brief honoring all three ablation switches."""
    parts: list[str] = [
        "## Mission",
        f"- Branch: `{branch}` | Model Family: `{family}` | Action: `{action}` | Parent: `P{parent_id}`",
        f"- Metric: `{metric_name}` ({direction.value})",
        f"- Compute Resources: `{evaluator_threads}` CPU threads during 5-fold CV (`{sandbox_threads}` during sandbox check), "
        f"NVIDIA GPU available, hard wall-clock timeout `{timeout_s}s`",
        f"- Branch Strategy: {strategy}",
    ]
    if action == "pivot":
        parts.extend([
            "",
            "### Paradigm Pivot",
            f"This round is a paradigm pivot for branch `{branch}` (`{family}`) starting from `P{parent_id}`. "
            "Replace the prior formulation, objective, or architecture cleanly according to the updated Branch Strategy "
            "and Milestone Directive rather than making a minor tweak.",
        ])
    if directive:
        parts.extend(["", "### Milestone Directive", directive])
    if partner_id is not None:
        parts.extend([
            "",
            f"### Cross-Branch Reference (`P{partner_id}`)",
            "Read-only `partner_solution.py` is mounted in the sandbox root. Selectively integrate proven "
            "features/encodings into your branch while keeping your model family distinct.",
        ])
        if ablation.enable_feedback and partner_gaps:
            parts.extend(["High-weight slices where partner outperforms parent:", "```json", json.dumps(partner_gaps, indent=2), "```"])

    if ablation.enable_feedback and ensemble_ref is not None:
        parts.extend([
            "",
            f"### Branch Ensemble Reference (`P{ensemble_ref['program_id']}`)",
            f"Within branch `{branch}`, `P{ensemble_ref['program_id']}` currently holds the highest archive ensemble weight "
            f"(`weight={ensemble_ref['ensemble_weight']}`, `{metric_name}={ensemble_ref['primary_metric']:.5f}`), "
            f"different from your single-model parent `P{parent_id}`. Its read-only source is mounted at "
            "`ensemble_reference_solution.py` for reference.",
        ])

    # Parent Evaluation Status:
    # --no-feedback keeps ONLY basic 5-fold total score; full mode adds fine-grained diagnostics.
    parts.extend(["", "## Parent Evaluation Status"])
    if ablation.enable_feedback:
        parent_summary = {
            "program_id": parent["id"],
            "branch": parent.get("branch"),
            "primary_metric": parent["primary_metric"],
            "fold_std": parent["fold_std"],
            "overfit_gap": parent.get("overfit_gap"),
            "objective": parent["objective"],
        }
        parts.extend(["```json", json.dumps(parent_summary, indent=2), "```"])
        if parent_diag is not None:
            parts.extend(["Parent 5-fold diagnostics & error slices:", "```json", json.dumps(parent_diag, indent=2), "```"])
        if ensemble_result is not None and len(ensemble_result.weights) >= 1:
            ens_summary = {
                "method": ensemble_result.extra.get("method", "linear_blend"),
                "best_single_id": ensemble_result.best_single_id,
                "best_single_metric": round(ensemble_result.best_single_metric, 5),
                "ensemble_metric": round(ensemble_result.ensemble_metric, 5),
                "gain": round(ensemble_result.gain, 5),
                "weights": {f"P{k}": round(v, 4) for k, v in sorted(ensemble_result.weights.items(), key=lambda kv: -kv[1])},
                "pairwise_corr": ensemble_result.pairwise_corr[:8],
            }
            parts.extend(["Archive ensemble/stacking status:", "```json", json.dumps(ens_summary, indent=2), "```"])
        if ensemble_weak:
            parts.extend(["Ensemble weakest high-weight slices:", "```json", json.dumps(ensemble_weak, indent=2), "```"])
    else:
        # --no-feedback: retain ONLY basic 5-fold total score; suppress ALL fine-grained diagnostics.
        basic_status = {
            "program_id": parent["id"],
            "primary_metric": round(float(parent["primary_metric"]), 5) if parent.get("primary_metric") is not None else None,
        }
        parts.extend(["```json", json.dumps(basic_status, indent=2), "```"])

    # Structured Memory (Branch Ledger + Global Lessons + Peer Branches)
    if ablation.enable_memory:
        mem_parts: list[str] = []
        wins = ledger.get("validated_wins") or []
        dead_ends = ledger.get("dead_ends") or []
        if wins:
            mem_parts.append("### Validated Wins (Evaluator-Adjudicated)")
            for row in wins:
                changes = json.loads(row["changes_json"]) if isinstance(row.get("changes_json"), str) else row.get("changes", [])
                metric_s = f"{metric_name}={row['primary_metric']:.5f}" if row.get("primary_metric") is not None else ""
                delta_s = f"delta={row['delta_vs_parent']:+.5f}" if row.get("delta_vs_parent") is not None else ""
                if ablation.enable_feedback:
                    eg_s = f" ens_gain=+{row['ensemble_gain']:.5f}" if row.get("ensemble_gain") else ""
                    gap_s = f" overfit_gap={row['overfit_gap']:.4f}" if row.get("overfit_gap") is not None else ""
                else:
                    eg_s = ""
                    gap_s = ""
                mem_parts.append(
                    f"- `P{row['program_id']}` ({row['reason']}, {metric_s} {delta_s}{eg_s}{gap_s}): "
                    f"{'; '.join(changes[:4])}"
                )
        if dead_ends:
            mem_parts.append("### Dead Ends (Do Not Repeat Blindly)")
            for row in dead_ends:
                delta_s = f"delta={row['delta_vs_parent']:+.5f}" if row.get("delta_vs_parent") is not None else ""
                mem_parts.append(
                    f"- `J{row['job_id']}` ({row['reason']} {delta_s}): {row['hypothesis']}"
                )
        if ablation.enable_planning and global_lessons:
            mem_parts.append("### Global Lessons (Cross-Branch)")
            for lesson in global_lessons:
                mem_parts.append(f"- {lesson}")
        if peers:
            mem_parts.extend(["### Other Active Branches (Stay Complementary)", "```json", json.dumps(peers, indent=2), "```"])
        if mem_parts:
            parts.extend(["", "## Experiment Memory", "", *mem_parts])

    contract_lines = [
        "",
        "## Research Contract",
        "- Read `program.md`, `eda_report.md`, and `workspace/solution.py` before editing.",
        "- You own the hypothesis and engineering design for this branch. Build cohesive, high-impact improvements "
        "using full fold capacity and available CPU threads / GPU.",
        "- Edit ONLY `workspace/solution.py` and write `workspace/hypothesis.json` with keys: "
        "`hypothesis`, `rationale`, `axis`, `expected_slice_impact`, and `changes` (a list of concrete changes made). "
        "Declare what you changed and why; never self-judge whether it improved validation.",
        "- Keep all feature encoders, scalers, imputers, and early-stopping splits strictly leak-free (fit inside `fit_and_predict` using `train_df` only).",
        f"- Keep full 5-fold CV runtime within hard timeout `{timeout_s}s`.",
    ]
    if has_check_script:
        if ablation.enable_feedback:
            contract_lines.append(
                "- Run `python check_solution.py` to validate contracts and fast-screen on the isolated Fold-0 slice "
                "(at most 2–3 runs per round to discard clearly broken or negative-gain ideas; no brute-force sweeps; "
                "full 5-fold CV is the sole authoritative judge)."
            )
        else:
            contract_lines.append(
                "- Before finishing, run `python check_solution.py` to verify interface contract, output shapes/finiteness, "
                "and `workspace/hypothesis.json`."
            )
    parts.extend(contract_lines)
    return "\n".join(parts) + "\n"
