from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial

import numpy as np

from autoresearch.config import AblationConfig, SearchConfig
from autoresearch.db import Store, population
from autoresearch.metrics import Direction
from autoresearch.planner import (
    extract_slice_count,
    extract_slice_metric,
    is_tiny_tail_slice,
    island_plan_for,
    slice_group_totals,
)
from autoresearch.task import Task


@dataclass(frozen=True)
class Route:
    island: int
    generation: int
    parent_id: int
    partner_id: int | None
    tier: str
    reason: str


def _stagnation_due(stagnation: int, search: SearchConfig) -> bool:
    return stagnation > 0 and stagnation % search.stagnation_threshold == 0


def model_route(island, partner_id: int | None, search: SearchConfig) -> tuple[str, str]:
    escalate_tier = "pro" if search.pro_coding else "flash"
    if island["last_status"] is None:
        cold_tier = escalate_tier if island["stagnation"] <= 1 else "flash"
        return cold_tier, "cold_start"
    if island["last_status"] == "reset":
        return escalate_tier, "reset"
    if _stagnation_due(island["stagnation"], search):
        return escalate_tier, "stagnation"
    if partner_id is not None:
        return escalate_tier, "crossover"
    return "flash", "routine"


def objective(scores, search: SearchConfig, direction: Direction | str) -> float:
    overfit_gap = float(scores.get("overfit_gap") or 0.0)
    excess_overfit = max(0.0, overfit_gap - search.overfit_margin)
    penalty = search.acceptance_alpha * scores["fold_std"] + search.overfit_beta * excess_overfit
    return scores["mean_metric"] + Direction(direction).sign * penalty


def accepts(scores, parent, search: SearchConfig, direction: Direction | str) -> bool:
    direction = Direction(direction)
    return direction.sign * objective(scores, search, direction) < direction.sign * parent["objective"]


def _summarize_text(text: str | None, limit: int = 220) -> str:
    if not text:
        return ""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def _sanitize_archive(entries: list[dict] | None, ablation: AblationConfig) -> list[dict]:
    if not entries:
        return []
    sanitized = []
    for entry in entries:
        filtered = dict(entry)
        if not ablation.enable_feedback:
            filtered.pop("primary_metric", None)
            filtered.pop("fold_std", None)
        if not ablation.enable_memory:
            filtered.pop("axis", None)
            filtered.pop("hypothesis", None)
        sanitized.append(filtered)
    return sanitized


def _sanitize_other_islands(entries: list[dict] | None, ablation: AblationConfig) -> list[dict]:
    if not entries or not ablation.enable_memory:
        return []
    sanitized = []
    for entry in entries:
        filtered = dict(entry)
        if not ablation.enable_feedback:
            filtered.pop("primary_metric", None)
        sanitized.append(filtered)
    return sanitized


def _program_cleanliness(store: Store, program) -> tuple[float, int]:
    overfit_gap = float("inf")
    diag_rel = program["diagnostics_path"]
    if diag_rel:
        diag_path = store.root / diag_rel
        if diag_path.is_file():
            try:
                diag = json.loads(diag_path.read_text(encoding="utf-8"))
                if isinstance(diag, dict) and diag.get("overfit_gap") is not None:
                    overfit_gap = float(diag["overfit_gap"])
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
    line_count = 10**9
    sol_rel = program["solution_path"]
    if sol_rel:
        sol_path = store.root / sol_rel
        if sol_path.is_file():
            try:
                line_count = len(sol_path.read_text(encoding="utf-8").splitlines())
            except OSError:
                pass
    return overfit_gap, line_count


def _select_parent(store: Store, eligible: list, *, stagnation_due: bool,
                   rng: np.random.Generator) -> tuple[object, dict | None]:
    if len(eligible) == 1:
        return eligible[0], None
    pool = eligible[:3]
    top1 = pool[0]
    top1_clean = _program_cleanliness(store, top1)
    runner_ups = [(idx, prog, _program_cleanliness(store, prog)) for idx, prog in enumerate(pool[1:], start=1)]
    _, clean_alt, clean_metrics = min(runner_ups, key=lambda item: (item[2][0], item[2][1], item[0]))

    if stagnation_due:
        choice = 0 if rng.random() < 0.80 else 1
        parent = top1 if choice == 0 else clean_alt
        clean_ref = None
        if parent["id"] == top1["id"] and (clean_metrics[0] < top1_clean[0] or clean_metrics[1] < top1_clean[1]):
            clean_ref = {
                "program_id": int(clean_alt["id"]),
                "primary_metric": round(float(clean_alt["primary_metric"]), 6),
                "overfit_gap": round(clean_metrics[0], 5) if np.isfinite(clean_metrics[0]) else None,
                "solution_lines": clean_metrics[1] if clean_metrics[1] < 10**9 else None,
            }
        return parent, clean_ref

    rank_weights = np.array([0.85, 0.10, 0.05][: len(pool)], dtype=np.float64)
    rank_weights /= rank_weights.sum()
    return pool[int(rng.choice(len(pool), p=rank_weights))], None


def _partner_slice_gaps(
    parent_diag: dict | None,
    partner_diag: dict | None,
    metric_name: str,
    direction: Direction,
) -> list[dict[str, object]]:
    if not isinstance(parent_diag, dict) or not isinstance(partner_diag, dict):
        return []
    p_slices = parent_diag.get("slices")
    q_slices = partner_diag.get("slices")
    if not isinstance(p_slices, dict) or not isinstance(q_slices, dict):
        return []
    primary_key = metric_name.strip().lower()
    group_totals = slice_group_totals(p_slices)
    primary_gaps: list[tuple[float, dict[str, object]]] = []
    aux_gaps: list[tuple[float, dict[str, object]]] = []
    for group, p_buckets in p_slices.items():
        q_buckets = q_slices.get(group)
        if not isinstance(p_buckets, dict) or not isinstance(q_buckets, dict):
            continue
        group_key = str(group)
        group_total = group_totals.get(group_key, 0)
        for bucket, p_stats in p_buckets.items():
            q_stats = q_buckets.get(bucket)
            p_ext = extract_slice_metric(p_stats, metric_name, direction)
            q_ext = extract_slice_metric(q_stats, metric_name, direction)
            if p_ext is None or q_ext is None or p_ext[0] != q_ext[0]:
                continue
            count = extract_slice_count(p_stats)
            if count is None:
                count = extract_slice_count(q_stats)
            if is_tiny_tail_slice(count, group_total):
                continue
            metric_key, p_val, metric_dir = p_ext
            _, q_val, _ = q_ext
            advantage = float(metric_dir.sign * (p_val - q_val))
            if advantage <= 1e-4:
                continue
            share = (count / group_total) if (count is not None and group_total > 0) else None
            impact = advantage * share if share is not None else advantage
            row: dict[str, object] = {
                "slice": f"{group_key}/{bucket}",
                "metric": metric_key,
                "parent": round(p_val, 5),
                "partner": round(q_val, 5),
                "partner_advantage": round(advantage, 5),
            }
            if count is not None:
                row["count"] = count
            if share is not None:
                row["share"] = round(share, 4)
            if metric_key == primary_key:
                primary_gaps.append((impact, row))
            else:
                aux_gaps.append((impact, row))
    primary_gaps.sort(key=lambda pair: (-pair[0], str(pair[1]["slice"])))
    aux_gaps.sort(key=lambda pair: (-pair[0], str(pair[1]["slice"])))
    return [row for _, row in primary_gaps[:5]] + [row for _, row in aux_gaps[:3]]


def render_brief(route: Route, parent, *, metric_name: str, memory: dict | list[dict],
                 diagnostics: dict | None, partner_source: str | None, ablation: AblationConfig,
                 island_archive: list[dict] | None = None,
                 partner_blend: tuple[float, float] | None = None,
                 partner_slice_gaps: list[dict[str, object]] | None = None,
                 has_check_script: bool = False,
                 other_islands: list[dict] | None = None,
                 advisor_plan: dict | None = None,
                 clean_ancestor: dict | None = None) -> str:
    lines = ["# Round brief", "", f"Island {route.island}, generation {route.generation}.",
             f"Parent program {route.parent_id}.", "Test one coherent hypothesis in workspace/solution.py."]
    visible_other_islands = _sanitize_other_islands(other_islands, ablation)
    if visible_other_islands:
        lines.extend(["", "## Other islands' active approaches", "",
                      json.dumps(visible_other_islands, ensure_ascii=False)])
        if route.reason in {"cold_start", "reset"}:
            lines.append(
                "The sibling islands above are already pursuing these directions. Autonomously design a "
                "structurally distinct modeling paradigm, representation, or target formulation for this "
                "island rather than duplicating an existing island. Final cross-island ensembling is handled "
                "separately by the engine, so build a focused, deep implementation for your chosen paradigm. "
                "Make full effective use of the per-fold compute budget with proper regularization or early "
                "stopping; avoid tiny underfitted toy prototypes."
            )
        else:
            lines.append(
                "Maintain a distinct solution family on this island relative to the sibling islands above. "
                "Final cross-island ensembling is handled separately by the engine across islands, so "
                "prioritize deepening this island's own paradigm (higher data coverage, stronger features, "
                "better target or regularization) instead of bolting many unrelated sub-models onto one script."
            )
    elif route.reason in {"cold_start", "reset"}:
        lines.extend(["", "## Island direction", "",
                      "Autonomously choose a strong, clean modeling paradigm for this island. Other islands will "
                      "select distinct paradigms relative to yours, and final cross-island ensembling is handled "
                      "separately by the engine across islands. Build a full-strength, well-regularized "
                      "implementation (using early stopping or proper capacity within the fold budget) rather "
                      "than a tiny underfitted toy prototype."])
    if ablation.enable_planning and route.reason == "stagnation":
        lines.extend([
            "",
            "## Stagnation guidance",
            "",
            "Recent iterations on this island did not improve the island best. Avoid mechanically appending "
            "yet another weak sub-model to an already complex stack. Consider simplifying or pruning low-impact "
            "components to free compute budget for larger training coverage, stronger full-corpus priors, or a "
            "structural change in features, target, or model architecture.",
        ])
        if clean_ancestor is not None:
            lines.append(
                "Cleaner runner-up ancestor in this island's archive (consider simplifying back toward its "
                "structure if the current champion is bloated or overfitting): "
                + json.dumps(clean_ancestor, ensure_ascii=False)
            )
    lines.extend(["", "## Submission contract", "",
                  "Modify only workspace/solution.py and workspace/hypothesis.json.",
                  "You may replace the entire solution with a structurally different approach. "
                  "If the evidence points to a different method, route reconstruction, target, or model family, "
                  "propose that instead of a small feature patch; the diff may be large.",
                  "workspace/hypothesis.json must be a JSON object with exactly these four non-empty string fields:",
                  "hypothesis, rationale, axis, expected_slice_impact.",
                  "Do not create any other file in the sandbox."])
    if has_check_script:
        lines.extend([
            "Write workspace/solution.py and workspace/hypothesis.json, then run `python check_solution.py` "
            "to verify the contract, check for degenerate outputs, and inspect the bounded internal dev score.",
            "Do not write or run other test scripts, full cross-validation, parameter sweeps, or "
            "multi-process training. The engine runs the authoritative validation.",
        ])
    visible_archive = _sanitize_archive(island_archive, ablation)
    if len(visible_archive) > 1 and (ablation.enable_memory or ablation.enable_feedback):
        header = ("Active programs currently maintained on this island (ordered by objective):"
                  if ablation.enable_feedback else "Active programs currently maintained on this island:")
        lines.extend(["", "## Island archive", "", header, json.dumps(visible_archive, ensure_ascii=False)])
    if ablation.enable_memory:
        if isinstance(memory, dict):
            has_mem = bool(memory.get("island_recent") or memory.get("global_confirmed"))
            payload = json.dumps(memory, ensure_ascii=False) if has_mem else "No completed proposals yet."
        else:
            payload = json.dumps(memory, ensure_ascii=False) if memory else "No completed proposals yet."
        lines.extend(["", "## Experiment memory", "", payload])
    if ablation.enable_feedback:
        lines.extend(["", "## Evaluation feedback", "",
                      f"Parent validation {metric_name}: {parent['primary_metric']:.6f}.",
                      json.dumps(diagnostics, ensure_ascii=False) if diagnostics else "No slice diagnostics available."])
    if ablation.enable_planning:
        lines.extend(["", "## Research plan & advisor guidance", ""])
        if advisor_plan is not None:
            if advisor_plan.get("global_lessons"):
                lines.append("Global lessons: " + json.dumps(advisor_plan["global_lessons"], ensure_ascii=False))
            if advisor_plan.get("island_plan"):
                lines.append(
                    f"Island {route.island} plan (plan #{advisor_plan['plan_id']}, trigger={advisor_plan['trigger']}): "
                    + json.dumps(advisor_plan["island_plan"], ensure_ascii=False)
                )
            lines.append(
                "Follow this island's assigned paradigm and prioritize the concrete hypotheses above unless "
                "the latest diagnostics clearly show a higher-impact fix."
            )
        else:
            lines.append(
                "Choose one modeling change, feature improvement, or structurally different approach; "
                "name its expected slice impact and verify the contract before submission."
            )
    if ablation.enable_planning and partner_source is not None:
        blend_note = ""
        if partner_blend is not None:
            weight, gain = partner_blend
            blend_note = (
                f" An optimal convex residual blend ({weight:.0%} parent + {1.0 - weight:.0%} partner) "
                f"reduces OOF residual error by {gain:.5f}. Borrow the partner's strongest preprocessing, "
                f"data-hygiene, target, or representation ideas into this island's own family—or distill "
                f"compact, leak-free out-of-fold/disjoint-split summary features from the partner's "
                f"representation—rather than blindly stacking unrelated full model families inside one script."
            )
        lines.extend(["", "## Complementary program", "",
                      f"Program {route.partner_id} has complementary validation residuals.{blend_note}"])
        if ablation.enable_feedback and partner_slice_gaps:
            lines.append(
                "High-volume slices where the partner outperforms your parent (ranked by sample-weighted impact; "
                "prioritize closing these gaps without hurting other major slices): "
                + json.dumps(partner_slice_gaps, ensure_ascii=False)
            )
        lines.extend(["```python", partner_source.rstrip(), "```"])
    return "\n".join(lines) + "\n"


def choose_route(store: Store, job_id: int, search: SearchConfig, ablation: AblationConfig,
                 task: Task, data: object, *, has_check_script: bool = False) -> tuple[Route, str, str]:
    rng = np.random.default_rng(job_id)
    direction = task.direction
    with store.connection(write=True) as conn:
        job_row = conn.execute("SELECT island FROM jobs WHERE id=?", (job_id,)).fetchone()
        island_id = (
            int(job_row["island"])
            if job_row is not None and job_row["island"] is not None
            else (job_id - 1) % search.islands
        )
        islands = conn.execute("SELECT * FROM islands ORDER BY id").fetchall()
        island = islands[island_id]
        programs = population(conn, island, direction)
        non_baseline = [program for program in programs if program["job_id"] is not None]
        eligible = non_baseline if non_baseline else programs
        stagnation_due = (
            island["last_status"] not in {None, "reset"}
            and _stagnation_due(island["stagnation"], search)
        )
        parent, clean_ancestor = _select_parent(store, eligible, stagnation_due=stagnation_due, rng=rng)

        partner = None
        partner_blend = None
        if (ablation.enable_planning and search.islands > 1
                and island["last_status"] not in {None, "reset"}
                and not stagnation_due
                and parent["id"] == eligible[0]["id"]):
            cooldown = search.crossover_cooldown
            recent_reasons = (
                [
                    row["reason"]
                    for row in conn.execute(
                        "SELECT reason FROM jobs WHERE island=? AND id < ? AND reason IS NOT NULL ORDER BY id DESC LIMIT ?",
                        (island_id, job_id, cooldown),
                    )
                ]
                if cooldown > 0
                else []
            )
            if "crossover" not in recent_reasons:
                tried_partners = {
                    row["partner_id"]
                    for row in conn.execute(
                        "SELECT partner_id FROM jobs WHERE parent_id=? AND partner_id IS NOT NULL",
                        (parent["id"],),
                    )
                }
                other = {}
                for candidate in islands:
                    if candidate["id"] == island_id:
                        continue
                    cand_non_base = [p for p in population(conn, candidate, direction) if p["job_id"] is not None]
                    for program in cand_non_base[:1]:
                        if program["id"] not in tried_partners:
                            other[program["id"]] = program
                match = store.complementary(
                    parent, list(other.values()), partial(task.compute_residuals, data), direction,
                    min_gain=search.complementarity_gain,
                )
                if match is not None:
                    partner = match.program
                    partner_blend = (match.weight, match.gain)

        partner_id = partner["id"] if partner is not None else None
        tier, reason = model_route(island, partner_id, search)
        route = Route(island_id, island["generation"], parent["id"], partner_id, tier, reason)
        conn.execute(
            """UPDATE jobs SET island=?, generation=?, parent_id=?, partner_id=?, tier=?, reason=?
               WHERE id=? AND state='preparing'""",
            (route.island, route.generation, route.parent_id, route.partner_id, route.tier, route.reason, job_id),
        )
        advisor_plan = None
        if ablation.enable_planning:
            plan_row = conn.execute("SELECT * FROM plans WHERE status='ok' ORDER BY id DESC LIMIT 1").fetchone()
            advisor_plan = island_plan_for(plan_row, island_id)

        island_archive = []
        for program in eligible[:search.island_top_k]:
            entry: dict[str, object] = {
                "program_id": program["id"],
                "is_parent": program["id"] == parent["id"],
            }
            if ablation.enable_feedback:
                entry["primary_metric"] = round(float(program["primary_metric"]), 6)
                entry["fold_std"] = round(float(program["fold_std"]), 6) if program["fold_std"] is not None else None
            if ablation.enable_memory:
                if program["job_id"] is not None:
                    belief = conn.execute(
                        "SELECT axis, hypothesis FROM beliefs WHERE job_id=?", (program["job_id"],)
                    ).fetchone()
                    if belief is not None:
                        entry["axis"] = belief["axis"]
                        entry["hypothesis"] = _summarize_text(belief["hypothesis"], 180)
                else:
                    entry["axis"] = "baseline"
            island_archive.append(entry)

        memory: dict[str, list[dict]] = {}
        if ablation.enable_memory:
            island_recent = []
            for row in conn.execute(
                """SELECT generation, axis, hypothesis, rationale, status, accepted, delta FROM beliefs
                   WHERE island=? ORDER BY job_id DESC LIMIT 6""",
                (island_id,),
            ):
                item: dict[str, object] = {
                    "generation": row["generation"],
                    "axis": row["axis"],
                    "hypothesis": _summarize_text(row["hypothesis"], 220),
                    "status": row["status"],
                    "accepted": row["accepted"],
                    "delta": round(float(row["delta"]), 6) if row["delta"] is not None else None,
                }
                if row["rationale"]:
                    item["rationale"] = _summarize_text(row["rationale"], 160)
                island_recent.append(item)
            order = direction.sql_order
            global_confirmed = [
                {
                    "island": row["island"],
                    "axis": row["axis"],
                    "hypothesis": _summarize_text(row["hypothesis"], 220),
                    "primary_metric": round(float(row["primary_metric"]), 6),
                    "delta": round(float(row["delta"]), 6) if row["delta"] is not None else None,
                }
                for row in conn.execute(
                    f"""SELECT b.island, b.axis, b.hypothesis, p.primary_metric, b.delta
                        FROM beliefs b JOIN programs p ON p.job_id = b.job_id
                        WHERE b.accepted=1 AND p.primary_metric IS NOT NULL
                        ORDER BY p.objective {order}, b.job_id DESC LIMIT 5"""
                )
            ]
            memory = {"island_recent": island_recent, "global_confirmed": global_confirmed}

        other_islands: list[dict] = []
        if search.islands > 1 and ablation.enable_memory:
            for sib in islands:
                if sib["id"] == island_id:
                    continue
                sib_non_base = [p for p in population(conn, sib, direction) if p["job_id"] is not None]
                if sib_non_base:
                    top = sib_non_base[0]
                    belief = conn.execute(
                        "SELECT axis, hypothesis FROM beliefs WHERE job_id=?", (top["job_id"],)
                    ).fetchone()
                    if belief is not None:
                        item: dict[str, object] = {
                            "island": sib["id"],
                            "axis": belief["axis"],
                            "hypothesis": _summarize_text(belief["hypothesis"], 220),
                        }
                        if ablation.enable_feedback:
                            item["primary_metric"] = round(float(top["primary_metric"]), 6)
                        other_islands.append(item)
                        continue
                inflight_job = conn.execute(
                    """SELECT hypothesis FROM jobs
                       WHERE island=? AND hypothesis IS NOT NULL
                       ORDER BY id DESC LIMIT 1""",
                    (sib["id"],),
                ).fetchone()
                if inflight_job is not None:
                    try:
                        hyp = json.loads(inflight_job["hypothesis"])
                    except json.JSONDecodeError:
                        hyp = {}
                    if isinstance(hyp, dict) and hyp.get("hypothesis"):
                        other_islands.append({
                            "island": sib["id"],
                            "status": "in_flight",
                            "axis": hyp.get("axis", ""),
                            "hypothesis": _summarize_text(hyp.get("hypothesis"), 220),
                        })

    diagnostics = None
    if ablation.enable_feedback and parent["diagnostics_path"]:
        diagnostics = json.loads((store.root / parent["diagnostics_path"]).read_text())
    partner_diagnostics = None
    if ablation.enable_feedback and partner is not None and partner["diagnostics_path"]:
        partner_diag_path = store.root / partner["diagnostics_path"]
        if partner_diag_path.is_file():
            partner_diagnostics = json.loads(partner_diag_path.read_text())
    partner_slice_gaps = _partner_slice_gaps(diagnostics, partner_diagnostics, task.metric_name, direction)
    partner_source = (store.root / partner["solution_path"]).read_text() if partner is not None else None
    brief = render_brief(
        route, parent, metric_name=task.metric_name, memory=memory, diagnostics=diagnostics,
        partner_source=partner_source, ablation=ablation,
        island_archive=island_archive, partner_blend=partner_blend,
        partner_slice_gaps=partner_slice_gaps,
        has_check_script=has_check_script,
        other_islands=other_islands, advisor_plan=advisor_plan,
        clean_ancestor=clean_ancestor if ablation.enable_feedback else None,
    )
    return route, parent["solution_path"], brief
