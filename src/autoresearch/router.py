from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial

import numpy as np

from autoresearch.config import AblationConfig, SearchConfig
from autoresearch.db import Store, population
from autoresearch.metrics import Direction
from autoresearch.task import Task


@dataclass(frozen=True)
class Route:
    island: int
    generation: int
    parent_id: int
    partner_id: int | None
    tier: str
    reason: str


def effective_routing_mode(search: SearchConfig, ablation: AblationConfig) -> str:
    if not ablation.pro_model_escalation:
        return "flash_only"
    return search.routing_mode


def uses_pro_model(search: SearchConfig, ablation: AblationConfig) -> bool:
    return effective_routing_mode(search, ablation) != "flash_only"


def _stagnation_due(stagnation: int, search: SearchConfig) -> bool:
    if stagnation < search.stagnation_threshold:
        return False
    return (stagnation - search.stagnation_threshold) % (search.pro_cooldown + 1) == 0


def model_route(island, partner_id: int | None, search: SearchConfig, ablation: AblationConfig) -> tuple[str, str]:
    mode = effective_routing_mode(search, ablation)
    if mode == "standard":
        if island["last_status"] is None:
            return "pro", "cold_start"
        if island["last_status"] == "reset":
            return "pro", "reset"
        if island["last_status"] in {"stage1_pruned", "prune"}:
            return "pro", "prune"
        if island["stagnation"] >= search.stagnation_threshold:
            return "pro", "stagnation"
        if partner_id is not None:
            return "pro", "crossover"
        return "flash", "routine"

    escalate_tier = "pro" if mode == "flash_first" else "flash"
    if island["last_status"] is None:
        return escalate_tier, "cold_start"
    if island["last_status"] == "reset":
        return escalate_tier, "reset"
    if _stagnation_due(island["stagnation"], search):
        return escalate_tier, "stagnation"
    if partner_id is not None:
        return "flash", "crossover"
    return "flash", "routine"


def objective(scores, search: SearchConfig, direction: Direction | str) -> float:
    return scores["mean_metric"] + Direction(direction).sign * search.acceptance_alpha * scores["fold_std"]


def accepts(scores, parent, search: SearchConfig, direction: Direction | str) -> bool:
    direction = Direction(direction)
    adjusted = objective(scores, search, direction) + direction.sign * search.acceptance_epsilon
    return direction.sign * adjusted < direction.sign * parent["objective"]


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


def render_brief(route: Route, parent, *, metric_name: str, memory: dict | list[dict],
                 diagnostics: dict | None, partner_source: str | None, ablation: AblationConfig,
                 charter: str | None = None, island_archive: list[dict] | None = None,
                 partner_blend: tuple[float, float] | None = None,
                 has_check_script: bool = False,
                 other_islands: list[dict] | None = None) -> str:
    lines = ["# Round brief", "", f"Island {route.island}, generation {route.generation}.",
             f"Parent program {route.parent_id}.", "Test one coherent hypothesis in workspace/solution.py."]
    visible_other_islands = _sanitize_other_islands(other_islands, ablation)
    if charter:
        lines.extend(["", "## Island direction", "", charter,
                      "Stay faithful to this island's research direction so the population maintains genuinely "
                      "distinct solution families across islands. Final cross-family ensembling is handled "
                      "separately by the engine across islands, so prioritize deepening this island's own "
                      "paradigm (higher data coverage, stronger features/priors, better target or regularization) "
                      "instead of bolting many unrelated sub-models onto one script."])
        if route.reason == "reset":
            lines.append(
                "This island was just reset to restart cleanly under its own direction above. "
                "Use Experiment memory as benchmark context, and build a fresh, strong implementation "
                "for this island's paradigm rather than cloning another island's stack."
            )
    elif visible_other_islands:
        lines.extend(["", "## Other islands' active approaches", "",
                      json.dumps(visible_other_islands, ensure_ascii=False)])
        if route.reason in {"cold_start", "reset"}:
            lines.append(
                "The sibling islands above are already pursuing these directions. Autonomously design a "
                "structurally distinct modeling paradigm, representation, or target formulation for this "
                "island rather than duplicating an existing island. Final cross-island ensembling is handled "
                "separately by the engine, so build a focused, deep implementation for your chosen paradigm."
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
                      "separately by the engine across islands."])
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
    lines.extend(["", "## Submission contract", "",
                  "Modify only workspace/solution.py and workspace/hypothesis.json.",
                  "You may replace the entire solution with a structurally different approach. "
                  "If the evidence points to a different method, route reconstruction, target, or model family, "
                  "propose that instead of a small feature patch; the diff may be large.",
                  "workspace/hypothesis.json must be a JSON object with exactly these four non-empty string fields:",
                  "hypothesis, last_round_diagnosis, axis, expected_slice_impact.",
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
        lines.extend(["", "## Planning", "",
                      "Choose one modeling change, feature improvement, or structurally different approach; "
                      "name its expected slice impact and verify the contract before submission."])
    if ablation.enable_planning and ablation.enable_complementarity and partner_source is not None:
        blend_note = ""
        if partner_blend is not None:
            weight, gain = partner_blend
            blend_note = (f" An optimal convex residual blend ({weight:.0%} parent + {1.0 - weight:.0%} partner) "
                          f"reduces OOF residual error by {gain:.5f}. Borrow the partner's strongest feature, "
                          f"target, or data-representation ideas into this island's own family rather than "
                          f"blindly stacking many full model families inside one script.")
        lines.extend(["", "## Complementary program", "",
                      f"Program {route.partner_id} has complementary validation residuals.{blend_note}",
                      "```python", partner_source.rstrip(), "```"])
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
        losses = direction.sign * np.array([program["objective"] for program in eligible], dtype=np.float64)
        weights = np.exp(-(losses - losses.min()) / search.sampling_temperature)
        parent = eligible[rng.choice(len(eligible), p=weights / weights.sum())]

        partner = None
        partner_blend = None
        top_ids = {program["id"] for program in eligible[:2]}
        if (ablation.enable_planning and ablation.enable_complementarity and search.islands > 1
                and island["last_status"] is not None and parent["id"] in top_ids):
            prev_job = conn.execute(
                "SELECT reason FROM jobs WHERE island=? AND id < ? AND reason IS NOT NULL ORDER BY id DESC LIMIT 1",
                (island_id, job_id),
            ).fetchone()
            if prev_job is None or prev_job["reason"] != "crossover":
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
                    for program in cand_non_base[:2]:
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
        tier, reason = model_route(island, partner_id, search, ablation)
        route = Route(island_id, island["generation"], parent["id"], partner_id, tier, reason)
        conn.execute(
            """UPDATE jobs SET island=?, generation=?, parent_id=?, partner_id=?, tier=?, reason=?
               WHERE id=? AND state='preparing'""",
            (route.island, route.generation, route.parent_id, route.partner_id, route.tier, route.reason, job_id),
        )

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
            island_recent = [
                {
                    "generation": row["generation"],
                    "axis": row["axis"],
                    "hypothesis": _summarize_text(row["hypothesis"], 220),
                    "status": row["status"],
                    "accepted": row["accepted"],
                    "delta": round(float(row["delta"]), 6) if row["delta"] is not None else None,
                }
                for row in conn.execute(
                    """SELECT generation, axis, hypothesis, status, accepted, delta FROM beliefs
                       WHERE island=? ORDER BY job_id DESC LIMIT 6""",
                    (island_id,),
                )
            ]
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
    partner_source = (store.root / partner["solution_path"]).read_text() if partner is not None else None
    charter = search.island_charters[island_id] if search.island_charters else None
    brief = render_brief(
        route, parent, metric_name=task.metric_name, memory=memory, diagnostics=diagnostics,
        partner_source=partner_source, ablation=ablation, charter=charter,
        island_archive=island_archive, partner_blend=partner_blend, has_check_script=has_check_script,
        other_islands=other_islands,
    )
    return route, parent["solution_path"], brief
