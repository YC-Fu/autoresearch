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


def model_route(island, partner_id: int | None, search: SearchConfig, ablation: AblationConfig) -> tuple[str, str]:
    if not ablation.strong_model_escalation:
        return "fast", "fast_only"
    if island["last_status"] is None:
        return "strong", "cold_start"
    if island["last_status"] == "reset":
        return "strong", "reset"
    if island["last_status"] in {"stage1_pruned", "prune"}:
        return "strong", "prune"
    if island["stagnation"] >= search.stagnation_threshold:
        return "strong", "stagnation"
    if partner_id is not None:
        return "strong", "crossover"
    return "fast", "routine"


def objective(scores, search: SearchConfig, direction: Direction | str) -> float:
    return scores["mean_metric"] + Direction(direction).sign * search.acceptance_alpha * scores["fold_std"]


def accepts(scores, parent, search: SearchConfig, direction: Direction | str) -> bool:
    direction = Direction(direction)
    adjusted = objective(scores, search, direction) + direction.sign * search.acceptance_epsilon
    return direction.sign * adjusted < direction.sign * parent["objective"]


def render_brief(route: Route, parent, *, metric_name: str, memory: list[dict], diagnostics: dict | None,
                 partner_source: str | None, ablation: AblationConfig) -> str:
    lines = ["# Round brief", "", f"Island {route.island}, generation {route.generation}.",
             f"Parent program {route.parent_id}.", "Test one hypothesis in workspace/solution.py."]
    if ablation.enable_memory:
        lines.extend(["", "## Experiment memory", "",
                      json.dumps(memory, ensure_ascii=False) if memory else "No completed proposals in this generation."])
    if ablation.enable_feedback:
        lines.extend(["", "## Evaluation feedback", "", f"Parent validation {metric_name}: {parent['primary_metric']:.6f}.",
                      json.dumps(diagnostics, ensure_ascii=False) if diagnostics else "No slice diagnostics available."])
    if ablation.enable_planning:
        lines.extend(["", "## Planning", "", "Choose one feature or modeling change, name its expected slice impact, "
                      "and use the sample inputs to check the solution contract before submission."])
    if ablation.enable_complementarity and partner_source is not None:
        lines.extend(["", "## Complementary program", "", f"Program {route.partner_id} has complementary validation residuals.",
                      "```python", partner_source.rstrip(), "```"])
    return "\n".join(lines) + "\n"


def choose_route(store: Store, job_id: int, search: SearchConfig, ablation: AblationConfig,
                 task: Task, data: object) -> tuple[Route, str, str]:
    rng = np.random.default_rng(job_id)
    direction = task.direction
    island_id = (job_id - 1) % search.islands
    with store.connection() as conn:
        islands = conn.execute("SELECT * FROM islands ORDER BY id").fetchall()
        island = islands[island_id]
        programs = population(conn, island, direction)
        losses = direction.sign * np.array([program["objective"] for program in programs])
        weights = np.exp(-(losses - losses.min()) / 0.035)
        parent = programs[rng.choice(len(programs), p=weights / weights.sum())]
        partner = None
        if ablation.enable_complementarity and search.islands > 1:
            other = {program["id"]: program for candidate in islands if candidate["id"] != island_id
                     for program in population(conn, candidate, direction)[:3]}
            partner = store.complementary(parent, list(other.values()), partial(task.compute_residuals, data), direction)
        partner_id = partner["id"] if partner is not None else None
        tier, reason = model_route(island, partner_id, search, ablation)
        route = Route(island_id, island["generation"], parent["id"], partner_id, tier, reason)
        memory = []
        if ablation.enable_memory:
            memory = [dict(row) for row in conn.execute(
                """SELECT axis, hypothesis, status, accepted, delta FROM beliefs
                   WHERE island=? AND generation=? ORDER BY job_id DESC LIMIT 5""",
                (island_id, island["generation"]),
            )]
    diagnostics = None
    if ablation.enable_feedback:
        diagnostics = json.loads((store.root / parent["diagnostics_path"]).read_text())
    partner_source = (store.root / partner["solution_path"]).read_text() if partner is not None else None
    brief = render_brief(route, parent, metric_name=task.metric_name, memory=memory, diagnostics=diagnostics,
                         partner_source=partner_source, ablation=ablation)
    return route, parent["solution_path"], brief
