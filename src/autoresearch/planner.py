from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from threading import Lock

import numpy as np

from autoresearch.agent_adapter import AgentAdapter
from autoresearch.config import Config
from autoresearch.db import Store, population
from autoresearch.log import emit
from autoresearch.metrics import Direction
from autoresearch.task import Task


PLANNER_SYSTEM_PROMPT = """You are the Principal Investigator / Research Advisor for an automated ML research loop.
You do NOT edit files or write complete scripts. Your job is to analyze the task specification,
current island results, slice diagnostics, overfitting gaps, and experiment history, then return ONE
strict JSON object guiding the coding agents on each island.

Return ONLY valid JSON with this exact schema:
{
  "global_lessons": [
    "Short verified takeaway or dead-end to avoid (1-6 items)"
  ],
  "island_plans": [
    {
      "island": 0,
      "paradigm": "Distinct modeling paradigm, target formulation, or representation owned by this island",
      "diagnosis": "Concise diagnosis of current bottlenecks, overfit_gap, fold_std, or code bloat",
      "next_hypotheses": [
        "Concrete, verifiable hypothesis naming specific features, target/loss, model changes, or pruning",
        "Second concrete hypothesis"
      ]
    }
  ]
}

Rules:
- Assign distinct, competitive modeling paradigms across islands so final cross-island ensembling gains genuine diversity; do NOT allocate an entire island to a weak toy family (e.g., plain linear Ridge when tree, neural, or retrieval models dominate) solely for nominal diversity.
- On initial planning, require every island to launch a full-strength, properly regularized baseline using the single-core fold budget effectively (e.g., early stopping or adequate capacity), not a tiny underfitted prototype.
- Ground every hypothesis in concrete columns, slices, losses, or regularization strategies from the task description and champion code.
- Never prescribe vague advice like 'tune hyperparameters' or 'do feature engineering'.
- On replanning, inspect champion code excerpts, pairwise OOF correlations, duration_s, overfit_gap, and fold_std: flag redundant islands (e.g., OOF correlation > 0.98), missing high-leverage features already proven on another island, or bloated/overfitting code, and prescribe concrete transfers, simplifications, or structural pivots.
- Cover every island ID from 0 to islands - 1.
"""


def _clip_text(text: object, limit: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def parse_plan_json(raw_text: str, islands: int) -> dict:
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("Planner returned empty text")
    decoder = json.JSONDecoder()
    parsed = None
    start = cleaned.find("{")
    while start != -1:
        try:
            candidate, _ = decoder.raw_decode(cleaned, start)
            if isinstance(candidate, dict):
                parsed = candidate
                break
        except json.JSONDecodeError:
            pass
        start = cleaned.find("{", start + 1)
    if not isinstance(parsed, dict):
        raise ValueError("Planner output did not contain a valid JSON object")

    raw_lessons = parsed.get("global_lessons", [])
    if not isinstance(raw_lessons, list):
        raise ValueError("Planner global_lessons must be a list")
    lessons = [_clip_text(item, 240) for item in raw_lessons if str(item or "").strip()][:6]

    raw_plans = parsed.get("island_plans")
    if not isinstance(raw_plans, list) or not raw_plans:
        raise ValueError("Planner island_plans must be a non-empty list")

    by_island: dict[int, dict] = {}
    for item in raw_plans:
        if not isinstance(item, dict):
            continue
        try:
            island_id = int(item["island"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= island_id < islands):
            continue
        paradigm = _clip_text(item.get("paradigm"), 220)
        diagnosis = _clip_text(item.get("diagnosis"), 260)
        raw_hyps = item.get("next_hypotheses", [])
        if isinstance(raw_hyps, str):
            raw_hyps = [raw_hyps]
        hyps = [_clip_text(h, 240) for h in raw_hyps if str(h or "").strip()][:3] if isinstance(raw_hyps, list) else []
        if not paradigm or not hyps:
            continue
        by_island[island_id] = {
            "island": island_id,
            "paradigm": paradigm,
            "diagnosis": diagnosis or "No specific bottleneck flagged yet.",
            "next_hypotheses": hyps,
        }
    if not by_island:
        raise ValueError("Planner output contained no valid island_plans entries")
    ordered = [by_island[idx] for idx in sorted(by_island)]
    return {"global_lessons": lessons, "island_plans": ordered}


def _load_json_if_exists(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _count_lines(path: Path | None) -> int | None:
    if path is None or not path.is_file():
        return None
    try:
        return len(path.read_text(encoding="utf-8").splitlines())
    except OSError:
        return None


def _code_excerpt(path: Path | None, *, head: int = 1500, tail: int = 800) -> str | None:
    if path is None or not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    if len(text) <= head + tail + 80:
        return text
    return text[:head].rstrip() + "\n# ... [middle omitted] ...\n" + text[-tail:].lstrip()


def _pairwise_oof_correlations(store: Store, champions: list[tuple[int, sqlite3.Row]]) -> list[dict]:
    vectors: list[tuple[int, np.ndarray]] = []
    for island_id, champ in champions:
        if champ["job_id"] is None or not champ["oof_path"]:
            continue
        oof_file = store.root / champ["oof_path"]
        if not oof_file.is_file():
            continue
        try:
            arr = np.load(oof_file, allow_pickle=False).astype(np.float64, copy=False)
        except (OSError, ValueError):
            continue
        if arr.ndim == 1 and arr.size > 1 and np.isfinite(arr).all() and float(np.std(arr)) > 1e-12:
            vectors.append((island_id, arr))
    pairs: list[dict] = []
    for i in range(len(vectors)):
        isl_a, vec_a = vectors[i]
        for j in range(i + 1, len(vectors)):
            isl_b, vec_b = vectors[j]
            if vec_a.shape != vec_b.shape:
                continue
            corr = float(np.corrcoef(vec_a, vec_b)[0, 1])
            if np.isfinite(corr):
                pairs.append({"islands": [isl_a, isl_b], "corr": round(corr, 4)})
    return pairs


def build_plan_prompt(store: Store, config: Config, task: Task, *, trigger: str) -> str:
    direction = task.direction
    program_md = task.program_md_path.read_text(encoding="utf-8")
    if len(program_md) > 7000:
        program_md = program_md[:7000] + "\n... [truncated]"

    completed = store.completed()
    lines = [
        "# Research planning context",
        "",
        f"task: {task.name}",
        f"metric_name: {task.metric_name} ({direction.value})",
        f"islands: {config.search.islands}",
        f"completed: {completed} / {config.search.max_evaluations}",
        f"trigger: {trigger}",
        "",
        "## Task charter (program.md)",
        program_md.strip(),
    ]

    with store.connection() as conn:
        baseline = conn.execute("SELECT * FROM programs WHERE job_id IS NULL").fetchone()
        islands = conn.execute("SELECT * FROM islands ORDER BY id").fetchall()
        prev_plan = conn.execute("SELECT plan_json FROM plans WHERE status='ok' ORDER BY id DESC LIMIT 1").fetchone()

        if trigger == "initial":
            if baseline is not None:
                base_sol = (store.root / baseline["solution_path"]).read_text(encoding="utf-8")
                if len(base_sol) > 5000:
                    base_sol = base_sol[:5000] + "\n# ... [truncated]"
                base_diag = _load_json_if_exists(
                    store.root / baseline["diagnostics_path"] if baseline["diagnostics_path"] else None
                )
                lines.extend([
                    "",
                    "## Baseline summary",
                    f"baseline {task.metric_name}: {baseline['primary_metric']:.6f} "
                    f"(fold_std={baseline['fold_std']:.5f})",
                    json.dumps(base_diag, ensure_ascii=False) if base_diag else "No baseline diagnostics.",
                    "",
                    "## Baseline solution.py",
                    "```python",
                    base_sol.strip(),
                    "```",
                ])
        else:
            if prev_plan is not None and prev_plan["plan_json"]:
                try:
                    prev_obj = json.loads(prev_plan["plan_json"])
                    if prev_obj.get("global_lessons"):
                        lines.extend([
                            "",
                            "## Previous global lessons",
                            json.dumps(prev_obj["global_lessons"], ensure_ascii=False),
                        ])
                except json.JSONDecodeError:
                    pass

            island_summaries = []
            champions: list[tuple[int, sqlite3.Row]] = []
            code_sections: list[str] = []
            eval_counts = {
                row["island"]: row["c"]
                for row in conn.execute(
                    "SELECT island, COUNT(*) AS c FROM jobs WHERE state='done' AND island IS NOT NULL GROUP BY island"
                )
            }
            for island in islands:
                pop = population(conn, island, direction)
                champ = pop[0]
                champions.append((int(island["id"]), champ))
                diag = _load_json_if_exists(
                    store.root / champ["diagnostics_path"] if champ["diagnostics_path"] else None
                )
                sol_path = store.root / champ["solution_path"]
                sol_lines = _count_lines(sol_path)
                belief = (
                    conn.execute(
                        "SELECT axis, hypothesis, rationale FROM beliefs WHERE job_id=?",
                        (champ["job_id"],),
                    ).fetchone()
                    if champ["job_id"] is not None
                    else None
                )
                duration_s = None
                if champ["job_id"] is not None:
                    job_row = conn.execute("SELECT result FROM jobs WHERE id=?", (champ["job_id"],)).fetchone()
                    if job_row is not None and job_row["result"]:
                        try:
                            res_obj = json.loads(job_row["result"])
                            if isinstance(res_obj, dict) and res_obj.get("duration_s") is not None:
                                duration_s = round(float(res_obj["duration_s"]), 1)
                        except (json.JSONDecodeError, TypeError, ValueError):
                            pass
                entry: dict[str, object] = {
                    "island": island["id"],
                    "generation": island["generation"],
                    "n_evals": int(eval_counts.get(island["id"], 0)),
                    "stagnation": island["stagnation"],
                    "last_status": island["last_status"],
                    "champion_id": champ["id"],
                    "primary_metric": round(float(champ["primary_metric"]), 6),
                    "fold_std": round(float(champ["fold_std"]), 6) if champ["fold_std"] is not None else None,
                    "solution_lines": sol_lines,
                    "duration_s": duration_s,
                    "axis": belief["axis"] if belief is not None else "baseline",
                    "hypothesis": _clip_text(belief["hypothesis"], 180) if belief is not None else "baseline",
                }
                if diag is not None:
                    if "overfit_gap" in diag:
                        entry["overfit_gap"] = diag["overfit_gap"]
                    if "unique_pred_count" in diag:
                        entry["unique_pred_count"] = diag["unique_pred_count"]
                    if "slices" in diag:
                        entry["slices"] = diag["slices"]
                island_summaries.append(entry)
                if champ["job_id"] is not None:
                    excerpt = _code_excerpt(sol_path)
                    if excerpt:
                        code_sections.extend([
                            f"### Island {island['id']} champion P{champ['id']} ({sol_lines} lines)",
                            "```python",
                            excerpt,
                            "```",
                        ])

            oof_correlations = _pairwise_oof_correlations(store, champions)
            recent_beliefs = [
                {
                    "job_id": row["job_id"],
                    "island": row["island"],
                    "axis": row["axis"],
                    "hypothesis": _clip_text(row["hypothesis"], 180),
                    "rationale": _clip_text(row["rationale"], 140),
                    "status": row["status"],
                    "accepted": row["accepted"],
                    "delta": round(float(row["delta"]), 6) if row["delta"] is not None else None,
                }
                for row in conn.execute(
                    """SELECT job_id, island, axis, hypothesis, rationale, status, accepted, delta
                       FROM beliefs ORDER BY job_id DESC LIMIT 12"""
                )
            ]
            lines.extend([
                "",
                "## Current island states",
                json.dumps(island_summaries, ensure_ascii=False),
            ])
            if oof_correlations:
                lines.extend([
                    "",
                    "## Pairwise champion OOF correlations",
                    json.dumps(oof_correlations, ensure_ascii=False),
                ])
            if code_sections:
                lines.extend(["", "## Champion code excerpts", *code_sections])
            lines.extend([
                "",
                "## Recent experiment outcomes (newest first)",
                json.dumps(recent_beliefs, ensure_ascii=False) if recent_beliefs else "None yet.",
            ])

    return "\n".join(lines) + "\n"


def replan_trigger(store: Store, config: Config, direction: Direction) -> str | None:
    if not config.ablation.enable_planning:
        return None
    completed = store.completed()
    search = config.search
    if search.max_evaluations - completed < search.replan_tail_guard:
        return None
    latest = store.latest_plan(ok_only=False)
    last_completed = int(latest["at_completed"]) if latest is not None else 0
    if completed - last_completed < search.replan_cooldown:
        return None
    if store.has_reset_since(last_completed):
        return "reset"
    with store.connection() as conn:
        max_stag = conn.execute("SELECT COALESCE(MAX(stagnation), 0) FROM islands").fetchone()[0]
    if int(max_stag) >= search.stagnation_threshold:
        return "stagnation"
    if store.global_stagnation(direction) >= 2 * search.islands:
        return "global_stagnation"
    return None


def run_planning(store: Store, config: Config, adapter: AgentAdapter, task: Task, *,
                 trigger: str) -> dict | None:
    model = config.planner_model
    tier = config.planner_tier
    completed = store.completed()
    prompt = build_plan_prompt(store, config, task, trigger=trigger)
    plan_seq = len(store.plans()) + 1
    trace_dir = store.root / "plans" / f"{plan_seq}_{trigger}"
    emit(store.root, f"PLAN #{plan_seq} {trigger} ({tier}/{model.model_id}) planning...")
    started = time.monotonic()
    input_tokens = output_tokens = 0
    cost_usd = 0.0
    simulated = False
    try:
        call = adapter.plan(prompt, model, system_prompt=PLANNER_SYSTEM_PROMPT, trace_dir=trace_dir)
        input_tokens, output_tokens, cost_usd, simulated = (
            call.input_tokens, call.output_tokens, call.cost_usd, call.simulated
        )
        parsed = parse_plan_json(call.text, config.search.islands)
    except (RuntimeError, OSError, ValueError) as exc:
        elapsed_s = time.monotonic() - started
        plan_id = store.record_plan(
            trigger=trigger, at_completed=completed, tier=tier, model_id=model.model_id,
            status="failed", plan=None, error=str(exc),
            input_tokens=input_tokens, output_tokens=output_tokens,
            cost_usd=cost_usd, simulated=simulated,
        )
        emit(store.root, f"PLAN #{plan_id} {trigger} failed in {elapsed_s:.1f}s: {exc}")
        return None
    elapsed_s = time.monotonic() - started
    plan_id = store.record_plan(
        trigger=trigger, at_completed=completed, tier=tier, model_id=model.model_id,
        status="ok", plan=parsed, error=None,
        input_tokens=input_tokens, output_tokens=output_tokens,
        cost_usd=cost_usd, simulated=simulated,
    )
    emit(
        store.root,
        f"PLAN #{plan_id} {trigger} ({tier}/{model.model_id}) ok in {elapsed_s:.1f}s "
        f"(tok={input_tokens}/{output_tokens})",
    )
    return parsed


def maybe_replan(store: Store, config: Config, adapter: AgentAdapter, task: Task,
                 plan_lock: Lock) -> dict | None:
    if not config.ablation.enable_planning:
        return None
    with plan_lock:
        trigger = replan_trigger(store, config, task.direction)
        if trigger is None:
            return None
        return run_planning(store, config, adapter, task, trigger=trigger)


def island_plan_for(plan_row: sqlite3.Row | None, island_id: int) -> dict | None:
    if plan_row is None or not plan_row["plan_json"]:
        return None
    try:
        parsed = json.loads(plan_row["plan_json"])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    island_entry = None
    for item in parsed.get("island_plans", []):
        if isinstance(item, dict) and item.get("island") == island_id:
            island_entry = item
            break
    if island_entry is None and not parsed.get("global_lessons"):
        return None
    return {
        "plan_id": int(plan_row["id"]),
        "trigger": plan_row["trigger"],
        "global_lessons": parsed.get("global_lessons", []),
        "island_plan": island_entry,
    }
