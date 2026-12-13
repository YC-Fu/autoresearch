from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from threading import Condition, Event

import numpy as np

from autoresearch.config import Config, SearchConfig
from autoresearch.db import Store, event, population, trim_island_top_k
from autoresearch.log import emit
from autoresearch.metrics import Direction, is_better, objective, signed_improvement
from autoresearch.task import CandidateError, Task, evaluate_task_ensemble


def accepts(candidate: dict, parent: dict, search: SearchConfig, direction: Direction | str) -> bool:
    return is_better(objective(candidate, search, direction), float(parent["objective"]), direction)


def evaluate_ensemble_admission(
    store: Store,
    job,
    result: dict,
    search: SearchConfig,
    task: Task,
    data: object | None,
) -> float | None:
    """Path-3 check: admit an orthogonal candidate that materially boosts task-native OOF ensemble."""
    if data is None or result.get("status") != "evaluated":
        return None
    direction = task.direction
    with store.connection() as conn:
        island = conn.execute("SELECT * FROM islands WHERE id=?", (job["island"],)).fetchone()
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (job["parent_id"],)).fetchone()
        baseline = conn.execute("SELECT * FROM programs WHERE job_id IS NULL").fetchone()
        if island is None or parent is None or baseline is None:
            return None
        if island["generation"] != job["generation"]:
            return None
        pop = population(conn, island, direction)
        active_non_seed = [p for p in pop if p["id"] != island["seed_id"]]
        track_best = active_non_seed[0] if active_non_seed else pop[0]
        winner_row = conn.execute(
            f"SELECT primary_metric FROM programs WHERE accepted=1 ORDER BY primary_metric {direction.sql_order}, id LIMIT 1"
        ).fetchone()
    if winner_row is None:
        return None

    cand_obj = objective(result, search, direction)
    grace = int(island["grace_remaining"] or 0)
    cand_metric = float(result["primary_metric"])
    base_metric = float(baseline["primary_metric"])
    best_metric = float(winner_row["primary_metric"])
    beats_baseline_obj = is_better(cand_obj, float(baseline["objective"]), direction)
    beats_parent = is_better(cand_obj, float(parent["objective"]), direction)
    improves_best = is_better(cand_obj, float(track_best["objective"]), direction)
    within_grace_floor = signed_improvement(cand_metric, base_metric, direction) >= -search.stage1_margin
    enters_top_k = beats_parent and (
        len(active_non_seed) < search.island_top_k
        or is_better(cand_obj, float(active_non_seed[search.island_top_k - 1]["objective"]), direction)
    )
    # Skip expensive OOF ensemble scoring when Path 1 or Path 2 will already accept.
    if grace > 0 and (not active_non_seed or beats_parent) and within_grace_floor:
        return None
    if not active_non_seed and (beats_parent or beats_baseline_obj):
        return None
    if active_non_seed and (improves_best or enters_top_k):
        return None

    # Loose sanity floor: skip only catastrophically weak candidates before running true task-native OOF ensemble check.
    if signed_improvement(cand_metric, best_metric, direction) < -search.stage1_margin:
        return None

    oof_path = store.root / "evaluations" / str(job["id"]) / "oof_preds.npy"
    if not oof_path.is_file():
        return None
    cand_oof = np.load(oof_path, allow_pickle=False).astype(np.float64, copy=False)

    champions = list(store.current_track_champions(active_only=True))
    winner_prog = store.winner()
    if all(int(row["id"]) != int(winner_prog["id"]) for row in champions):
        champions.insert(0, winner_prog)
    before_cands = []
    seen_ids: set[int] = set()
    for row in champions:
        pid = int(row["id"])
        if pid in seen_ids or not row["oof_path"]:
            continue
        p = store.root / row["oof_path"]
        if p.is_file():
            seen_ids.add(pid)
            before_cands.append({
                "program_id": pid,
                "oof": np.load(p, allow_pickle=False).astype(np.float64, copy=False),
                "primary_metric": float(row["primary_metric"]),
            })
    if not before_cands:
        return None
    after_cands = [*before_cands, {"program_id": -1, "oof": cand_oof, "primary_metric": cand_metric}]
    try:
        before_ens = evaluate_task_ensemble(task, data, before_cands)
        after_ens = evaluate_task_ensemble(task, data, after_cands)
    except Exception:
        return None
    gain = signed_improvement(after_ens.ensemble_metric, before_ens.ensemble_metric, direction)
    if gain >= search.ensemble_min_gain and after_ens.weights.get(-1, 0.0) >= 0.05:
        return float(gain)
    return None


def record_result(
    store: Store,
    job,
    result: dict,
    search: SearchConfig,
    direction: Direction,
    *,
    ensemble_admission_gain: float | None = None,
) -> dict:
    job_id = job["id"]
    with store.connection(write=True) as conn:
        island = conn.execute("SELECT * FROM islands WHERE id=?", (job["island"],)).fetchone()
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (job["parent_id"],)).fetchone()
        baseline = conn.execute("SELECT * FROM programs WHERE job_id IS NULL").fetchone()
        status = result["status"]
        complete = status == "evaluated"
        delta = result["primary_metric"] - parent["primary_metric"] if complete else None
        current = island["generation"] == job["generation"]

        pop = population(conn, island, direction)
        active_non_seed = [p for p in pop if p["id"] != island["seed_id"]]
        track_best = active_non_seed[0] if active_non_seed else pop[0]
        grace = int(island["grace_remaining"] or 0)

        cand_obj = objective(result, search, direction) if complete else None
        improves_best = complete and is_better(cand_obj, float(track_best["objective"]), direction)
        beats_parent = complete and is_better(cand_obj, float(parent["objective"]), direction)
        beats_baseline = (
            complete and baseline is not None and is_better(cand_obj, float(baseline["objective"]), direction)
        )
        within_grace_floor = (
            complete
            and baseline is not None
            and signed_improvement(float(result["primary_metric"]), float(baseline["primary_metric"]), direction)
            >= -search.stage1_margin
        )
        enters_top_k = complete and beats_parent and (
            len(active_non_seed) < search.island_top_k
            or is_better(cand_obj, float(active_non_seed[search.island_top_k - 1]["objective"]), direction)
        )

        disposition = "revert"
        accepted = False
        if complete:
            if not current:
                accepted = False
                disposition = "stale_generation"
            elif grace > 0 and (not active_non_seed or beats_parent) and within_grace_floor:
                # Path 1: Grace-window seed / follow-up after initial paradigm launch or clean pivot.
                accepted = True
                disposition = (
                    "keep"
                    if (job["generation"] == 0 and (beats_parent or beats_baseline))
                    else "keep_grace"
                )
            elif not active_non_seed and (beats_parent or beats_baseline):
                accepted = True
                disposition = "keep"
            elif active_non_seed and (improves_best or enters_top_k):
                # Path 2: Standalone track objective improvement or Top-K admission.
                accepted = True
                disposition = "keep"
            elif ensemble_admission_gain is not None and ensemble_admission_gain >= search.ensemble_min_gain:
                # Path 3: Scale-free task-native OOF ensemble utility admission.
                accepted = True
                disposition = "keep_ensemble"
                result["ensemble_admission_gain"] = round(float(ensemble_admission_gain), 6)
            else:
                accepted = False
                disposition = "revert"
        else:
            accepted = False
            disposition = "stale_generation" if not current else "revert"

        result["disposition"] = disposition
        artifact_dir = f"evaluations/{job_id}"
        conn.execute(
            """INSERT INTO programs(job_id, island, generation, parent_id, solution_path, diagnostics_path,
               oof_path, primary_metric, mean_metric, fold_std, objective, accepted, active)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, job["island"], job["generation"], job["parent_id"], job["solution_path"],
             f"{artifact_dir}/diagnostics.json" if complete else None,
             f"{artifact_dir}/oof_preds.npy" if complete else None, result.get("primary_metric"),
             result.get("mean_metric"), result.get("fold_std"), cand_obj,
             accepted, accepted),
        )
        if accepted:
            trim_island_top_k(conn, job["island"], island["generation"], search.island_top_k, direction)

        completed = conn.execute("SELECT COUNT(*) + 1 FROM jobs WHERE state='done'").fetchone()[0]
        updated = conn.execute(
            """UPDATE jobs SET state='done', status=?, accepted=?, result=?, finished_order=?
            WHERE id=? AND state='running'""",
            (status, accepted, json.dumps(result, allow_nan=False), completed, job_id),
        )
        if updated.rowcount != 1:
            raise RuntimeError(f"Job {job_id} is not running")
        conn.execute("UPDATE work_orders SET state='done' WHERE job_id=?", (job_id,))

        hypothesis = json.loads(job["hypothesis"])
        conn.execute(
            """INSERT INTO beliefs(job_id, island, generation, axis, hypothesis, rationale, status, accepted, delta)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, job["island"], job["generation"], hypothesis["axis"], hypothesis["hypothesis"],
             hypothesis.get("rationale", ""), status, accepted, delta),
        )
        event(conn, "evaluation", {"status": status, "disposition": disposition, "order": completed}, job_id)
        if current:
            next_grace = max(0, grace - 1) if grace > 0 else 0
            resets_stagnation = improves_best or disposition in {"keep_grace", "keep_ensemble"}
            next_stagnation = 0 if resets_stagnation else int(island["stagnation"]) + 1
            if not active_non_seed and not accepted and status in {"smoke_failed", "evaluation_failed"}:
                next_last_status = None
            else:
                next_last_status = status
            conn.execute(
                "UPDATE islands SET stagnation=?, last_status=?, grace_remaining=? WHERE id=?",
                (next_stagnation, next_last_status, next_grace, job["island"]),
            )
        best_row = conn.execute(
            f"SELECT primary_metric FROM programs WHERE accepted=1 ORDER BY primary_metric {direction.sql_order}, id LIMIT 1"
        ).fetchone()
        return {
            "completed": completed,
            "accepted": accepted,
            "disposition": disposition,
            "objective": cand_obj,
            "best_metric": best_row["primary_metric"] if best_row is not None else None,
        }


def build_stage1_pruner(
    job,
    parent: dict,
    baseline_fold0: float | None,
    search: SearchConfig,
    direction: Direction,
    *,
    grace_remaining: int = 0,
) -> Callable[[float], bool] | None:
    if baseline_fold0 is None:
        return None
    parent_folds = parent.get("fold_metrics") if isinstance(parent, dict) else None
    parent_fold0 = float(parent_folds[0]) if parent_folds else baseline_fold0
    sign = direction.sign
    reason = job["reason"] or "deepen"
    if reason in {"seed", "pivot"} or grace_remaining > 0:
        anchor = baseline_fold0
    elif reason in {"deepen", "ensemble_polish", "routine"}:
        anchor = parent_fold0
    else:
        anchor = parent_fold0 if sign * parent_fold0 >= sign * baseline_fold0 else baseline_fold0
    threshold = anchor + sign * search.stage1_margin
    return lambda score: sign * score > sign * threshold


def consume(store: Store, config: Config, task: Task, data: object,
            baseline_fold0: float | None, changed: Condition, stop: Event) -> None:
    execution = config.execution
    while True:
        with changed:
            if stop.is_set():
                return
            job = store.claim()
            if job is None:
                if store.completed() == config.search.max_evaluations:
                    return
                changed.wait()
                continue
            changed.notify_all()
        task.verify_integrity()
        started = time.monotonic()
        if job["smoke_error"]:
            result = {"status": "smoke_failed", "error": job["smoke_error"]}
        else:
            emit(store.root, f"J{job['id']} T{job['island']} evaluating ({job['tier']}/{job['reason']})...")
            with store.connection() as conn:
                parent_path = conn.execute("SELECT diagnostics_path FROM programs WHERE id=?",
                                           (job["parent_id"],)).fetchone()[0]
                grace_row = conn.execute("SELECT grace_remaining FROM islands WHERE id=?",
                                         (job["island"],)).fetchone()
                grace = int(grace_row["grace_remaining"]) if grace_row is not None else 0
            parent = json.loads((store.root / parent_path).read_text())
            prune_stage1 = build_stage1_pruner(
                job, parent, baseline_fold0, config.search, task.direction, grace_remaining=grace,
            )
            output = store.root / "evaluations" / str(job["id"])
            if output.exists():
                shutil.rmtree(output)
            output.mkdir(parents=True)
            try:
                result = task.evaluate(store.root / job["solution_path"], data, output,
                                       timeout_s=execution.timeout_s, prune_stage1=prune_stage1,
                                       parent=parent)
                if result["status"] not in {"evaluated", "stage1_pruned"}:
                    raise ValueError(f"Invalid task evaluation status: {result['status']!r}")
            except CandidateError as exc:
                result = {"status": "evaluation_failed", "error": str(exc)}
        task.verify_integrity()
        ens_gain = evaluate_ensemble_admission(store, job, result, config.search, task, data)
        elapsed_s = time.monotonic() - started
        with changed:
            info = record_result(
                store, job, result, config.search, task.direction,
                ensemble_admission_gain=ens_gain,
            )
            changed.notify_all()
        metric_str = (
            f"{task.metric_name}={result['primary_metric']:.5f} obj={info['objective']:.5f}"
            if result["status"] == "evaluated"
            else (f"stage1={result['stage1_metric']:.5f}" if result["status"] == "stage1_pruned" else "no_metric")
        )
        best_str = f"best={info['best_metric']:.5f}" if info["best_metric"] is not None else "best=n/a"
        emit(
            store.root,
            f"J{job['id']} T{job['island']} {result['status']} ({info['disposition']}) {metric_str} "
            f"in {elapsed_s:.1f}s [{info['completed']}/{config.search.max_evaluations}] {best_str}",
        )
