from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from threading import Condition, Event

from autoresearch.config import Config, SearchConfig
from autoresearch.db import Store, event, population, prune_island, reset_weakest, trim_island_top_k
from autoresearch.log import emit
from autoresearch.metrics import Direction
from autoresearch.router import accepts, objective
from autoresearch.task import CandidateError, Task


def record_result(store: Store, job, result: dict, search: SearchConfig, direction: Direction) -> dict:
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
        prev_best = pop[0]
        active_non_seed = [p for p in pop if p["id"] != island["seed_id"]]

        def beats_obj(cand_obj: float, ref_obj: float) -> bool:
            adjusted = cand_obj + direction.sign * search.acceptance_epsilon
            return direction.sign * adjusted < direction.sign * ref_obj

        cand_obj = objective(result, search, direction) if complete else None
        improves_best = complete and beats_obj(cand_obj, prev_best["objective"])
        beats_parent = complete and accepts(result, parent, search, direction)
        beats_baseline = complete and baseline is not None and beats_obj(cand_obj, baseline["objective"])
        midpoint = (
            0.5 * (baseline["objective"] + prev_best["objective"])
            if baseline is not None
            else prev_best["objective"]
        )
        closes_half_gap = complete and beats_obj(cand_obj, midpoint)

        if complete:
            if current:
                if not active_non_seed:
                    accepted = beats_parent or beats_baseline
                elif len(active_non_seed) < search.island_top_k:
                    accepted = beats_parent or closes_half_gap
                else:
                    kth = active_non_seed[search.island_top_k - 1]
                    accepted = beats_parent or (closes_half_gap and beats_obj(cand_obj, kth["objective"]))
            else:
                # Never discard a strong late-finishing candidate after a concurrent reset.
                accepted = improves_best
        else:
            accepted = False

        stored_generation = island["generation"] if (accepted and not current) else job["generation"]
        result["disposition"] = "keep" if accepted else ("stale_generation" if not current else "revert")
        artifact_dir = f"evaluations/{job_id}"
        conn.execute(
            """INSERT INTO programs(job_id, island, generation, parent_id, solution_path, diagnostics_path,
               oof_path, primary_metric, mean_metric, fold_std, objective, accepted, active)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, job["island"], stored_generation, job["parent_id"], job["solution_path"],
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
        hypothesis = json.loads(job["hypothesis"])
        conn.execute("INSERT INTO beliefs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (job_id, job["island"], stored_generation, hypothesis["axis"], hypothesis["hypothesis"],
                      status, accepted, delta))
        event(conn, "evaluation", {"status": status, "disposition": result["disposition"], "order": completed}, job_id)
        if current or accepted:
            next_stagnation = 0 if improves_best else island["stagnation"] + 1
            next_last_status = (
                None
                if (not active_non_seed and not accepted and status in {"smoke_failed", "evaluation_failed"})
                else status
            )
            conn.execute("UPDATE islands SET stagnation=?, last_status=? WHERE id=?",
                         (next_stagnation, next_last_status, job["island"]))
            if search.prune_every and completed % search.prune_every == 0:
                prune_island(conn, job["island"], job_id, direction)
        reset_info = None
        if search.reset_every and completed % search.reset_every == 0:
            reset_info = reset_weakest(conn, job_id, direction)
        best_row = conn.execute(
            f"SELECT primary_metric FROM programs WHERE accepted=1 ORDER BY primary_metric {direction.sql_order}, id LIMIT 1"
        ).fetchone()
        return {
            "completed": completed,
            "accepted": accepted,
            "disposition": result["disposition"],
            "objective": cand_obj,
            "best_metric": best_row["primary_metric"] if best_row is not None else None,
            "reset": reset_info,
        }


def build_stage1_pruner(job, parent: dict, baseline_fold0: float | None,
                        search: SearchConfig, direction: Direction) -> Callable[[float], bool] | None:
    if baseline_fold0 is None:
        return None
    parent_folds = parent.get("fold_metrics") if isinstance(parent, dict) else None
    parent_fold0 = float(parent_folds[0]) if parent_folds else baseline_fold0
    sign = direction.sign
    if job["reason"] == "routine":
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
            emit(store.root, f"J{job['id']} I{job['island']} evaluating ({job['tier']}/{job['reason']})...")
            with store.connection() as conn:
                parent_path = conn.execute("SELECT diagnostics_path FROM programs WHERE id=?",
                                           (job["parent_id"],)).fetchone()[0]
            parent = json.loads((store.root / parent_path).read_text())
            prune_stage1 = (build_stage1_pruner(job, parent, baseline_fold0, config.search, task.direction)
                            if config.ablation.enable_cascade else None)
            output = store.root / "evaluations" / str(job["id"])
            if output.exists():
                shutil.rmtree(output)
            output.mkdir(parents=True)
            try:
                result = task.evaluate(store.root / job["solution_path"], data, output,
                                       timeout_s=execution.timeout_s, prune_stage1=prune_stage1,
                                       parent=parent, use_docker=execution.use_docker, docker_image=execution.docker_image)
                if result["status"] not in {"evaluated", "stage1_pruned"}:
                    raise ValueError(f"Invalid task evaluation status: {result['status']!r}")
            except CandidateError as exc:
                result = {"status": "evaluation_failed", "error": str(exc)}
        task.verify_integrity()
        elapsed_s = time.monotonic() - started
        with changed:
            info = record_result(store, job, result, config.search, task.direction)
            changed.notify_all()
        metric_str = (
            f"{task.metric_name}={result['primary_metric']:.5f} obj={info['objective']:.5f}"
            if result["status"] == "evaluated"
            else (f"stage1={result['stage1_metric']:.5f}" if result["status"] == "stage1_pruned" else "no_metric")
        )
        best_str = f"best={info['best_metric']:.5f}" if info["best_metric"] is not None else "best=n/a"
        emit(
            store.root,
            f"J{job['id']} I{job['island']} {result['status']} ({info['disposition']}) {metric_str} "
            f"in {elapsed_s:.1f}s [{info['completed']}/{config.search.max_evaluations}] {best_str}",
        )
        if info["reset"] is not None:
            r = info["reset"]
            emit(store.root, f"RESET I{r['island']} <- I{r['source_island']} (seed=P{r['seed_id']}, gen={r['generation']})")
