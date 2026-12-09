from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from threading import Condition, Event

from autoresearch.config import Config, SearchConfig
from autoresearch.db import Store, event, prune_island, reset_weakest
from autoresearch.router import accepts, objective
from autoresearch.metrics import Direction
from autoresearch.task import CandidateError, Task


def record_result(store: Store, job, result: dict, search: SearchConfig, direction: Direction) -> None:
    job_id = job["id"]
    with store.connection(write=True) as conn:
        island = conn.execute("SELECT * FROM islands WHERE id=?", (job["island"],)).fetchone()
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (job["parent_id"],)).fetchone()
        status = result["status"]
        complete = status == "evaluated"
        delta = result["primary_metric"] - parent["primary_metric"] if complete else None
        current = island["generation"] == job["generation"]
        accepted = complete and current and accepts(result, parent, search, direction)
        result["disposition"] = "keep" if accepted else "stale_generation" if not current else "revert"
        artifact_dir = f"evaluations/{job_id}"
        conn.execute(
            """INSERT INTO programs(job_id, island, generation, parent_id, solution_path, diagnostics_path,
               oof_path, primary_metric, mean_metric, fold_std, objective, accepted, active)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (job_id, job["island"], job["generation"], job["parent_id"], job["solution_path"],
             f"{artifact_dir}/diagnostics.json" if complete else None,
             f"{artifact_dir}/oof_preds.npy" if complete else None, result.get("primary_metric"),
             result.get("mean_metric"), result.get("fold_std"), objective(result, search, direction) if complete else None,
             accepted, accepted),
        )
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
                     (job_id, job["island"], job["generation"], hypothesis["axis"], hypothesis["hypothesis"],
                      status, accepted, delta))
        event(conn, "evaluation", {"status": status, "disposition": result["disposition"], "order": completed}, job_id)
        if current:
            conn.execute("UPDATE islands SET stagnation=?, last_status=? WHERE id=?",
                         (0 if accepted else island["stagnation"] + 1, status, job["island"]))
            if search.prune_every and completed % search.prune_every == 0:
                prune_island(conn, job["island"], job_id, direction)
        if search.reset_every and completed % search.reset_every == 0:
            reset_weakest(conn, job_id, direction)


def consume(store: Store, config: Config, task: Task, data: object,
            prune_stage1: Callable[[float], bool] | None, changed: Condition, stop: Event) -> None:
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
        if job["smoke_error"]:
            result = {"status": "smoke_failed", "error": job["smoke_error"]}
        else:
            with store.connection() as conn:
                parent_path = conn.execute("SELECT diagnostics_path FROM programs WHERE id=?",
                                           (job["parent_id"],)).fetchone()[0]
            parent = json.loads((store.root / parent_path).read_text())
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
        with changed:
            record_result(store, job, result, config.search, task.direction)
            changed.notify_all()
