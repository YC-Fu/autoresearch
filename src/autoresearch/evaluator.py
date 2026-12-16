from __future__ import annotations

import inspect
import json
import shutil
import time
from collections.abc import Callable
from threading import Condition, Event

import numpy as np

from autoresearch.config import Config, SearchConfig
from autoresearch.db import Store, event
from autoresearch.log import emit
from autoresearch.metrics import Direction, is_better, objective, signed_improvement
from autoresearch.task import CandidateError, Task, evaluate_task_ensemble


def accepts(candidate: dict, parent: dict, search: SearchConfig, direction: Direction | str) -> bool:
    return is_better(objective(candidate, search, direction), float(parent["objective"]), direction)


def evaluate_ensemble_gain(
    store: Store,
    job,
    result: dict,
    search: SearchConfig,
    task: Task,
    data: object | None,
) -> float | None:
    """Measure marginal task-native OOF ensemble/stacking gain of a completed candidate."""
    if data is None or result.get("status") != "evaluated":
        return None
    direction = task.direction
    baseline = store.baseline()
    if baseline is None:
        return None
    winner = store.winner()
    cand_metric = float(result["primary_metric"])
    base_metric = float(baseline["primary_metric"])
    best_metric = float(winner["primary_metric"])
    if signed_improvement(cand_metric, base_metric, direction) < -search.stage1_margin:
        return None
    if signed_improvement(cand_metric, best_metric, direction) < -search.stage1_margin:
        return None

    eval_dir = store.root / "evaluations" / str(job["id"])
    oof_path = eval_dir / "oof_preds.npy"
    if not oof_path.is_file():
        return None
    cand_oof = np.load(oof_path, allow_pickle=False).astype(np.float64, copy=False)
    cand_entry: dict[str, object] = {
        "program_id": -1,
        "oof": cand_oof,
        "primary_metric": cand_metric,
    }
    cand_proba_path = eval_dir / "oof_proba.npy"
    if cand_proba_path.is_file():
        cand_entry["oof_proba"] = np.load(cand_proba_path, allow_pickle=False).astype(np.float64, copy=False)

    pool = store.archive_ensemble_pool(
        max_pool=search.ensemble_max_pool,
        corr_threshold=search.ensemble_corr_threshold,
    )
    before_cands = []
    for row in pool:
        if not row["oof_path"]:
            continue
        p = store.root / row["oof_path"]
        if p.is_file():
            entry: dict[str, object] = {
                "program_id": int(row["id"]),
                "oof": np.load(p, allow_pickle=False).astype(np.float64, copy=False),
                "primary_metric": float(row["primary_metric"]),
            }
            proba_rel = row["oof_proba_path"] if "oof_proba_path" in row.keys() else None
            if proba_rel:
                pp = store.root / proba_rel
                if pp.is_file():
                    entry["oof_proba"] = np.load(pp, allow_pickle=False).astype(np.float64, copy=False)
            before_cands.append(entry)
    if not before_cands:
        return None
    after_cands = [*before_cands, cand_entry]
    try:
        before_ens = evaluate_task_ensemble(
            task,
            data,
            before_cands,
            min_weight=search.ensemble_min_weight,
            max_members=search.ensemble_max_members,
        )
        after_ens = evaluate_task_ensemble(
            task,
            data,
            after_cands,
            min_weight=search.ensemble_min_weight,
            max_members=search.ensemble_max_members,
        )
    except Exception:
        return None
    gain = signed_improvement(after_ens.ensemble_metric, before_ens.ensemble_metric, direction)
    if gain >= search.ensemble_min_gain and after_ens.weights.get(-1, 0.0) >= search.ensemble_min_weight:
        return float(gain)
    return None


def adjudicate_ledger_entry(
    *,
    status: str,
    within_floor: bool,
    beats_global: bool,
    signed_delta: float | None,
    ensemble_gain: float | None,
    overfit_gap: float | None,
    error_text: str | None,
    search: SearchConfig,
) -> tuple[str, str]:
    """Frozen evaluator adjudication: classify every completed job into ('win' | 'dead_end', reason)."""
    if status != "evaluated":
        if error_text and "timeout" in error_text.lower():
            return "dead_end", "timeout"
        return "dead_end", status
    if not within_floor:
        return "dead_end", "below_floor"

    has_ens_gain = ensemble_gain is not None and ensemble_gain >= search.ensemble_min_gain
    severe_overfit_limit = max(search.overfit_margin * 2.5, search.overfit_margin + 0.05)
    severe_overfit = overfit_gap is not None and float(overfit_gap) > severe_overfit_limit
    if severe_overfit and not has_ens_gain:
        return "dead_end", "severe_overfit"

    improved_parent = signed_delta is not None and signed_delta > 1e-7
    if improved_parent or has_ens_gain:
        if beats_global:
            return "win", "new_best"
        if has_ens_gain and not improved_parent:
            return "win", "ensemble_gain"
        return "win", "improved_parent"
    if signed_delta is not None and abs(signed_delta) <= 1e-7:
        return "dead_end", "no_gain"
    return "dead_end", "regressed"


def record_result(
    store: Store,
    job,
    result: dict,
    search: SearchConfig,
    direction: Direction,
    *,
    ensemble_gain: float | None = None,
) -> dict:
    job_id = int(job["id"])
    branch = str(job["branch"] or "main")
    artifact_dir = f"evaluations/{job_id}"
    oof_proba_rel = (
        f"{artifact_dir}/oof_proba.npy"
        if (store.root / artifact_dir / "oof_proba.npy").is_file()
        else None
    )

    with store.connection(write=True) as conn:
        parent = conn.execute("SELECT * FROM programs WHERE id=?", (job["parent_id"],)).fetchone()
        baseline = conn.execute("SELECT * FROM programs WHERE job_id IS NULL").fetchone()
        prev_best_obj_row = conn.execute(
            f"SELECT objective FROM programs WHERE accepted=1 ORDER BY objective {direction.sql_order}, id LIMIT 1"
        ).fetchone()
        prev_best_metric_row = conn.execute(
            f"SELECT primary_metric FROM programs WHERE accepted=1 ORDER BY primary_metric {direction.sql_order}, id LIMIT 1"
        ).fetchone()

        status = str(result["status"])
        complete = status == "evaluated"
        cand_metric = float(result["primary_metric"]) if complete else None
        overfit_gap = float(result["overfit_gap"]) if (complete and result.get("overfit_gap") is not None) else None
        signed_delta = (
            signed_improvement(cand_metric, float(parent["primary_metric"]), direction)
            if (complete and cand_metric is not None and parent is not None and parent["primary_metric"] is not None)
            else None
        )
        cand_obj = objective(result, search, direction) if complete else None

        within_floor = (
            complete
            and baseline is not None
            and cand_metric is not None
            and signed_improvement(cand_metric, float(baseline["primary_metric"]), direction) >= -search.stage1_margin
        )
        beats_global_best = (
            complete
            and prev_best_obj_row is not None
            and is_better(cand_obj, float(prev_best_obj_row["objective"]), direction)
        )
        beats_global_metric = (
            complete
            and cand_metric is not None
            and prev_best_metric_row is not None
            and is_better(cand_metric, float(prev_best_metric_row["primary_metric"]), direction)
        )
        beats_global = beats_global_best or beats_global_metric

        archived = False
        disposition = status
        if complete:
            if not within_floor:
                archived = False
                disposition = "below_floor"
            else:
                archived = True
                if beats_global:
                    disposition = "new_best"
                elif ensemble_gain is not None and ensemble_gain >= search.ensemble_min_gain:
                    disposition = "ensemble_gain"
                    result["ensemble_gain"] = round(float(ensemble_gain), 6)
                else:
                    disposition = "archived"

        ledger_outcome, ledger_reason = adjudicate_ledger_entry(
            status=status,
            within_floor=within_floor,
            beats_global=beats_global,
            signed_delta=signed_delta,
            ensemble_gain=ensemble_gain,
            overfit_gap=overfit_gap,
            error_text=result.get("error"),
            search=search,
        )
        won = ledger_outcome == "win"

        result["disposition"] = disposition
        result["ledger_outcome"] = ledger_outcome
        result["ledger_reason"] = ledger_reason

        # programs.accepted tracks archive eligibility (completed & within floor, usable as branch parent/ensemble member).
        # jobs.accepted tracks round-level win adjudication (ledger_outcome == 'win').
        prog_id = conn.execute(
            """INSERT INTO programs(job_id, parent_id, branch, solution_path, diagnostics_path,
               oof_path, oof_proba_path, primary_metric, mean_metric, fold_std, overfit_gap, objective, accepted)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id""",
            (
                job_id,
                job["parent_id"],
                branch,
                job["solution_path"],
                f"{artifact_dir}/diagnostics.json" if complete else None,
                f"{artifact_dir}/oof_preds.npy" if complete else None,
                oof_proba_rel if complete else None,
                cand_metric,
                result.get("mean_metric"),
                result.get("fold_std"),
                overfit_gap,
                cand_obj,
                int(archived),
            ),
        ).fetchone()[0]

        completed = int(conn.execute("SELECT COUNT(*) + 1 FROM jobs WHERE state='done'").fetchone()[0])
        updated = conn.execute(
            """UPDATE jobs SET state='done', status=?, accepted=?, result=?, finished_order=?
               WHERE id=? AND state='running'""",
            (status, int(won), json.dumps(result, allow_nan=False), completed, job_id),
        )
        if updated.rowcount != 1:
            raise RuntimeError(f"Job {job_id} is not running")

        hypothesis = json.loads(job["hypothesis"])
        changes = hypothesis.get("changes")
        if not isinstance(changes, list) or not changes:
            changes = [hypothesis["hypothesis"]]
        conn.execute(
            """INSERT INTO branch_ledger(
                   job_id, program_id, parent_id, branch, outcome, reason,
                   axis, changes_json, hypothesis, rationale,
                   primary_metric, delta_vs_parent, ensemble_gain, overfit_gap, duration_s
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                job_id,
                int(prog_id),
                job["parent_id"],
                branch,
                ledger_outcome,
                ledger_reason,
                hypothesis["axis"],
                json.dumps(changes, ensure_ascii=False),
                hypothesis["hypothesis"],
                hypothesis.get("rationale", ""),
                cand_metric,
                round(float(signed_delta), 6) if signed_delta is not None else None,
                round(float(ensemble_gain), 6) if ensemble_gain is not None else None,
                overfit_gap,
                float(result.get("duration_s") or 0.0),
            ),
        )

        # Update branch stagnation counter atomically.
        if ledger_outcome == "win":
            conn.execute("UPDATE branches SET stagnation=0 WHERE name=?", (branch,))
        else:
            conn.execute("UPDATE branches SET stagnation=stagnation+1 WHERE name=?", (branch,))

        event(
            conn,
            "evaluation",
            {
                "program_id": int(prog_id),
                "status": status,
                "disposition": disposition,
                "ledger_outcome": ledger_outcome,
                "ledger_reason": ledger_reason,
                "order": completed,
            },
            job_id,
        )
        best_row = conn.execute(
            f"SELECT primary_metric FROM programs WHERE accepted=1 ORDER BY primary_metric {direction.sql_order}, id LIMIT 1"
        ).fetchone()
        return {
            "program_id": int(prog_id),
            "completed": completed,
            "accepted": won,
            "won": won,
            "archived": archived,
            "disposition": disposition,
            "ledger_outcome": ledger_outcome,
            "ledger_reason": ledger_reason,
            "objective": cand_obj,
            "best_metric": best_row["primary_metric"] if best_row is not None else None,
        }


def build_stage1_pruner(
    job,
    parent: dict,
    baseline_fold0: float | None,
    search: SearchConfig,
    direction: Direction,
) -> Callable[[float], bool] | None:
    if baseline_fold0 is None:
        return None
    parent_folds = parent.get("fold_metrics") if isinstance(parent, dict) else None
    parent_fold0 = float(parent_folds[0]) if parent_folds else baseline_fold0
    sign = direction.sign
    action = job["action"] or "iterate"
    if action in {"branch", "pivot"}:
        anchor = baseline_fold0
    else:
        anchor = parent_fold0 if sign * parent_fold0 <= sign * baseline_fold0 else baseline_fold0
    threshold = anchor + sign * search.stage1_margin
    return lambda score: sign * score > sign * threshold


def _call_task_evaluate(
    task: Task,
    solution: Path,
    data: object,
    output: Path,
    *,
    timeout_s: float,
    prune_stage1: Callable[[float], bool] | None,
    parent: dict | None,
    num_threads: int,
    gpu_mem_fraction: float,
) -> dict:
    sig = inspect.signature(task.evaluate)
    kwargs: dict[str, object] = {
        "timeout_s": timeout_s,
        "prune_stage1": prune_stage1,
        "parent": parent,
    }
    if "num_threads" in sig.parameters:
        kwargs["num_threads"] = num_threads
    if "gpu_mem_fraction" in sig.parameters:
        kwargs["gpu_mem_fraction"] = gpu_mem_fraction
    return task.evaluate(solution, data, output, **kwargs)


def consume(
    store: Store,
    config: Config,
    task: Task,
    data: object,
    baseline_fold0: float | None,
    changed: Condition,
    stop: Event,
) -> None:
    execution = config.execution
    eval_threads = config.resolved_evaluator_threads
    gpu_frac = config.resolved_gpu_mem_fraction
    while True:
        with changed:
            if stop.is_set():
                return
            job = store.claim()
            if job is None:
                if store.completed() >= config.search.max_evaluations:
                    return
                changed.wait()
                continue
        started = time.monotonic()
        branch = job["branch"] or "main"
        action = job["action"] or "iterate"
        if job["smoke_error"]:
            result = {"status": "smoke_failed", "error": job["smoke_error"], "duration_s": 0.0}
        else:
            emit(store.root, f"J{job['id']} [{branch}] evaluating ({action}, threads={eval_threads})...")
            output = store.root / "evaluations" / str(job["id"])
            if output.exists():
                shutil.rmtree(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            with store.connection() as conn:
                parent_row = conn.execute(
                    "SELECT diagnostics_path FROM programs WHERE id=?", (job["parent_id"],)
                ).fetchone()
            parent = (
                json.loads((store.root / parent_row["diagnostics_path"]).read_text(encoding="utf-8"))
                if parent_row and parent_row["diagnostics_path"]
                else {}
            )
            prune = build_stage1_pruner(job, parent, baseline_fold0, config.search, task.direction)
            try:
                task.verify_integrity()
                result = _call_task_evaluate(
                    task,
                    store.root / job["solution_path"],
                    data,
                    output,
                    timeout_s=execution.timeout_s,
                    prune_stage1=prune,
                    parent=parent,
                    num_threads=eval_threads,
                    gpu_mem_fraction=gpu_frac,
                )
                task.verify_integrity()
            except CandidateError as exc:
                task.verify_integrity()
                result = {"status": "evaluation_failed", "error": str(exc), "duration_s": time.monotonic() - started}
        if "duration_s" not in result:
            result["duration_s"] = time.monotonic() - started

        ens_gain = evaluate_ensemble_gain(store, job, result, config.search, task, data)
        with changed:
            outcome = record_result(
                store, job, result, config.search, task.direction, ensemble_gain=ens_gain,
            )
            changed.notify_all()
        metric = result.get("primary_metric")
        metric_text = (
            f"{task.metric_name}={metric:.5f} obj={outcome['objective']:.5f}"
            if metric is not None and outcome["objective"] is not None
            else (f"stage1={result['stage1_metric']:.5f}" if "stage1_metric" in result else "no_metric")
        )
        best_text = f" best={outcome['best_metric']:.5f}" if outcome["best_metric"] is not None else ""
        ens_text = f" ens_gain=+{result['ensemble_gain']:.5f}" if "ensemble_gain" in result else ""
        emit(
            store.root,
            f"J{job['id']}->P{outcome['program_id']} [{branch}] {result['status']} "
            f"({outcome['ledger_outcome']}:{outcome['ledger_reason']}) "
            f"{metric_text}{ens_text} in {result.get('duration_s', 0.0):.1f}s "
            f"[{outcome['completed']}/{config.search.max_evaluations}]{best_text}",
        )
