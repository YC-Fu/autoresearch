from __future__ import annotations

import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from threading import Condition, Event, Lock

from autoresearch.advisor import build_round_brief, maybe_run_advisor
from autoresearch.agent_adapter import AgentAdapter, ProposalResult, ProviderQuotaError
from autoresearch.config import Config, build_worker_env
from autoresearch.db import Store
from autoresearch.eda import strip_baseline_slices_section
from autoresearch.log import emit
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.task import CandidateError, Task


PROPOSAL_FAILURE_HYPOTHESIS = {
    "hypothesis": "The proposal did not satisfy the sandbox contract.",
    "rationale": "The agent did not write a valid hypothesis.json or left an invalid sandbox artifact.",
    "axis": "proposal_contract",
    "expected_slice_impact": "None; the candidate was rejected before evaluation.",
    "changes": ["Contract violation before evaluation"],
}

ADAPTER_FAILURE_HYPOTHESIS = {
    "hypothesis": "The proposal adapter failed before completing the sandbox edit.",
    "rationale": "The model subprocess timed out or returned an error after retries.",
    "axis": "proposal_adapter",
    "expected_slice_impact": "None; the failed proposal was recorded without aborting the campaign.",
    "changes": ["Proposal adapter runtime error"],
}


def _load_eda_for_sandbox(store: Store, *, enable_feedback: bool) -> str | None:
    eda_path = store.root / "eda_report.md"
    if not eda_path.is_file():
        return None
    text = eda_path.read_text(encoding="utf-8", errors="replace")
    return text if enable_feedback else strip_baseline_slices_section(text)


def _parent_dev_reference(
    store: Store,
    parent_id: int,
    sample_dir: Path,
    check_script_path: Path | None,
    *,
    enable_feedback: bool,
    sandbox_threads: int = 2,
    timeout_s: float = 180.0,
) -> dict | None:
    """Compute and cache the parent's exact same-split dev_slice metric for apples-to-apples screening."""
    if not enable_feedback or check_script_path is None or not check_script_path.is_file():
        return None
    parent = store.program(parent_id)
    if parent is None or not parent["solution_path"]:
        return None
    parent_solution = store.root / parent["solution_path"]
    if not parent_solution.is_file():
        return None
    cache_dir = store.root / "scratch" / "dev_ref_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"p{parent_id}.json"
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                if cached.get("skipped_reason"):
                    return None
                if cached.get("parent_dev_metric") is not None:
                    return cached
        except (OSError, json.JSONDecodeError):
            pass

    def _write_cache(payload: dict) -> None:
        tmp_cache = cache_dir / f".p{parent_id}.{time.time_ns()}.tmp"
        tmp_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_cache.replace(cache_path)

    with tempfile.TemporaryDirectory(prefix=f"devref-p{parent_id}-", dir=store.root / "scratch") as tmp:
        stage = Path(tmp)
        (stage / "workspace").mkdir()
        shutil.copyfile(parent_solution, stage / "workspace" / "solution.py")
        shutil.copyfile(check_script_path, stage / "check_solution.py")
        shutil.copytree(sample_dir, stage / "data_sample")
        json_out = stage / "dev_out.json"
        env = build_worker_env(sandbox_threads, gpu_mem_fraction=0.40, isolated=False)
        cmd = [sys.executable, str(stage / "check_solution.py"), "--code-only", "--json-out", str(json_out)]
        try:
            with subprocess.Popen(
                cmd,
                cwd=stage,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            ) as proc:
                try:
                    returncode = proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                    emit(store.root, f"DEVREF P{parent_id} skipped: timed out after {timeout_s:g}s")
                    _write_cache({"parent_id": parent_id, "parent_dev_metric": None, "skipped_reason": "timeout"})
                    return None
        except OSError as exc:
            emit(store.root, f"DEVREF P{parent_id} skipped: {exc}")
            return None
        if returncode != 0 or not json_out.is_file():
            return None
        try:
            dev_info = json.loads(json_out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    ref = {
        "parent_id": parent_id,
        "parent_primary_metric": float(parent["primary_metric"]) if parent["primary_metric"] is not None else None,
        "parent_dev_metric": dev_info.get("dev_metric"),
        "parent_dev_overfit_gap": dev_info.get("overfit_gap"),
        "dev_train_rows": dev_info.get("dev_train_rows"),
        "dev_val_rows": dev_info.get("dev_val_rows"),
    }
    _write_cache(ref)
    return ref


def _call_smoke_test(
    task: Task,
    solution: Path,
    sample: Path,
    *,
    timeout_s: float,
    scratch_dir: Path,
    num_threads: int,
) -> None:
    sig = inspect.signature(task.smoke_test)
    kwargs: dict[str, object] = {"timeout_s": timeout_s, "scratch_dir": scratch_dir}
    if "num_threads" in sig.parameters:
        kwargs["num_threads"] = num_threads
    task.smoke_test(solution, sample, **kwargs)


def produce(
    store: Store,
    config: Config,
    adapter: AgentAdapter,
    task: Task,
    data: object,
    changed: Condition,
    stop: Event,
    *,
    advisor_lock: Lock | None = None,
) -> None:
    search, execution = config.search, config.execution
    sample = Path(execution.sample_dir)
    check_script = task.check_script_path
    lock = advisor_lock if advisor_lock is not None else Lock()
    sandbox_extra_env = {"AUTORESEARCH_NO_FEEDBACK": "1"} if not config.ablation.enable_feedback else None

    while True:
        # Low-frequency milestone check: returns None immediately between milestones (0 LLM calls).
        maybe_run_advisor(store, config, adapter, task, data, lock)

        with changed:
            if stop.is_set():
                return
            state, job_id, assignment = store.claim_next_round(
                search.max_evaluations,
                search.max_pending_jobs,
                stagnation_limit=search.stagnation_limit,
            )
            if state == "exhausted":
                return
            if state == "need_opening":
                # Another thread or next iteration will run opening advisor.
                pass
            elif state in {"full", "wait"}:
                changed.wait()
                continue
        if state == "need_opening":
            maybe_run_advisor(store, config, adapter, task, data, lock)
            with changed:
                changed.notify_all()
            continue

        assert job_id is not None and assignment is not None
        task.verify_integrity()
        parent_path, brief, partner_path, ens_ref_path = build_round_brief(
            store, job_id, assignment, config, task, data, has_check_script=check_script is not None,
        )
        parent = store.root / parent_path
        output = store.root / "proposals" / str(job_id)
        model = config.research_model
        branch = assignment["branch"]
        action = assignment["action"]
        partner_tag = f"+P{assignment['partner_id']}" if assignment.get("partner_id") is not None else ""
        emit(
            store.root,
            f"J{job_id} [{branch}] ({model.model_id}) {action} "
            f"par=P{assignment['parent_id']}{partner_tag} -> proposing...",
        )
        started = time.monotonic()
        eda_text = _load_eda_for_sandbox(store, enable_feedback=config.ablation.enable_feedback)
        dev_ref = _parent_dev_reference(
            store,
            int(assignment["parent_id"]),
            sample,
            check_script,
            enable_feedback=config.ablation.enable_feedback,
            sandbox_threads=execution.sandbox_threads,
        )

        with tempfile.TemporaryDirectory(prefix="round-", dir=store.root / "scratch") as directory:
            sandbox = Path(directory) / "sandbox"
            frozen = create_sandbox(
                sandbox,
                parent,
                brief,
                sample,
                task.program_md_path,
                check_script_path=check_script,
                eda_report_text=eda_text,
                partner_solution_path=partner_path,
                ensemble_reference_path=ens_ref_path,
                parent_dev_ref=dev_ref,
            )
            try:
                metadata = adapter.propose(
                    sandbox,
                    model,
                    round_id=job_id,
                    trace_dir=output,
                    sandbox_threads=execution.sandbox_threads,
                    extra_env=sandbox_extra_env,
                )
            except ProviderQuotaError as exc:
                propose_s = time.monotonic() - started
                emit(
                    store.root,
                    f"J{job_id} [{branch}] ABORTING on hard provider error in {propose_s:.1f}s: {exc}",
                )
                raise
            except (RuntimeError, OSError) as exc:
                propose_s = time.monotonic() - started
                task.verify_integrity()
                emit(store.root, f"J{job_id} [{branch}] proposal_failed in {propose_s:.1f}s: {exc}")
                failed_meta = ProposalResult(0, 0, 0.0, False)
                with changed:
                    store.enqueue(
                        job_id, assignment, parent_path, ADAPTER_FAILURE_HYPOTHESIS,
                        asdict(failed_meta), f"proposal adapter failed: {exc}",
                    )
                    changed.notify_all()
                continue
            propose_s = time.monotonic() - started
            check_tag = ""
            meta_file = output / "agent_meta.json"
            if meta_file.is_file():
                try:
                    agent_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if "used_check_solution" in agent_meta:
                        check_tag = f" check_sol={'yes' if agent_meta['used_check_solution'] else 'no'}"
                except json.JSONDecodeError:
                    pass
            try:
                hypothesis = capture_sandbox(sandbox, parent, frozen, output)
            except ValueError as exc:
                task.verify_integrity()
                emit(
                    store.root,
                    f"J{job_id} [{branch}] contract_failed in {propose_s:.1f}s "
                    f"(tok={metadata.input_tokens}/{metadata.output_tokens}{check_tag}): {exc}",
                )
                with changed:
                    store.enqueue(
                        job_id, assignment, parent_path, PROPOSAL_FAILURE_HYPOTHESIS,
                        asdict(metadata), f"proposal contract failed: {exc}",
                    )
                    changed.notify_all()
                continue
            task.verify_integrity()
            smoke_error = None
            try:
                _call_smoke_test(
                    task,
                    output / "solution.py",
                    sample,
                    timeout_s=execution.smoke_timeout_s,
                    scratch_dir=Path(directory),
                    num_threads=execution.sandbox_threads,
                )
            except CandidateError as exc:
                smoke_error = str(exc)
            task.verify_integrity()
        smoke_tag = "smoke=ok" if smoke_error is None else "smoke=FAIL"
        emit(
            store.root,
            f"J{job_id} [{branch}] proposed in {propose_s:.1f}s "
            f"(tok={metadata.input_tokens}/{metadata.output_tokens}{check_tag} {smoke_tag})",
        )
        solution = (output / "solution.py").relative_to(store.root).as_posix()
        with changed:
            store.enqueue(job_id, assignment, solution, hypothesis, asdict(metadata), smoke_error)
            changed.notify_all()
