from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from threading import Condition, Event, Lock

from autoresearch.agent_adapter import AgentAdapter, ProposalResult, ProviderQuotaError
from autoresearch.config import Config
from autoresearch.db import Store
from autoresearch.director import build_brief_for_order, ensure_work_orders
from autoresearch.log import emit
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.task import CandidateError, Task


PROPOSAL_FAILURE_HYPOTHESIS = {
    "hypothesis": "The proposal did not satisfy the sandbox contract.",
    "rationale": "The agent did not write a valid hypothesis.json or left an invalid sandbox artifact.",
    "axis": "proposal_contract",
    "expected_slice_impact": "None; the candidate was rejected before evaluation.",
}

ADAPTER_FAILURE_HYPOTHESIS = {
    "hypothesis": "The proposal adapter failed before completing the sandbox edit.",
    "rationale": "The model subprocess timed out or returned an error after retries.",
    "axis": "proposal_adapter",
    "expected_slice_impact": "None; the failed proposal was recorded without aborting the campaign.",
}


def produce(store: Store, config: Config, adapter: AgentAdapter, task: Task, data: object,
            changed: Condition, stop: Event, *, plan_lock: Lock | None = None) -> None:
    search, execution = config.search, config.execution
    sample = Path(execution.sample_dir)
    check_script = task.check_script_path
    director_lock = plan_lock if plan_lock is not None else Lock()
    while True:
        with changed:
            if stop.is_set():
                return
            state, job_id, order = store.claim_work_order_and_reserve(
                search.max_evaluations, search.max_pending_jobs,
            )
            if state == "exhausted":
                return
            if state in {"full", "wait"}:
                changed.wait()
                continue
        if state == "need_plan":
            done_before = store.completed()
            plan_status = ensure_work_orders(store, config, adapter, task, data, director_lock)
            if plan_status == "exhausted":
                return
            if plan_status == "ready":
                with changed:
                    changed.notify_all()
                continue
            with changed:
                if stop.is_set():
                    return
                counts = store.job_counts()
                if counts["total"] >= search.max_evaluations:
                    return
                if store.queued_work_orders() or counts["done"] > done_before or counts["inflight"] == 0:
                    continue
                changed.wait()
            continue

        task.verify_integrity()
        route, parent_path, brief = build_brief_for_order(
            store, job_id, order, config, task, data, has_check_script=check_script is not None,
        )
        parent = store.root / parent_path
        output = store.root / "proposals" / str(job_id)
        model = config.coder_model
        partner_tag = f"+P{route.partner_id}" if route.partner_id is not None else ""
        emit(
            store.root,
            f"J{job_id} [{route.branch}] {route.tier}({model.model_id}) {route.action} "
            f"par=P{route.parent_id}{partner_tag} -> proposing...",
        )
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="round-", dir=store.root / "scratch") as directory:
            sandbox = Path(directory) / "sandbox"
            frozen = create_sandbox(sandbox, parent, brief, sample, task.program_md_path,
                                    check_script_path=check_script)
            try:
                metadata = adapter.propose(sandbox, model, round_id=job_id, trace_dir=output)
            except ProviderQuotaError as exc:
                propose_s = time.monotonic() - started
                emit(
                    store.root,
                    f"J{job_id} [{route.branch}] {route.tier} ABORTING on hard provider error in {propose_s:.1f}s: {exc}",
                )
                raise
            except (RuntimeError, OSError) as exc:
                propose_s = time.monotonic() - started
                task.verify_integrity()
                emit(
                    store.root,
                    f"J{job_id} [{route.branch}] {route.tier} proposal_failed in {propose_s:.1f}s: {exc}",
                )
                failed_meta = ProposalResult(0, 0, 0.0, False)
                with changed:
                    store.enqueue(job_id, asdict(route), parent_path, ADAPTER_FAILURE_HYPOTHESIS,
                                  asdict(failed_meta), f"proposal adapter failed: {exc}")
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
                    f"J{job_id} [{route.branch}] {route.tier} contract_failed in {propose_s:.1f}s "
                    f"(tok={metadata.input_tokens}/{metadata.output_tokens}{check_tag}): {exc}",
                )
                with changed:
                    store.enqueue(job_id, asdict(route), parent_path, PROPOSAL_FAILURE_HYPOTHESIS,
                                  asdict(metadata), f"proposal contract failed: {exc}")
                    changed.notify_all()
                continue
            task.verify_integrity()
            smoke_error = None
            try:
                task.smoke_test(
                    output / "solution.py", sample,
                    timeout_s=execution.smoke_timeout_s, scratch_dir=Path(directory),
                )
            except CandidateError as exc:
                smoke_error = str(exc)
            task.verify_integrity()
        smoke_tag = "smoke=ok" if smoke_error is None else "smoke=FAIL"
        emit(
            store.root,
            f"J{job_id} [{route.branch}] {route.tier} proposed in {propose_s:.1f}s "
            f"(tok={metadata.input_tokens}/{metadata.output_tokens}{check_tag} {smoke_tag})",
        )
        solution = (output / "solution.py").relative_to(store.root).as_posix()
        with changed:
            store.enqueue(job_id, asdict(route), solution, hypothesis, asdict(metadata), smoke_error)
            changed.notify_all()
