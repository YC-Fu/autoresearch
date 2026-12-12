from __future__ import annotations

import inspect
import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from threading import Condition, Event

from autoresearch.agent_adapter import AgentAdapter, ProposalResult
from autoresearch.config import Config
from autoresearch.db import Store
from autoresearch.log import emit
from autoresearch.router import choose_route
from autoresearch.sandbox import capture_sandbox, create_sandbox
from autoresearch.task import CandidateError, Task


PROPOSAL_FAILURE_HYPOTHESIS = {
    "hypothesis": "The proposal did not satisfy the sandbox contract.",
    "last_round_diagnosis": "The agent did not write a valid hypothesis.json or left an invalid sandbox artifact.",
    "axis": "proposal_contract",
    "expected_slice_impact": "None; the candidate was rejected before evaluation.",
}

ADAPTER_FAILURE_HYPOTHESIS = {
    "hypothesis": "The proposal adapter failed before completing the sandbox edit.",
    "last_round_diagnosis": "The model subprocess timed out or returned an error after retries.",
    "axis": "proposal_adapter",
    "expected_slice_impact": "None; the failed proposal was recorded without aborting the campaign.",
}


def produce(store: Store, config: Config, adapter: AgentAdapter, task: Task, data: object,
            changed: Condition, stop: Event) -> None:
    search, execution = config.search, config.execution
    sample = Path(execution.sample_dir)
    check_script = task.check_script_path
    while True:
        with changed:
            if stop.is_set():
                return
            state, job_id = store.reserve(
                search.max_evaluations, search.max_pending_jobs, islands=search.islands,
                stagger_cold_start=(search.islands > 1),
            )
            if state == "exhausted":
                return
            if state in {"full", "wait"}:
                changed.wait()
                continue
        task.verify_integrity()
        route, parent_path, brief = choose_route(
            store, job_id, search, config.ablation, task, data,
            has_check_script=check_script is not None,
        )
        parent = store.root / parent_path
        output = store.root / "proposals" / str(job_id)
        model = getattr(config.models, route.tier)
        partner_tag = f"+P{route.partner_id}" if route.partner_id is not None else ""
        emit(
            store.root,
            f"J{job_id} I{route.island} {route.tier}({model.model_id}) {route.reason} "
            f"par=P{route.parent_id}{partner_tag} -> proposing...",
        )
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="round-", dir=store.root / "scratch") as directory:
            sandbox = Path(directory) / "sandbox"
            frozen = create_sandbox(sandbox, parent, brief, sample, task.program_md_path,
                                    check_script_path=check_script)
            try:
                metadata = adapter.propose(sandbox, model, round_id=job_id, trace_dir=output)
            except (RuntimeError, OSError) as exc:
                propose_s = time.monotonic() - started
                task.verify_integrity()
                emit(
                    store.root,
                    f"J{job_id} I{route.island} {route.tier} proposal_failed in {propose_s:.1f}s: {exc}",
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
                    f"J{job_id} I{route.island} {route.tier} contract_failed in {propose_s:.1f}s "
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
                smoke_kwargs: dict[str, object] = {
                    "timeout_s": execution.smoke_timeout_s,
                    "scratch_dir": Path(directory),
                }
                # Temporary while live prudential-flash-first-50 keeps tasks/prudential_life frozen.
                if "use_docker" in inspect.signature(task.smoke_test).parameters:
                    smoke_kwargs["use_docker"] = False
                    smoke_kwargs["docker_image"] = ""
                task.smoke_test(output / "solution.py", sample, **smoke_kwargs)
            except CandidateError as exc:
                smoke_error = str(exc)
            task.verify_integrity()
        smoke_tag = "smoke=ok" if smoke_error is None else "smoke=FAIL"
        emit(
            store.root,
            f"J{job_id} I{route.island} {route.tier} proposed in {propose_s:.1f}s "
            f"(tok={metadata.input_tokens}/{metadata.output_tokens}{check_tag} {smoke_tag})",
        )
        solution = (output / "solution.py").relative_to(store.root).as_posix()
        with changed:
            store.enqueue(job_id, asdict(route), solution, hypothesis, asdict(metadata), smoke_error)
            changed.notify_all()
