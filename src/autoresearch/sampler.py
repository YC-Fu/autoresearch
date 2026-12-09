from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from threading import Condition, Event

import numpy as np
import pandas as pd

from autoresearch.agent_adapter import AgentAdapter
from autoresearch.config import Config
from autoresearch.db import Store
from autoresearch.router import choose_route
from autoresearch.sandbox import capture_sandbox, create_sandbox
from harness.evaluate import CandidateError, run_candidate, verify_harness_integrity


def produce(store: Store, config: Config, adapter: AgentAdapter, targets: np.ndarray,
            harness_hashes: dict[str, str], changed: Condition, stop: Event) -> None:
    search, execution = config.search, config.execution
    sample = Path(execution.sample_dir)
    while True:
        with changed:
            if stop.is_set():
                return
            state, job_id = store.reserve(search.max_evaluations, search.max_pending_jobs)
            if state == "exhausted":
                return
            if state == "full":
                changed.wait()
                continue
        route, parent_path, brief = choose_route(store, job_id, search, config.ablation, targets)
        parent = store.root / parent_path
        output = store.root / "proposals" / str(job_id)
        with tempfile.TemporaryDirectory(prefix="round-", dir=store.root / "scratch") as directory:
            sandbox = Path(directory) / "sandbox"
            frozen = create_sandbox(sandbox, parent, brief, sample)
            model = getattr(config.models, route.tier)
            metadata = adapter.propose(sandbox, model, round_id=job_id)
            hypothesis = capture_sandbox(sandbox, parent, frozen, output)
            verify_harness_integrity(harness_hashes)
            smoke_error = None
            try:
                run_candidate(
                    output / "solution.py", pd.read_pickle(sample / "train.pkl"),
                    pd.read_pickle(sample / "val.pkl"), None, timeout_s=execution.smoke_timeout_s,
                    use_docker=execution.use_docker, docker_image=execution.docker_image,
                    scratch_dir=Path(directory),
                )
            except CandidateError as exc:
                smoke_error = str(exc)
        solution = (output / "solution.py").relative_to(store.root).as_posix()
        with changed:
            store.enqueue(job_id, asdict(route), solution, hypothesis, asdict(metadata), smoke_error)
            changed.notify_all()
