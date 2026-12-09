from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Condition, Event

from autoresearch.agent_adapter import MockAgentAdapter, PiAgentAdapter
from autoresearch.config import Config, ROOT, load_config
from autoresearch.db import Store
from autoresearch.evaluator import consume
from autoresearch.router import objective
from autoresearch.sampler import produce
from harness.evaluate import HARNESS, ValidationData, compute_harness_hashes, evaluate, verify_harness_integrity


def input_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def run_campaign(config: Config, run: Path, *, crash_rounds: tuple[int, ...] = ()) -> dict:
    execution = config.execution
    prepared = Path(execution.prepared_dir)
    sample = Path(execution.sample_dir)
    if execution.adapter == "pi":
        adapter = PiAgentAdapter()
        adapter.validate_endpoint(config.models.fast)
        if config.ablation.strong_model_escalation:
            adapter.validate_endpoint(config.models.strong)
    else:
        adapter = MockAgentAdapter(crash_rounds)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = run / "manifest.json"
        frozen = {"version": 1, "config": asdict(config), "prepared_hashes": input_hashes(prepared),
                  "sample_hashes": input_hashes(sample), "mock_crash_rounds": list(crash_rounds)}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            harness_hashes = manifest.pop("harness_hashes")
            verify_harness_integrity(harness_hashes)
            if manifest != frozen:
                raise ValueError("Campaign configuration or prepared inputs differ from the frozen manifest")
        else:
            harness_hashes = compute_harness_hashes()
            temporary = run / ".manifest.tmp"
            temporary.write_text(json.dumps({**frozen, "harness_hashes": harness_hashes}, indent=2))
            temporary.replace(manifest_path)
        store = Store(run / "state.db")
        store.initialize()
        store.recover()
        scratch = run / "scratch"
        if scratch.exists():
            shutil.rmtree(scratch)
        scratch.mkdir()
        data = ValidationData(prepared)
        baseline = store.baseline()
        if baseline is None:
            target = run / "baseline"
            target.mkdir(exist_ok=True)
            shutil.copyfile(HARNESS / "baseline" / "solution.py", target / "solution.py")
            result = evaluate(target / "solution.py", data, target, harness_hashes,
                              timeout_s=execution.timeout_s, use_docker=execution.use_docker,
                              docker_image=execution.docker_image)
            store.register_baseline(result, objective(result, config.search), config.search.islands)
            baseline = store.baseline()
        baseline_stats = json.loads((run / baseline["diagnostics_path"]).read_text())
        threshold = None
        if config.ablation.enable_cascade:
            threshold = baseline_stats["fold_rmsle"][0] + config.search.stage1_margin
        changed, stop = Condition(), Event()

        def worker(task, *args):
            try:
                task(*args, changed, stop)
            except BaseException:
                with changed:
                    stop.set()
                    changed.notify_all()
                raise

        search = config.search
        targets = data.targets()
        with ThreadPoolExecutor(max_workers=search.num_samplers + search.num_evaluators) as pool:
            futures = [pool.submit(worker, produce, store, config, adapter, targets, harness_hashes)
                       for _ in range(search.num_samplers)]
            futures.extend(pool.submit(worker, consume, store, config, data, harness_hashes, threshold)
                           for _ in range(search.num_evaluators))
            try:
                for future in futures:
                    future.result()
            finally:
                with changed:
                    stop.set()
                    changed.notify_all()
        completed = store.completed()
        if completed != search.max_evaluations:
            raise RuntimeError(f"Campaign stopped after {completed} of {search.max_evaluations} attempted evaluations")
        winner = store.winner()
        summary = {"baseline_rmsle": baseline["val_rmsle"], "winner_rmsle": winner["val_rmsle"],
                   "winner_id": winner["id"], "completed": completed}
        (run / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a frozen taxi model search campaign")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--exp-id", default="demo")
    parser.add_argument("--adapter", choices=("mock", "pi"))
    parser.add_argument("--prepared-dir")
    parser.add_argument("--sample-dir")
    parser.add_argument("--runs-dir")
    parser.add_argument("--max-evaluations", type=int)
    parser.add_argument("--mock-crash-round", action="append", type=int, default=[])
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.exp_id):
        parser.error("--exp-id must be a single directory name")
    config = load_config(args.config)
    overrides = {key: getattr(args, key) for key in ("adapter", "prepared_dir", "sample_dir", "runs_dir")
                 if getattr(args, key) is not None}
    config = replace(config, execution=replace(config.execution, **overrides))
    if args.max_evaluations is not None:
        config = replace(config, search=replace(config.search, max_evaluations=args.max_evaluations))
    if any(round_id < 1 for round_id in args.mock_crash_round) or (args.mock_crash_round and config.execution.adapter != "mock"):
        parser.error("--mock-crash-round requires positive round IDs and the mock adapter")
    run = Path(config.execution.runs_dir) / args.exp_id
    summary = run_campaign(config, run, crash_rounds=tuple(args.mock_crash_round))
    print(json.dumps({"run": str(run), **summary}, indent=2))


if __name__ == "__main__":
    main()
