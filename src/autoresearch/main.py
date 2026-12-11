from __future__ import annotations

import argparse
import fcntl
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from threading import Condition, Event

from autoresearch.agent_adapter import MockAgentAdapter, PiAgentAdapter
from autoresearch.config import Config, ROOT, ROUTING_MODES, load_config
from autoresearch.db import Store
from autoresearch.evaluator import consume
from autoresearch.log import emit
from autoresearch.manifest import MANIFEST_VERSION, input_hashes, read_manifest, validate_extension
from autoresearch.router import effective_routing_mode, objective, uses_strong_model
from autoresearch.sampler import produce
from autoresearch.task import load_task


def run_campaign(config: Config, run: Path, *, crash_rounds: tuple[int, ...] = (),
                 extend: bool = False) -> dict:
    execution = config.execution
    prepared = Path(execution.prepared_dir)
    sample = Path(execution.sample_dir)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = run / "manifest.json"
        manifest = read_manifest(run) if manifest_path.exists() else None
        if manifest is not None and manifest["task"] != config.task:
            raise ValueError("Campaign task differs from the frozen manifest")
        task = load_task(config.task, expected_hashes=None if manifest is None else manifest["task_hashes"])
        if execution.adapter == "pi":
            adapter = PiAgentAdapter()
            adapter.validate_endpoint(config.models.fast)
            if uses_strong_model(config.search, config.ablation):
                adapter.validate_endpoint(config.models.strong)
        else:
            if task.mock_proposal is None:
                raise ValueError(f"Task {task.name!r} requires mock_proposal to use the mock adapter")
            adapter = MockAgentAdapter(task.mock_proposal, crash_rounds)
        frozen_config = json.loads(json.dumps(asdict(config)))
        frozen = {"version": MANIFEST_VERSION, **task.metadata(), "config": frozen_config,
                  "task_hashes": task.hashes, "prepared_hashes": input_hashes(prepared),
                  "sample_hashes": input_hashes(sample), "mock_crash_rounds": list(crash_rounds)}
        if manifest is None:
            temporary = run / ".manifest.tmp"
            temporary.write_text(json.dumps(frozen, indent=2))
            temporary.replace(manifest_path)
        else:
            frozen_without_config = {key: value for key, value in frozen.items() if key != "config"}
            manifest_without_config = {key: value for key, value in manifest.items()
                                       if key not in {"config", "config_history"}}
            if manifest_without_config != frozen_without_config:
                raise ValueError("Campaign configuration, metric or prepared inputs differ from the frozen manifest")
            if extend:
                validate_extension(manifest["config"], frozen["config"])
                if manifest["config"] != frozen["config"]:
                    history = list(manifest.get("config_history", []))
                    history.append({"reason": "extend", "config": manifest["config"]})
                    manifest = {**manifest, "config": frozen["config"], "config_history": history}
                    temporary = run / ".manifest.tmp"
                    temporary.write_text(json.dumps(manifest, indent=2))
                    temporary.replace(manifest_path)
            elif manifest["config"] != frozen["config"]:
                raise ValueError("Campaign configuration, metric or prepared inputs differ from the frozen manifest")
        store = Store(run / "state.db")
        store.initialize(**task.metadata())
        store.recover()
        scratch = run / "scratch"
        if scratch.exists():
            shutil.rmtree(scratch)
        scratch.mkdir()
        data = task.load_validation(prepared)
        try:
            mode = effective_routing_mode(config.search, config.ablation)
            emit(
                run,
                f"START exp={run.name} task={task.name} adapter={execution.adapter} routing={mode} "
                f"islands={config.search.islands} evals={config.search.max_evaluations} "
                f"fast={config.models.fast.model_id} strong={config.models.strong.model_id}",
            )
            baseline = store.baseline()
            if baseline is None:
                emit(run, "BASELINE evaluating...")
                target = run / "baseline"
                target.mkdir(exist_ok=True)
                task.verify_integrity()
                shutil.copyfile(task.baseline_solution_path, target / "solution.py")
                result = task.evaluate(target / "solution.py", data, target, timeout_s=execution.timeout_s,
                                       use_docker=execution.use_docker, docker_image=execution.docker_image)
                task.verify_integrity()
                if result["status"] != "evaluated":
                    raise ValueError(f"Baseline must complete all folds, received {result['status']!r}")
                store.register_baseline(result, objective(result, config.search, task.direction), config.search.islands)
                baseline = store.baseline()
                emit(
                    run,
                    f"BASELINE done {task.metric_name}={baseline['primary_metric']:.5f} "
                    f"std={baseline['fold_std']:.4f} ({result.get('duration_s', 0.0):.1f}s)",
                )
            baseline_fold0 = None
            if config.ablation.enable_cascade:
                baseline_stats = json.loads((run / baseline["diagnostics_path"]).read_text())
                baseline_fold0 = float(baseline_stats["fold_metrics"][0])
            changed, stop = Condition(), Event()

            def worker(action, *args):
                try:
                    action(*args, changed, stop)
                except BaseException:
                    with changed:
                        stop.set()
                        changed.notify_all()
                    raise

            search = config.search
            with ThreadPoolExecutor(max_workers=search.num_samplers + search.num_evaluators) as pool:
                futures = [pool.submit(worker, produce, store, config, adapter, task, data)
                           for _ in range(search.num_samplers)]
                futures.extend(pool.submit(worker, consume, store, config, task, data, baseline_fold0)
                               for _ in range(search.num_evaluators))
                try:
                    for future in futures:
                        future.result()
                finally:
                    with changed:
                        stop.set()
                        changed.notify_all()
        finally:
            if hasattr(data, "close"):
                data.close()
        completed = store.completed()
        if completed != search.max_evaluations:
            raise RuntimeError(f"Campaign stopped after {completed} of {search.max_evaluations} attempted evaluations")
        winner = store.winner()
        summary = {**task.metadata(), "baseline_metric": baseline["primary_metric"],
                   "winner_metric": winner["primary_metric"],
                   "winner_id": winner["id"], "completed": completed}
        (run / "summary.json").write_text(json.dumps(summary, indent=2))
        emit(
            run,
            f"DONE exp={run.name} completed={completed} baseline={summary['baseline_metric']:.5f} "
            f"winner=P{summary['winner_id']} ({summary['winner_metric']:.5f})",
        )
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a frozen model search campaign")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--exp-id", default="demo")
    parser.add_argument("--adapter", choices=("mock", "pi"))
    parser.add_argument("--prepared-dir")
    parser.add_argument("--sample-dir")
    parser.add_argument("--runs-dir")
    parser.add_argument("--max-evaluations", type=int)
    parser.add_argument("--routing-mode", choices=ROUTING_MODES)
    parser.add_argument("--extend", action="store_true",
                        help="Extend an existing campaign's evaluation budget and worker counts")
    parser.add_argument("--mock-crash-round", action="append", type=int, default=[])
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.exp_id):
        parser.error("--exp-id must be a single directory name")
    config = load_config(args.config)
    overrides = {key: getattr(args, key) for key in ("adapter", "prepared_dir", "sample_dir", "runs_dir")
                 if getattr(args, key) is not None}
    config = replace(config, execution=replace(config.execution, **overrides))
    search_overrides = {}
    if args.max_evaluations is not None:
        search_overrides["max_evaluations"] = args.max_evaluations
    if args.routing_mode is not None:
        search_overrides["routing_mode"] = args.routing_mode
    if search_overrides:
        config = replace(config, search=replace(config.search, **search_overrides))
    if any(round_id < 1 for round_id in args.mock_crash_round) or (args.mock_crash_round and config.execution.adapter != "mock"):
        parser.error("--mock-crash-round requires positive round IDs and the mock adapter")
    run = Path(config.execution.runs_dir) / args.exp_id
    summary = run_campaign(config, run, crash_rounds=tuple(args.mock_crash_round), extend=args.extend)
    print(json.dumps({"run": str(run), **summary}, indent=2))


if __name__ == "__main__":
    main()
