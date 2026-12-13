from __future__ import annotations

import argparse
import fcntl
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Condition, Event, Lock

from autoresearch.agent_adapter import AgentAdapter, PiAgentAdapter
from autoresearch.config import (
    AblationConfig,
    Config,
    ROOT,
    build_config,
)
from autoresearch.db import Store
from autoresearch.evaluator import consume
from autoresearch.log import emit
from autoresearch.manifest import MANIFEST_VERSION, input_hashes, read_manifest, validate_extension
from autoresearch.planner import run_planning
from autoresearch.router import objective
from autoresearch.sampler import produce
from autoresearch.task import load_task


def run_campaign(config: Config, run: Path, *, adapter: AgentAdapter | None = None,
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
        if adapter is None:
            adapter = PiAgentAdapter()
            adapter.validate_endpoint(config.models.flash)
            if config.uses_pro_model:
                adapter.validate_endpoint(config.models.pro)
        frozen_config = json.loads(json.dumps(asdict(config)))
        frozen = {"version": MANIFEST_VERSION, **task.metadata(), "config": frozen_config,
                  "task_hashes": task.hashes, "prepared_hashes": input_hashes(prepared),
                  "sample_hashes": input_hashes(sample)}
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
            pro_id = config.models.pro.model_id if config.models.pro is not None else "none"
            planning_tag = f"on({config.planner_tier})" if config.ablation.enable_planning else "off"
            emit(
                run,
                f"START exp={run.name} task={task.name} planning={planning_tag} "
                f"pro_coding={'on' if config.search.pro_coding else 'off'} "
                f"islands={config.search.islands} agents={config.search.num_agents} "
                f"evaluators={config.search.num_evaluators} evals={config.search.max_evaluations} "
                f"flash={config.models.flash.model_id} pro={pro_id}",
            )
            baseline = store.baseline()
            if baseline is None:
                emit(run, "BASELINE evaluating...")
                target = run / "baseline"
                target.mkdir(exist_ok=True)
                task.verify_integrity()
                shutil.copyfile(task.baseline_solution_path, target / "solution.py")
                result = task.evaluate(target / "solution.py", data, target, timeout_s=execution.timeout_s)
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
            baseline_stats = json.loads((run / baseline["diagnostics_path"]).read_text())
            baseline_fold0 = float(baseline_stats["fold_metrics"][0])
            if config.ablation.enable_planning and store.completed() == 0 and store.latest_plan(ok_only=True) is None:
                run_planning(store, config, adapter, task, trigger="initial")
            changed, stop, plan_lock = Condition(), Event(), Lock()

            def worker(action, *args, **kwargs):
                try:
                    action(*args, changed, stop, **kwargs)
                except BaseException:
                    with changed:
                        stop.set()
                        changed.notify_all()
                    raise

            search = config.search
            with ThreadPoolExecutor(max_workers=search.num_agents + search.num_evaluators) as pool:
                futures = [pool.submit(worker, produce, store, config, adapter, task, data, plan_lock=plan_lock)
                           for _ in range(search.num_agents)]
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a frozen AutoResearch campaign")
    required = parser.add_argument_group("required campaign arguments")
    required.add_argument("--task", required=True, help="Task name (loads configs/tasks/<task>.yaml)")
    required.add_argument("--exp-id", required=True, help="Experiment directory name under runs/<exp-id>")
    required.add_argument("--flash-model", "--model", dest="flash_model", required=True,
                          help="Primary/Flash model profile name in configs/models/ or YAML path "
                               "(omit --pro-model for single-model / Pro-only runs)")
    required.add_argument("--islands", required=True, type=int, help="Number of evolutionary islands")
    required.add_argument("--agents", required=True, type=int, help="Concurrent agent proposal workers")
    required.add_argument("--evaluators", required=True, type=int, help="Concurrent evaluation workers")

    parser.add_argument("--max-evaluations", type=int, default=20,
                        help="Total evaluation budget (default: 20)")
    parser.add_argument("--pro-model", default=None,
                        help="Pro model profile name in configs/models/ or YAML path "
                             "(used for planning/advisor when enabled, and structural coding with --pro-coding)")
    parser.add_argument("--pro-coding", action="store_true",
                        help="Escalate cold-start, reset, crossover, and stagnation code edits to the Pro model "
                             "(requires --pro-model)")
    parser.add_argument("--reset-every", type=int, default=25,
                        help="Reset the weakest island every N completed evaluations (0 disables; default: 25)")
    parser.add_argument("--max-island-lead", type=int, default=2,
                        help="Maximum job count lead any island may open over the slowest island (0 disables; default: 2)")
    parser.add_argument("--timeout-s", type=int, default=None,
                        help="Override task YAML per-candidate evaluation timeout in seconds")
    parser.add_argument("--pro-effort", default=None, help="Override Pro model reasoning_effort")
    parser.add_argument("--flash-effort", default=None, help="Override Flash model reasoning_effort")
    parser.add_argument("--extend", action="store_true",
                        help="Extend an existing campaign's max_evaluations, agents, or evaluators")

    ablation = parser.add_argument_group("ablation switches")
    ablation.add_argument("--no-memory", action="store_true",
                          help="Disable experiment memory, sibling visibility, and archive hypotheses")
    ablation.add_argument("--no-feedback", action="store_true",
                          help="Disable evaluation diagnostics and archive metrics")
    ablation.add_argument("--no-planning", action="store_true",
                          help="Disable initial/replanning advisor, stagnation guidance, and complementary crossover")
    return parser


def config_from_args(args: argparse.Namespace, *, env_path: Path = ROOT / ".env") -> Config:
    return build_config(
        task=args.task,
        flash_model=args.flash_model,
        pro_model=args.pro_model,
        pro_coding=args.pro_coding,
        islands=args.islands,
        num_agents=args.agents,
        num_evaluators=args.evaluators,
        max_evaluations=args.max_evaluations,
        reset_every=args.reset_every,
        max_island_lead=args.max_island_lead,
        timeout_s=args.timeout_s,
        flash_effort=args.flash_effort,
        pro_effort=args.pro_effort,
        ablation=AblationConfig(
            enable_memory=not args.no_memory,
            enable_feedback=not args.no_feedback,
            enable_planning=not args.no_planning,
        ),
        env_path=env_path,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.exp_id):
        parser.error("--exp-id must be a single directory name")
    try:
        config = config_from_args(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    run = Path("runs") / args.exp_id
    summary = run_campaign(config, run, extend=args.extend)
    print(json.dumps({"run": str(run), **summary}, indent=2))


if __name__ == "__main__":
    main()
