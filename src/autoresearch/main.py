from __future__ import annotations

import argparse
import fcntl
import inspect
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Condition, Event, Lock

from autoresearch.advisor import maybe_run_advisor
from autoresearch.agent_adapter import AgentAdapter, RoutingAgentAdapter, create_agent_adapter
from autoresearch.config import AblationConfig, Config, ROOT, SUPPORTED_PROVIDERS, build_config
from autoresearch.db import Store
from autoresearch.eda import generate_eda_report
from autoresearch.evaluator import consume
from autoresearch.log import emit
from autoresearch.manifest import MANIFEST_VERSION, input_hashes, read_manifest, validate_extension
from autoresearch.metrics import objective
from autoresearch.sampler import produce
from autoresearch.task import load_task


def run_campaign(
    config: Config,
    run: Path,
    *,
    adapter: AgentAdapter | None = None,
    extend: bool = False,
) -> dict:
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
            if config.uses_advisor_model and config.models.advisor.provider != config.models.main.provider:
                adapter = RoutingAgentAdapter()
            else:
                adapter = create_agent_adapter(config.models.main)
            adapter.validate_endpoint(config.models.main)
            if config.uses_advisor_model:
                adapter.validate_endpoint(config.models.advisor)
        frozen_config = json.loads(json.dumps(asdict(config)))
        frozen = {
            "version": MANIFEST_VERSION,
            **task.metadata(),
            "config": frozen_config,
            "task_hashes": task.hashes,
            "prepared_hashes": input_hashes(prepared),
            "sample_hashes": input_hashes(sample),
        }
        if manifest is None:
            temporary = run / ".manifest.tmp"
            temporary.write_text(json.dumps(frozen, indent=2))
            temporary.replace(manifest_path)
        else:
            frozen_without_config = {key: value for key, value in frozen.items() if key != "config"}
            manifest_without_config = {
                key: value for key, value in manifest.items() if key not in {"config", "config_history"}
            }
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
            advisor_id = config.models.advisor.model_id if config.models.advisor is not None else "same"
            advisor_tag = f"on({config.advisor_tier},every={config.search.resolved_milestone_every})" if config.ablation.enable_planning else "off(autonomous)"
            emit(
                run,
                f"START exp={run.name} task={task.name} harness={config.models.main.provider} advisor={advisor_tag} "
                f"agents={config.search.num_agents} evaluators={config.search.num_evaluators} "
                f"eval_threads={config.resolved_evaluator_threads} sandbox_threads={execution.sandbox_threads} "
                f"evals={config.search.max_evaluations} model={config.models.main.model_id} advisor_model={advisor_id}",
            )
            baseline = store.baseline()
            if baseline is None:
                emit(run, "BASELINE evaluating...")
                target = run / "baseline"
                target.mkdir(exist_ok=True)
                task.verify_integrity()
                shutil.copyfile(task.baseline_solution_path, target / "solution.py")
                eval_kwargs: dict[str, object] = {"timeout_s": execution.timeout_s}
                eval_sig = inspect.signature(task.evaluate)
                if "num_threads" in eval_sig.parameters:
                    eval_kwargs["num_threads"] = config.resolved_evaluator_threads
                if "gpu_mem_fraction" in eval_sig.parameters:
                    eval_kwargs["gpu_mem_fraction"] = config.resolved_gpu_mem_fraction
                result = task.evaluate(target / "solution.py", data, target, **eval_kwargs)
                task.verify_integrity()
                if result["status"] != "evaluated":
                    raise ValueError(f"Baseline must complete all folds, received {result['status']!r}")
                store.register_baseline(result, objective(result, config.search, task.direction))
                baseline = store.baseline()
                emit(
                    run,
                    f"BASELINE done {task.metric_name}={baseline['primary_metric']:.5f} "
                    f"std={baseline['fold_std']:.4f} ({result.get('duration_s', 0.0):.1f}s)",
                )

            baseline_stats = json.loads((run / baseline["diagnostics_path"]).read_text(encoding="utf-8"))
            baseline_fold0 = float(baseline_stats["fold_metrics"][0])

            # Step 0: Fixed read-only initialization EDA (0 LLM calls, does not consume max_evaluations).
            eda_path = run / "eda_report.md"
            if not eda_path.is_file():
                emit(run, "EDA generating read-only eda_report.md (0 LLM calls)...")
                generate_eda_report(
                    task, data, baseline_stats, eda_path,
                    include_baseline_slices=config.ablation.enable_feedback,
                )
                emit(run, f"EDA ready ({eda_path.stat().st_size} bytes)")

            changed, stop, advisor_lock = Condition(), Event(), Lock()
            if not store.branches(active_only=True):
                maybe_run_advisor(store, config, adapter, task, data, advisor_lock)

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
                futures = [
                    pool.submit(worker, produce, store, config, adapter, task, data, advisor_lock=advisor_lock)
                    for _ in range(search.num_agents)
                ]
                futures.extend(
                    pool.submit(worker, consume, store, config, task, data, baseline_fold0)
                    for _ in range(search.num_evaluators)
                )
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
        summary = {
            **task.metadata(),
            "baseline_metric": baseline["primary_metric"],
            "winner_metric": winner["primary_metric"],
            "winner_id": winner["id"],
            "completed": completed,
        }
        (run / "summary.json").write_text(json.dumps(summary, indent=2))
        emit(
            run,
            f"DONE exp={run.name} completed={completed} baseline={summary['baseline_metric']:.5f} "
            f"winner=P{summary['winner_id']} ({summary['winner_metric']:.5f})",
        )
        return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a frozen AutoResearch v5 Agent-Native campaign")
    required = parser.add_argument_group("required campaign arguments")
    required.add_argument("--task", required=True, help="Task name (loads configs/tasks/<task>.yaml)")
    required.add_argument("--exp-id", required=True, help="Experiment directory name under runs/<exp-id>")
    required.add_argument("--model", required=True, help="Primary Research Agent model profile or YAML path")
    required.add_argument("--agents", required=True, type=int, help="Concurrent Research Agent workers")
    required.add_argument("--evaluators", required=True, type=int, help="Concurrent 5-fold CV evaluator workers")

    parser.add_argument("--max-evaluations", type=int, default=30, help="Total 5-fold evaluation budget (default: 30)")
    parser.add_argument("--advisor-model", default=None,
                        help="Optional separate model profile for the low-frequency Milestone Advisor (defaults to --model)")
    parser.add_argument("--effort", default=None, help="Override primary model reasoning_effort")
    parser.add_argument("--advisor-effort", default=None, help="Override Advisor model reasoning_effort")
    parser.add_argument("--service-tier", default=None,
                        help="Optional service tier passed to the agent harness (e.g. priority)")
    parser.add_argument("--harness", choices=sorted(SUPPORTED_PROVIDERS), default=None,
                        help="Agent harness/provider override (defaults to model YAML provider, i.e. pi)")
    parser.add_argument("--milestone-every", type=int, default=None,
                        help="Milestone Advisor cadence in completed evaluations (default: max(5, max_evaluations // 5))")
    parser.add_argument("--max-active-branches", type=int, default=None,
                        help="Maximum concurrent active heterogeneous branches (default: 4)")
    parser.add_argument("--timeout-s", type=int, default=None, help="Override per-candidate hard evaluation timeout (s)")
    parser.add_argument("--eval-threads", type=int, default=None, help="Override CPU thread quota per evaluator")
    parser.add_argument("--sandbox-threads", type=int, default=2, help="CPU thread quota for sandbox checks (default: 2)")
    parser.add_argument("--extend", action="store_true",
                        help="Extend an existing campaign's max_evaluations, agents, evaluators, or milestone_every")

    ablation = parser.add_argument_group("ablation switches")
    ablation.add_argument("--no-planning", action="store_true",
                          help="Disable Milestone Advisor (opening, milestone review, and confluence)")
    ablation.add_argument("--no-memory", action="store_true",
                          help="Hide branch ledgers (Validated Wins / Dead Ends) and Global Lessons")
    ablation.add_argument("--no-feedback", action="store_true",
                          help="Keep basic 5-fold total score only; suppress slices, overfit_gap, fold_std, OOF corr, ensemble weights, and Fold-0 check scores")
    return parser


def config_from_args(args: argparse.Namespace, *, env_path: Path = ROOT / ".env") -> Config:
    return build_config(
        task=args.task,
        model=args.model,
        advisor_model=args.advisor_model,
        num_agents=args.agents,
        num_evaluators=args.evaluators,
        max_evaluations=args.max_evaluations,
        timeout_s=args.timeout_s,
        effort=args.effort,
        advisor_effort=args.advisor_effort,
        service_tier=args.service_tier,
        harness=args.harness,
        milestone_every=args.milestone_every,
        max_active_branches=args.max_active_branches,
        evaluator_threads=args.eval_threads,
        sandbox_threads=args.sandbox_threads,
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
