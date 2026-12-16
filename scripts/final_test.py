"""Evaluate the winner or ensemble of a finished campaign using the task's final test."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import inspect
import json
from pathlib import Path

from autoresearch.config import (
    DEFAULT_ENSEMBLE_CORR_THRESHOLD,
    DEFAULT_ENSEMBLE_MAX_MEMBERS,
    DEFAULT_ENSEMBLE_MAX_POOL,
    DEFAULT_ENSEMBLE_MIN_WEIGHT,
    default_evaluator_threads,
)
from autoresearch.db import Store
from autoresearch.manifest import input_hashes, read_manifest
from autoresearch.task import load_task


def _resolve_final_test_threads(execution: dict) -> int:
    raw = execution.get("evaluator_threads")
    return int(raw) if raw is not None else default_evaluator_threads(1)


def _campaign_lock(run: Path, *, allow_incomplete: bool):
    if allow_incomplete:
        return nullcontext()

    class _Lock:
        def __enter__(self):
            self._file = (run / ".campaign.lock").open("a")
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self._file

        def __exit__(self, *args):
            self._file.close()

    return _Lock()


def final_test(run: Path, raw_dir: Path | None, private_dir: Path, *, ensemble: bool = False,
               allow_incomplete: bool = False) -> dict:
    with _campaign_lock(run, allow_incomplete=allow_incomplete):
        manifest = read_manifest(run)
        config = manifest["config"]
        execution = config["execution"]
        task = load_task(manifest["task"], expected_hashes=manifest["task_hashes"])
        metadata = task.metadata()
        store = Store(run / "state.db")
        if config["task"] != task.name or any(manifest[key] != value for key, value in metadata.items()):
            raise ValueError("Campaign manifest metadata differ from the frozen task contract")
        if store.metadata() != metadata:
            raise ValueError("Campaign database metadata differ from the frozen task contract")
        completed = store.completed()
        if not allow_incomplete and completed != config["search"]["max_evaluations"]:
            raise ValueError("Finish the campaign before running the final test")
        if allow_incomplete and completed == 0 and store.baseline() is None:
            raise ValueError("No evaluated program available for incomplete final test")
        prepared = Path(execution["prepared_dir"])
        resolved_raw_dir = raw_dir if raw_dir is not None else prepared.parent / "raw"
        if input_hashes(prepared) != manifest["prepared_hashes"]:
            raise ValueError("Prepared inputs differ from the campaign manifest")
        output = run / "final_eval"
        output.mkdir(exist_ok=True)
        num_threads = _resolve_final_test_threads(execution)
        if ensemble:
            if task.final_test_ensemble is None:
                raise ValueError(f"Task {task.name!r} does not implement final_test_ensemble")
            search_cfg = config.get("search", {})
            max_pool = int(search_cfg.get("ensemble_max_pool", DEFAULT_ENSEMBLE_MAX_POOL))
            corr_threshold = float(search_cfg.get("ensemble_corr_threshold", DEFAULT_ENSEMBLE_CORR_THRESHOLD))
            max_members = int(search_cfg.get("ensemble_max_members", DEFAULT_ENSEMBLE_MAX_MEMBERS))
            min_weight = float(search_cfg.get("ensemble_min_weight", DEFAULT_ENSEMBLE_MIN_WEIGHT))
            pool = store.archive_ensemble_pool(max_pool=max_pool, corr_threshold=corr_threshold)
            candidates = [
                {
                    "program_id": int(row["id"]),
                    "branch": row["branch"],
                    "solution_path": run / row["solution_path"],
                    "oof_path": run / row["oof_path"],
                    "oof_proba_path": (run / row["oof_proba_path"]) if row["oof_proba_path"] else None,
                    "primary_metric": float(row["primary_metric"]),
                }
                for row in pool
            ]
            sig_params = inspect.signature(task.final_test_ensemble).parameters
            extra_kwargs = {}
            if "num_threads" in sig_params:
                extra_kwargs["num_threads"] = num_threads
            if "max_members" in sig_params:
                extra_kwargs["max_members"] = max_members
            if "min_weight" in sig_params:
                extra_kwargs["min_weight"] = min_weight
            result = task.final_test_ensemble(
                candidates, prepared, output,
                raw_dir=resolved_raw_dir, private_dir=private_dir, timeout_s=execution["timeout_s"],
                **extra_kwargs,
            )
            task.verify_integrity()
            report = {**result, **metadata, "program_ids": [m["program_id"] for m in result["members"]]}
        else:
            winner = store.winner()
            sig_params = inspect.signature(task.final_test).parameters
            extra_kwargs = {}
            if winner["oof_path"] and "oof_path" in sig_params:
                extra_kwargs["oof_path"] = run / winner["oof_path"]
            if "num_threads" in sig_params:
                extra_kwargs["num_threads"] = num_threads
            result = task.final_test(
                run / winner["solution_path"], prepared, output,
                raw_dir=resolved_raw_dir, private_dir=private_dir, timeout_s=execution["timeout_s"],
                **extra_kwargs,
            )
            task.verify_integrity()
            report = {**result, **metadata, "program_id": winner["id"]}
        if allow_incomplete:
            report["completed_evaluations"] = completed
            report["target_evaluations"] = config["search"]["max_evaluations"]
        (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="Raw competition data directory (defaults to <prepared_dir>/../raw)")
    parser.add_argument("--private-dir", type=Path, default=Path("private_test"))
    parser.add_argument("--ensemble", action="store_true",
                        help="Blend or stack top archive branches using OOF nested-CV")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Export a live or partially finished campaign without waiting for max_evaluations")
    args = parser.parse_args()
    print(json.dumps(
        final_test(args.run, args.raw_dir, args.private_dir, ensemble=args.ensemble,
                   allow_incomplete=args.allow_incomplete),
        indent=2,
    ))


if __name__ == "__main__":
    main()
