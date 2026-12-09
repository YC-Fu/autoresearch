"""Evaluate the winner of a finished campaign using the task's final test."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

from autoresearch.db import Store
from autoresearch.manifest import input_hashes, read_manifest
from autoresearch.task import load_task


def final_test(run: Path, raw_dir: Path, private_dir: Path) -> dict:
    with (run / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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
        if store.completed() != config["search"]["max_evaluations"]:
            raise ValueError("Finish the campaign before running the final test")
        winner = store.winner()
        prepared = Path(execution["prepared_dir"])
        if input_hashes(prepared) != manifest["prepared_hashes"]:
            raise ValueError("Prepared inputs differ from the campaign manifest")
        output = run / "final_eval"
        output.mkdir(exist_ok=True)
        result = task.final_test(run / winner["solution_path"], prepared, output, raw_dir=raw_dir,
                                 private_dir=private_dir, timeout_s=execution["timeout_s"],
                                 use_docker=execution["use_docker"], docker_image=execution["docker_image"])
        task.verify_integrity()
        report = {**result, **metadata, "program_id": winner["id"]}
        (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--private-dir", type=Path, default=Path("private_test"))
    args = parser.parse_args()
    print(json.dumps(final_test(args.run, args.raw_dir, args.private_dir), indent=2))


if __name__ == "__main__":
    main()
