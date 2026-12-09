"""Evaluate a finished campaign winner and export a Kaggle submission."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

from autoresearch.db import Store
from autoresearch.main import input_hashes
from harness.evaluate import rmsle, run_candidate, verify_harness_integrity
from harness.prepare_data import elapsed_time, read_trips


def final_test(run: Path, raw_dir: Path, private_dir: Path) -> dict:
    with (run / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((run / "manifest.json").read_text())
        config = manifest["config"]
        execution = config["execution"]
        verify_harness_integrity(manifest["harness_hashes"])
        store = Store(run / "state.db")
        if store.completed() != config["search"]["max_evaluations"]:
            raise ValueError("Finish the campaign before running the final test")
        winner = store.winner()
        prepared = Path(execution["prepared_dir"])
        if input_hashes(prepared) != manifest["prepared_hashes"]:
            raise ValueError("Prepared inputs differ from the campaign manifest")
        train = pd.read_pickle(prepared / "train.pkl")
        targets = None
        synthetic = json.loads((prepared / "metadata.json").read_text())["synthetic"]
        if private_dir.exists():
            test = pd.read_pickle(private_dir / "test.pkl")
            targets = np.load(private_dir / "targets.npy", allow_pickle=False)
            source = "private_test"
        elif synthetic:
            raise FileNotFoundError("Synthetic campaign requires the prepared private_test holdout")
        else:
            test = read_trips(raw_dir / "test.csv")
            if len(test) != 320:
                raise ValueError(f"Official test.csv must contain 320 rows, received {len(test)}")
            source = "kaggle"
        if len(test) == 0 or not test["TRIP_ID"].is_unique or test["TRIP_ID"].isna().any():
            raise ValueError("Final test requires non-empty, unique trip IDs")
        if test["TRIP_ID"].isin(train["TRIP_ID"]).any():
            raise ValueError("Final test contains training trip IDs")
        output = run / "final_eval"
        _, estimates, rss = run_candidate(
            run / winner["solution_path"], train, test.iloc[:1], test,
            timeout_s=execution["timeout_s"], use_docker=execution["use_docker"],
            docker_image=execution["docker_image"], scratch_dir=output,
        )
        violations = int((estimates < elapsed_time(test)).sum())
        if violations:
            raise ValueError(f"Final estimates violate elapsed time for {violations} trips")
        results = {"program_id": winner["id"], "source": source, "rows": len(test), "peak_rss_kib": rss}
        if targets is not None:
            results["rmsle"] = rmsle(targets, estimates)
        submission = pd.DataFrame({"TRIP_ID": test["TRIP_ID"].to_numpy(), "TRAVEL_TIME": estimates})
        submission.to_csv(output / ".submission.tmp", index=False)
        (output / ".submission.tmp").replace(output / "submission.csv")
        (output / "metrics.json").write_text(json.dumps(results, indent=2))
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--private-dir", type=Path, default=Path("private_test"))
    args = parser.parse_args()
    print(json.dumps(final_test(args.run, args.raw_dir, args.private_dir), indent=2))


if __name__ == "__main__":
    main()
