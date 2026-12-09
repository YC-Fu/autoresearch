"""Score the private holdout or export the official competition submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import rmsle, run_candidate
from .prepare_data import elapsed_time, read_trips


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, use_docker: bool, docker_image: str) -> dict:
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
    _, estimates, rss = run_candidate(
        solution, train, test.iloc[:1], test, timeout_s=timeout_s, use_docker=use_docker,
        docker_image=docker_image, scratch_dir=output,
    )
    violations = int((estimates < elapsed_time(test)).sum())
    if violations:
        raise ValueError(f"Final estimates violate elapsed time for {violations} trips")
    results = {"source": source, "rows": len(test), "peak_rss_kib": rss}
    if targets is not None:
        results["primary_metric"] = rmsle(targets, estimates)
    submission = pd.DataFrame({"TRIP_ID": test["TRIP_ID"].to_numpy(), "TRAVEL_TIME": estimates})
    submission.to_csv(output / ".submission.tmp", index=False)
    (output / ".submission.tmp").replace(output / "submission.csv")
    return results
