"""Run one Amazon Employee Access candidate in an isolated subprocess."""

from __future__ import annotations

import importlib.util
import os
import resource
from pathlib import Path

import numpy as np
import pandas as pd


def validate_predictions(values: object, length: int) -> np.ndarray:
    if not isinstance(values, np.ndarray) or values.shape != (length,) or values.dtype.kind not in "fiu":
        raise ValueError(f"Expected a one-dimensional numeric NumPy array of length {length}")
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")
    return values.astype(np.float64)


def _raise_oom_score() -> None:
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass


def main() -> None:
    _raise_oom_score()
    directory = Path.cwd()
    spec = importlib.util.spec_from_file_location("candidate", directory / "solution.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import candidate from {directory / 'solution.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    train_override = os.environ.get("AUTORESEARCH_TRAIN_PKL")
    train_file = Path(train_override) if train_override else (directory / "train.pkl")
    train = pd.read_pickle(train_file)
    val = pd.read_pickle(directory / "val.pkl")
    test_path = directory / "test.pkl"
    test = pd.read_pickle(test_path) if test_path.exists() else None
    result = module.fit_and_predict(train, val, test)
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError("fit_and_predict must return (val_preds, test_preds)")
    val_preds_raw, test_preds_raw = result
    val_preds = validate_predictions(val_preds_raw, len(val))
    np.save(directory / "val_preds.npy", val_preds, allow_pickle=False)
    if test is None:
        if test_preds_raw is not None:
            raise ValueError("test_preds must be None when test_df is None")
    else:
        test_preds = validate_predictions(test_preds_raw, len(test))
        np.save(directory / "test_preds.npy", test_preds, allow_pickle=False)
    (directory / "peak_rss.txt").write_text(str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main()
