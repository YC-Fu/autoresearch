"""Run one Prudential candidate in an isolated subprocess with staged inputs."""

from __future__ import annotations

import importlib.util
import os
import resource
from pathlib import Path

import numpy as np
import pandas as pd


_CLASS_VALUES = np.arange(1.0, 9.0, dtype=np.float64)


def validate_predictions(values: np.ndarray, length: int) -> np.ndarray:
    if not isinstance(values, np.ndarray) or values.shape != (length,) or values.dtype.kind not in "fiu":
        raise ValueError(f"Expected a one-dimensional numeric NumPy array of length {length}")
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")
    return values.astype(np.float64)


def normalize_predictions(values: object, length: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate 1D scores or 2D probability outputs ((N, 8) class probs or (N, 7) ordinal P(Y > k))."""
    if not isinstance(values, np.ndarray) or values.dtype.kind not in "fiu":
        raise ValueError(f"Expected a numeric NumPy array for {length} rows")
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")
    if values.ndim == 1:
        if values.shape != (length,):
            raise ValueError(f"Expected shape ({length},), got {values.shape}")
        return values.astype(np.float64), None
    if values.ndim == 2 and values.shape[0] == length and values.shape[1] in (7, 8):
        proba = values.astype(np.float64)
        if float(proba.min()) < -1e-4 or float(proba.max()) > 1.0 + 1e-4:
            raise ValueError("2D probability outputs must lie in [0, 1]")
        proba = np.clip(proba, 0.0, 1.0)
        if proba.shape[1] == 8:
            row_sums = proba.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 1e-8):
                raise ValueError("2D (N, 8) class probabilities must have positive row sums")
            proba = proba / row_sums
            expected = proba @ _CLASS_VALUES
            return expected.astype(np.float64), proba
        # (N, 7) ordinal cumulative probabilities P(Y > k) for k = 1..7 -> E[Y] = 1 + sum_k P(Y > k)
        expected = 1.0 + proba.sum(axis=1)
        return expected.astype(np.float64), proba
    raise ValueError(
        f"Expected shape ({length},), ({length}, 7), or ({length}, 8); got {values.shape}"
    )


def _raise_oom_score() -> None:
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass


def main() -> None:
    _raise_oom_score()
    directory = Path.cwd()
    spec = importlib.util.spec_from_file_location("candidate", directory / "solution.py")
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
    val_preds, val_proba = normalize_predictions(val_preds_raw, len(val))
    np.save(directory / "val_preds.npy", val_preds, allow_pickle=False)
    if val_proba is not None:
        np.save(directory / "val_proba.npy", val_proba, allow_pickle=False)
    if test is None:
        if test_preds_raw is not None:
            raise ValueError("test_preds must be None when test_df is None")
    else:
        test_preds, test_proba = normalize_predictions(test_preds_raw, len(test))
        np.save(directory / "test_preds.npy", test_preds, allow_pickle=False)
        if test_proba is not None:
            np.save(directory / "test_proba.npy", test_proba, allow_pickle=False)
    (directory / "peak_rss.txt").write_text(str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main()
