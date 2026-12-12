#!/usr/bin/env python3
"""Bounded sandbox check for prudential_life: contract, hypothesis.json, and internal dev QWK."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path


for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data_sample"
SOLUTION = ROOT / "workspace" / "solution.py"
HYPOTHESIS = ROOT / "workspace" / "hypothesis.json"
HYPOTHESIS_FIELDS = {"hypothesis", "last_round_diagnosis", "axis", "expected_slice_impact"}
CONTRACT_TIMEOUT_S = int(os.environ.get("SMOKE_TIMEOUT_S", "45"))
DEV_TIMEOUT_S = int(os.environ.get("DEV_TIMEOUT_S", "60"))
KEYWORD_COLUMNS = [f"Medical_Keyword_{i}" for i in range(1, 49)]


class CheckTimeout(Exception):
    """The candidate exceeded the bounded check budget."""


def _alarm(_signum, _frame) -> None:
    raise CheckTimeout("check exceeded timeout")


def _run_timed(timeout_s: int, fn, *args):
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    started = time.monotonic()
    try:
        result = fn(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return result, time.monotonic() - started


def validate(name: str, values: object, length: int) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise AssertionError(f"{name} must be a NumPy array, got {type(values).__name__}")
    if values.shape != (length,):
        raise AssertionError(f"{name} must have shape ({length},), got {values.shape}")
    if values.dtype.kind not in "fiu":
        raise AssertionError(f"{name} must be numeric, got dtype {values.dtype}")
    if not np.isfinite(values).all():
        raise AssertionError(f"{name} contains NaN or infinity")
    return values.astype(np.float64)


def _discretize(preds: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(preds), 1, 8).astype(np.int64)


def _qwk(targets: np.ndarray, preds: np.ndarray) -> float:
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = _discretize(preds)
    if np.unique(y_true).size < 2 and np.unique(y_pred).size < 2:
        return 1.0 if y_true[0] == y_pred[0] else 0.0
    score = float(cohen_kappa_score(y_true, y_pred, labels=list(range(1, 9)), weights="quadratic"))
    return 0.0 if not np.isfinite(score) else score


def _check_hypothesis() -> None:
    if not HYPOTHESIS.is_file():
        raise AssertionError(
            "workspace/hypothesis.json is missing; write it with four non-empty string fields: "
            + ", ".join(sorted(HYPOTHESIS_FIELDS))
        )
    data = json.loads(HYPOTHESIS.read_text())
    if (not isinstance(data, dict) or set(data.keys()) != HYPOTHESIS_FIELDS
            or any(not isinstance(v, str) or not v.strip() for v in data.values())):
        raise AssertionError(
            "workspace/hypothesis.json must be a JSON object with exactly four non-empty string fields: "
            + ", ".join(sorted(HYPOTHESIS_FIELDS))
        )


def _print_dev_slices(val: pd.DataFrame, targets: np.ndarray, preds: np.ndarray) -> None:
    bmi = val["BMI"].to_numpy(dtype=np.float64)
    kw_count = val[KEYWORD_COLUMNS].to_numpy(dtype=np.int64).sum(axis=1)
    na_count = val.isna().sum(axis=1).to_numpy(dtype=np.int64)
    slices = {
        "BMI": {
            "<0.38": bmi < 0.38,
            "0.38-0.46": (bmi >= 0.38) & (bmi < 0.46),
            "0.46-0.56": (bmi >= 0.46) & (bmi < 0.56),
            ">=0.56": bmi >= 0.56,
        },
        "medical_keywords": {
            "0": kw_count == 0,
            "1-2": (kw_count >= 1) & (kw_count <= 2),
            "3-5": (kw_count >= 3) & (kw_count <= 5),
            ">5": kw_count > 5,
        },
        "missing_fields": {
            "<=5": na_count <= 5,
            "6": na_count == 6,
            "7": na_count == 7,
            ">=8": na_count >= 8,
        },
    }
    for group, masks in slices.items():
        parts = []
        for label, mask in masks.items():
            if mask.any():
                parts.append(f"{label}(n={int(mask.sum())}):{_qwk(targets[mask], preds[mask]):.4f}")
        print(f"  dev {group}: " + ", ".join(parts))
    disc = _discretize(preds)
    dist = [f"{c}:{int((targets == c).sum())}->{int((disc == c).sum())}" for c in range(1, 9)]
    print("  dev Response true->pred: " + ", ".join(dist))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only", action="store_true",
                        help="Skip hypothesis.json validation")
    args = parser.parse_args()

    if not SOLUTION.is_file():
        print(f"missing {SOLUTION}", file=sys.stderr)
        return 2
    train = pd.read_pickle(SAMPLE / "train.pkl")
    val = pd.read_pickle(SAMPLE / "val.pkl")
    spec = importlib.util.spec_from_file_location("candidate_solution", SOLUTION)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot import {SOLUTION}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    (val_preds, test_preds), elapsed = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, val)
    val_preds = validate("val_preds", val_preds, len(val))
    test_preds = validate("test_preds", test_preds, len(val))

    (val_preds_none, none_out), _ = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, None)
    validate("val_preds(test_df=None)", val_preds_none, len(val))
    if none_out is not None:
        raise AssertionError("test_preds must be None when test_df is None")

    print(f"OK contract: {len(train)} train rows, {len(val)} val/test rows in {elapsed:.2f}s")
    print(f"  sample preds min/med/max/std = "
          f"{val_preds.min():.2f}/{np.median(val_preds):.2f}/{val_preds.max():.2f}/{val_preds.std():.2f}")
    if len(val) > 1 and val_preds.std() < 1e-6:
        print("WARNING: sample predictions are constant (near-zero variance)")
    if val_preds.min() < 0.0 or val_preds.max() > 9.0:
        print("WARNING: sample predictions fall well outside [1, 8]; evaluator clips to [1, 8]")

    dev_train_path = SAMPLE / "dev_train.pkl"
    dev_val_path = SAMPLE / "dev_val.pkl"
    dev_targets_path = SAMPLE / "dev_targets.npy"
    if dev_train_path.is_file() and dev_val_path.is_file() and dev_targets_path.is_file():
        dev_train = pd.read_pickle(dev_train_path)
        dev_val = pd.read_pickle(dev_val_path)
        dev_targets = np.load(dev_targets_path, allow_pickle=False)
        (dev_preds, dev_none), dev_elapsed = _run_timed(DEV_TIMEOUT_S, module.fit_and_predict, dev_train, dev_val, None)
        dev_preds = validate("dev_preds", dev_preds, len(dev_val))
        if dev_none is not None:
            raise AssertionError("dev test_preds must be None when test_df is None")
        dev_score = _qwk(dev_targets, dev_preds)
        dev_rmse = float(np.sqrt(np.mean((np.clip(dev_preds, 1.0, 8.0) - dev_targets) ** 2)))
        print(f"OK dev_eval: QWK={dev_score:.5f}, RMSE={dev_rmse:.4f} on {len(dev_train)} train / {len(dev_val)} dev rows "
              f"in {dev_elapsed:.2f}s")
        _print_dev_slices(dev_val, dev_targets, dev_preds)
        if dev_preds.std() < 1e-6:
            print("WARNING: dev predictions are constant; check feature encoding and target mapping")
        if dev_elapsed > 25.0:
            print("WARNING: dev_eval exceeded 25s on a 4k-row subset; full 5-fold training may time out")
        print("NOTE: dev_eval is a small 4k/1k local sanity slice; the engine runs authoritative 5-fold CV.")

    if not args.code_only:
        _check_hypothesis()
        print("OK hypothesis: workspace/hypothesis.json valid")

    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except CheckTimeout as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        exit_code = 3
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    raise SystemExit(exit_code)
