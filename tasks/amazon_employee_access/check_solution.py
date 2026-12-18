#!/usr/bin/env python3
"""Bounded sandbox check for amazon_employee_access: contract, hypothesis.json, and dev fast screening."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path


_THREADS = os.environ.get("AUTORESEARCH_NUM_THREADS", "2")
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, _THREADS)
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data_sample"
SOLUTION = ROOT / "workspace" / "solution.py"
HYPOTHESIS = ROOT / "workspace" / "hypothesis.json"
PARENT_DEV_REF = ROOT / "parent_dev_ref.json"
REQUIRED_HYPOTHESIS_FIELDS = {"hypothesis", "rationale", "axis", "expected_slice_impact"}
ALLOWED_HYPOTHESIS_FIELDS = REQUIRED_HYPOTHESIS_FIELDS | {"changes"}
CONTRACT_TIMEOUT_S = int(os.environ.get("SMOKE_TIMEOUT_S", "45"))
DEV_TIMEOUT_S = int(os.environ.get("DEV_TIMEOUT_S", "90"))


class CheckTimeout(Exception):
    """The candidate exceeded the bounded check budget."""


def _alarm(_signum, _frame) -> None:
    raise CheckTimeout("check exceeded timeout")


@contextmanager
def _isolated_cwd():
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="check-cwd-") as work_dir:
        os.chdir(work_dir)
        try:
            yield Path(work_dir)
        finally:
            os.chdir(orig_cwd)


def _run_timed(timeout_s: int, fn, *args):
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    started = time.monotonic()
    try:
        with _isolated_cwd():
            result = fn(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return result, time.monotonic() - started


def validate(name: str, values: object, length: int) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise AssertionError(f"{name} must be a NumPy array, got {type(values).__name__}")
    if values.dtype.kind not in "fiu":
        raise AssertionError(f"{name} must be numeric, got dtype {values.dtype}")
    if values.ndim != 1 or values.shape != (length,):
        raise AssertionError(f"{name} must have shape ({length},), got {values.shape}")
    if not np.isfinite(values).all():
        raise AssertionError(f"{name} contains NaN or infinity")
    return values.astype(np.float64)


def _auc(targets: np.ndarray, preds: np.ndarray) -> float | None:
    y = np.asarray(targets, dtype=np.int64)
    if len(y) == 0 or np.unique(y).size < 2:
        return None
    return float(roc_auc_score(y, preds))


def _check_hypothesis() -> None:
    if not HYPOTHESIS.is_file():
        raise AssertionError(
            "workspace/hypothesis.json is missing; write it with required string fields: "
            + ", ".join(sorted(REQUIRED_HYPOTHESIS_FIELDS))
        )
    data = json.loads(HYPOTHESIS.read_text())
    if not isinstance(data, dict):
        raise AssertionError("workspace/hypothesis.json must be a JSON object")
    keys = set(data.keys())
    if not REQUIRED_HYPOTHESIS_FIELDS.issubset(keys) or not keys.issubset(ALLOWED_HYPOTHESIS_FIELDS):
        raise AssertionError(
            "workspace/hypothesis.json must contain required fields "
            + ", ".join(sorted(REQUIRED_HYPOTHESIS_FIELDS))
            + " (and optional 'changes' list of strings)"
        )
    for field in REQUIRED_HYPOTHESIS_FIELDS:
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            raise AssertionError(f"workspace/hypothesis.json field '{field}' must be a non-empty string")
    if "changes" in data:
        changes = data["changes"]
        if not isinstance(changes, list) or not changes or not all(isinstance(x, str) and x.strip() for x in changes):
            raise AssertionError("workspace/hypothesis.json field 'changes' must be a non-empty list of non-empty strings")


def _print_dev_slices(train: pd.DataFrame, val: pd.DataFrame, targets: np.ndarray, preds: np.ndarray) -> None:
    res_counts = train["RESOURCE"].value_counts()
    mgr_counts = train["MGR_ID"].value_counts()
    res_f = val["RESOURCE"].map(res_counts).fillna(0).to_numpy(dtype=np.int64)
    mgr_f = val["MGR_ID"].map(mgr_counts).fillna(0).to_numpy(dtype=np.int64)
    slices = {
        "resource_train_freq": {
            "0(unseen)": res_f == 0,
            "1-2": (res_f >= 1) & (res_f <= 2),
            "3-10": (res_f >= 3) & (res_f <= 10),
            ">10": res_f > 10,
        },
        "mgr_train_freq": {
            "0(unseen)": mgr_f == 0,
            "1-2": (mgr_f >= 1) & (mgr_f <= 2),
            "3-10": (mgr_f >= 3) & (mgr_f <= 10),
            ">10": mgr_f > 10,
        },
    }
    for group, masks in slices.items():
        parts = []
        for label, mask in masks.items():
            if mask.any():
                score = _auc(targets[mask], preds[mask])
                score_str = f"{score:.4f}" if score is not None else "n/a"
                parts.append(f"{label}(n={int(mask.sum())},neg={int((targets[mask]==0).sum())}):{score_str}")
        print(f"  dev {group}: " + ", ".join(parts))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only", action="store_true", help="Skip hypothesis.json validation")
    parser.add_argument("--no-feedback", action="store_true", help="Contract check only; suppress dev scores and slices")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write dev screening summary JSON")
    args = parser.parse_args()
    no_feedback = args.no_feedback or os.environ.get("AUTORESEARCH_NO_FEEDBACK", "0") == "1"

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

    (val_preds_raw, test_preds_raw), elapsed = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, val)
    val_preds = validate("val_preds", val_preds_raw, len(val))
    validate("test_preds", test_preds_raw, len(val))

    (val_preds_none, none_out), _ = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, None)
    validate("val_preds(test_df=None)", val_preds_none, len(val))
    if none_out is not None:
        raise AssertionError("test_preds must be None when test_df is None")

    print(f"OK contract: {len(train)} train rows, {len(val)} val/test rows in {elapsed:.2f}s")
    print(
        f"  sample preds min/med/max/std = "
        f"{val_preds.min():.4f}/{np.median(val_preds):.4f}/{val_preds.max():.4f}/{val_preds.std():.4f}"
    )
    if len(val) > 1 and val_preds.std() < 1e-8:
        print("WARNING: sample predictions are constant (near-zero variance)")

    dev_train_path = SAMPLE / "dev_train.pkl"
    dev_val_path = SAMPLE / "dev_val.pkl"
    dev_targets_path = SAMPLE / "dev_targets.npy"
    if not no_feedback and dev_train_path.is_file() and dev_val_path.is_file() and dev_targets_path.is_file():
        dev_train = pd.read_pickle(dev_train_path)
        dev_val = pd.read_pickle(dev_val_path)
        dev_targets = np.load(dev_targets_path, allow_pickle=False)
        (dev_preds_raw, _), dev_elapsed = _run_timed(
            DEV_TIMEOUT_S, module.fit_and_predict, dev_train, dev_val, None,
        )
        dev_preds = validate("dev_preds", dev_preds_raw, len(dev_val))
        score = _auc(dev_targets, dev_preds)
        score_val = 0.5 if score is None else score
        ll_str = ""
        if float(dev_preds.min()) >= 0.0 and float(dev_preds.max()) <= 1.0:
            ll = float(log_loss(dev_targets, np.clip(dev_preds, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
            ll_str = f", log_loss={ll:.5f}"
        delta_str = ""
        if PARENT_DEV_REF.is_file():
            try:
                pinfo = json.loads(PARENT_DEV_REF.read_text())
                ref = pinfo.get("parent_dev_metric")
                if ref is not None:
                    delta_str = f", vs_parent_dev={score_val - float(ref):+.5f} (parent_dev={float(ref):.5f})"
            except (OSError, ValueError):
                pass
        if args.json_out is not None:
            args.json_out.write_text(
                json.dumps(
                    {
                        "dev_metric": float(score_val),
                        "dev_train_rows": len(dev_train),
                        "dev_val_rows": len(dev_val),
                        "elapsed_s": round(float(dev_elapsed), 3),
                    },
                    indent=2,
                )
            )
        print(
            f"OK dev_slice: ROC_AUC={score_val:.5f}{delta_str}{ll_str} "
            f"on {len(dev_train)}/{len(dev_val)} rows in {dev_elapsed:.2f}s"
        )
        _print_dev_slices(dev_train, dev_val, dev_targets, dev_preds)
        if dev_preds.std() < 1e-8:
            print("WARNING: dev predictions are constant; check feature encoding and target mapping")
        if dev_elapsed > 60.0:
            print("WARNING: dev_slice exceeded 60s on a subsampled split; full 5-fold training may time out")
        print(
            "NOTE: dev_slice is a fast-screening subset; compare via vs_parent_dev "
            "(full 5-fold CV is the sole judge of generalization)."
        )
    elif no_feedback:
        print("OK feedback_disabled: contract check only (dev scores and slices suppressed)")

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
