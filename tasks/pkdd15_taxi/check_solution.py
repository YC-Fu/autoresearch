#!/usr/bin/env python3
"""Bounded sandbox check for pkdd15_taxi: contract, hypothesis.json, and Fold-0 fast screening."""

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
    if (values < 0).any():
        raise AssertionError(f"{name} contains negative predictions")
    return values.astype(np.float64)


def _rmsle(targets: np.ndarray, preds: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.log1p(preds) - np.log1p(targets)) ** 2)))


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


def _print_dev_slices(val: pd.DataFrame, targets: np.ndarray, preds: np.ndarray) -> None:
    lengths = val["POLYLINE"].map(len).to_numpy()
    types = val["CALL_TYPE"].to_numpy()
    slices = {
        "CALL_TYPE": {name: types == name for name in "ABC"},
        "prefix": {"1": lengths == 1, "2-10": (lengths >= 2) & (lengths <= 10),
                   "11-30": (lengths >= 11) & (lengths <= 30), ">30": lengths > 30},
        "duration": {"<300s": targets < 300, "300-900s": (targets >= 300) & (targets < 900),
                     "900-1800s": (targets >= 900) & (targets <= 1800), ">1800s": targets > 1800},
    }
    for group, masks in slices.items():
        parts = []
        for label, mask in masks.items():
            if mask.any():
                parts.append(f"{label}(n={int(mask.sum())}):{_rmsle(targets[mask], preds[mask]):.4f}")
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

    (val_preds, test_preds), elapsed = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, val)
    val_preds = validate("val_preds", val_preds, len(val))
    test_preds = validate("test_preds", test_preds, len(val))

    (val_preds_none, none_out), _ = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, None)
    validate("val_preds(test_df=None)", val_preds_none, len(val))
    if none_out is not None:
        raise AssertionError("test_preds must be None when test_df is None")

    lower_bound = np.maximum(0, val["POLYLINE"].map(len).to_numpy() - 1) * 15
    violations = int((val_preds < lower_bound).sum())
    print(f"OK contract: {len(train)} train rows, {len(val)} val/test rows in {elapsed:.2f}s")
    print(
        f"  sample preds min/med/max/std = "
        f"{val_preds.min():.1f}/{np.median(val_preds):.1f}/{val_preds.max():.1f}/{val_preds.std():.1f}"
    )
    if len(val) > 1 and val_preds.std() < 1e-6:
        print("WARNING: sample predictions are constant (near-zero variance)")
    if violations:
        print(f"WARNING: {violations} sample predictions are below elapsed_time")

    dev_train_path = SAMPLE / "dev_train.pkl"
    dev_val_path = SAMPLE / "dev_val.pkl"
    dev_targets_path = SAMPLE / "dev_targets.npy"
    if not no_feedback and dev_train_path.is_file() and dev_val_path.is_file() and dev_targets_path.is_file():
        dev_train = pd.read_pickle(dev_train_path)
        dev_val = pd.read_pickle(dev_val_path)
        dev_targets = np.load(dev_targets_path, allow_pickle=False)
        probe_n = min(128, max(1, len(dev_train) // 2))
        weights = dev_train["TRAVEL_TIME"].clip(lower=15).to_numpy(dtype=np.float64)
        probe = dev_train.sample(n=probe_n, weights=weights, replace=True, random_state=42).reset_index(drop=True)
        rng = np.random.default_rng(42)
        lengths = probe["POLYLINE"].map(len).to_numpy()
        prefixes = rng.integers(1, np.maximum(2, lengths))
        probe_features = probe.drop(columns=["TRAVEL_TIME"]).copy()
        probe_features["POLYLINE"] = [pts[:k] for pts, k in zip(probe_features["POLYLINE"], prefixes, strict=True)]
        probe_targets = probe["TRAVEL_TIME"].to_numpy(dtype=np.float64)

        (dev_preds, probe_preds), dev_elapsed = _run_timed(
            DEV_TIMEOUT_S, module.fit_and_predict, dev_train, dev_val, probe_features,
        )
        dev_preds = validate("dev_preds", dev_preds, len(dev_val))
        probe_preds = validate("probe_preds", probe_preds, len(probe_features))
        dev_score = _rmsle(dev_targets, dev_preds)
        train_probe_score = _rmsle(probe_targets, probe_preds)
        overfit_gap = dev_score - train_probe_score
        dev_lb = np.maximum(0, dev_val["POLYLINE"].map(len).to_numpy() - 1) * 15
        dev_viol = int((dev_preds < dev_lb).sum())
        delta_str = ""
        if PARENT_DEV_REF.is_file():
            try:
                pinfo = json.loads(PARENT_DEV_REF.read_text())
                ref = pinfo.get("parent_dev_metric")
                if ref is not None:
                    delta_str = f", vs_parent_dev={dev_score - float(ref):+.5f} (parent_dev={float(ref):.5f})"
            except (OSError, ValueError):
                pass
        if args.json_out is not None:
            args.json_out.write_text(json.dumps({
                "dev_metric": float(dev_score),
                "train_probe_metric": float(train_probe_score),
                "overfit_gap": float(overfit_gap),
                "dev_train_rows": len(dev_train),
                "dev_val_rows": len(dev_val),
                "elapsed_s": round(float(dev_elapsed), 3),
            }, indent=2))
        print(
            f"OK dev_slice: RMSLE={dev_score:.5f}{delta_str}, train_probe={train_probe_score:.5f}, "
            f"overfit_gap={overfit_gap:+.5f}, lb_violations={dev_viol} "
            f"on {len(dev_train)}/{len(dev_val)} rows in {dev_elapsed:.2f}s"
        )
        _print_dev_slices(dev_val, dev_targets, dev_preds)
        if dev_preds.std() < 1e-6:
            print("WARNING: dev predictions are constant; check feature extraction and target scaling")
        if dev_elapsed > 60.0:
            print("WARNING: dev_slice exceeded 60s on a subsampled split; full 5-fold training may time out")
        print(
            "NOTE: dev_slice is a smaller fast-screening subset than a full 5-fold train split; "
            "compare strictly via vs_parent_dev and do NOT shrink full-fold model capacity just to zero out dev overfit_gap."
        )
    elif no_feedback:
        print("OK feedback_disabled: contract check only (Fold-0 scores and slices suppressed)")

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
