#!/usr/bin/env python3
"""Bounded sandbox check for prudential_life: contract, hypothesis.json, and Fold-0 fast screening."""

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
from sklearn.metrics import cohen_kappa_score


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data_sample"
SOLUTION = ROOT / "workspace" / "solution.py"
HYPOTHESIS = ROOT / "workspace" / "hypothesis.json"
PARENT_DEV_REF = ROOT / "parent_dev_ref.json"
REQUIRED_HYPOTHESIS_FIELDS = {"hypothesis", "rationale", "axis", "expected_slice_impact"}
ALLOWED_HYPOTHESIS_FIELDS = REQUIRED_HYPOTHESIS_FIELDS | {"changes"}
CONTRACT_TIMEOUT_S = int(os.environ.get("SMOKE_TIMEOUT_S", "45"))
DEV_TIMEOUT_S = int(os.environ.get("DEV_TIMEOUT_S", "90"))
KEYWORD_COLUMNS = [f"Medical_Keyword_{i}" for i in range(1, 49)]
_CLASS_VALUES = np.arange(1.0, 9.0, dtype=np.float64)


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


def normalize(name: str, values: object, length: int) -> tuple[np.ndarray, int]:
    if not isinstance(values, np.ndarray):
        raise AssertionError(f"{name} must be a NumPy array, got {type(values).__name__}")
    if values.dtype.kind not in "fiu":
        raise AssertionError(f"{name} must be numeric, got dtype {values.dtype}")
    if not np.isfinite(values).all():
        raise AssertionError(f"{name} contains NaN or infinity")
    if values.ndim == 1:
        if values.shape != (length,):
            raise AssertionError(f"{name} must have shape ({length},), got {values.shape}")
        return values.astype(np.float64), 1
    if values.ndim == 2 and values.shape[0] == length and values.shape[1] in (7, 8):
        proba = values.astype(np.float64)
        if float(proba.min()) < -1e-4 or float(proba.max()) > 1.0 + 1e-4:
            raise AssertionError(f"{name} 2D probabilities must lie in [0, 1]")
        proba = np.clip(proba, 0.0, 1.0)
        if proba.shape[1] == 8:
            row_sums = proba.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 1e-8):
                raise AssertionError(f"{name} (N, 8) class probabilities must have positive row sums")
            return (proba / row_sums) @ _CLASS_VALUES, 8
        return 1.0 + proba.sum(axis=1), 7
    raise AssertionError(f"{name} must have shape ({length},), ({length}, 7), or ({length}, 8), got {values.shape}")


DEFAULT_THRESHOLDS = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)
_QWK_WEIGHTS = np.square(np.subtract.outer(np.arange(8), np.arange(8))).astype(np.float64)


def _discretize(preds: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(preds), 1, 8).astype(np.int64)


def _apply_thresholds(preds: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return (np.digitize(preds, np.sort(thresholds)) + 1).astype(np.int64)


def _qwk(targets: np.ndarray, preds: np.ndarray) -> float:
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = _discretize(preds)
    if np.unique(y_true).size < 2 and np.unique(y_pred).size < 2:
        return 1.0 if y_true[0] == y_pred[0] else 0.0
    score = float(cohen_kappa_score(y_true, y_pred, labels=list(range(1, 9)), weights="quadratic"))
    return 0.0 if not np.isfinite(score) else score


def _fit_dev_thresholds(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    y_zero = np.asarray(targets, dtype=np.int64) - 1
    order = np.argsort(preds, kind="mergesort")
    sp = preds[order]
    sy = y_zero[order]
    n = float(len(sp))
    if n <= 0.0:
        return DEFAULT_THRESHOLDS.copy()
    cum = np.zeros((len(sp) + 1, 8), dtype=np.float64)
    np.add.at(cum[1:], (np.arange(len(sp)), sy), 1.0)
    np.cumsum(cum, axis=0, out=cum)
    hist_t = cum[-1]

    def score_th(th: np.ndarray) -> float:
        idx = np.searchsorted(sp, th, side="left")
        bounds = np.empty(9, dtype=np.int64)
        bounds[0], bounds[1:8], bounds[8] = 0, idx, int(n)
        conf_pt = cum[bounds[1:]] - cum[bounds[:-1]]
        denom = float(np.sum(_QWK_WEIGHTS * (np.outer(conf_pt.sum(axis=1), hist_t) / n)))
        numer = float(np.sum(_QWK_WEIGHTS * conf_pt))
        return (1.0 if numer == 0.0 else 0.0) if denom <= 0.0 else 1.0 - numer / denom

    spread = max(float(np.percentile(sp, 95) - np.percentile(sp, 5)), 1.0)
    eps = max(1e-6, 1e-5 * spread)
    lo_b, hi_b = min(1.0, float(sp[0])) - 0.5 * spread, max(8.0, float(sp[-1])) + 0.5 * spread
    q_init = np.quantile(sp, np.clip(np.cumsum(hist_t)[:-1] / n, 1e-6, 1.0 - 1e-6)).astype(np.float64)
    for k in range(1, 7):
        q_init[k] = max(q_init[k], q_init[k - 1] + eps)
    th = DEFAULT_THRESHOLDS.copy()
    best = score_th(th)
    q_score = score_th(q_init)
    if q_score > best:
        th, best = q_init.copy(), q_score
    for frac in (0.12, 0.045, 0.015, 0.005):
        step = frac * spread
        for k in range(7):
            lo = lo_b if k == 0 else th[k - 1] + eps
            hi = hi_b if k == 6 else th[k + 1] - eps
            best_v = th[k]
            for val in np.clip(th[k] + np.linspace(-3.0 * step, 3.0 * step, 13), lo, hi):
                th[k] = val
                s = score_th(th)
                if s > best:
                    best, best_v = s, val
            th[k] = best_v
    return th


def _dev_nested_qwk(targets: np.ndarray, preds: np.ndarray) -> tuple[float, np.ndarray, np.ndarray | None]:
    raw_disc = _discretize(preds)
    raw_score = _qwk(targets, raw_disc)
    if len(targets) < 20:
        return raw_score, raw_disc, None
    half = np.arange(len(targets)) % 2
    cv_disc = np.empty_like(raw_disc)
    ths = []
    for fold in (0, 1):
        tr = half != fold
        va = ~tr
        th = _fit_dev_thresholds(preds[tr], targets[tr])
        ths.append(th)
        cv_disc[va] = _apply_thresholds(preds[va], th)
    cal_score = _qwk(targets, cv_disc)
    if cal_score > raw_score + 1e-6:
        return cal_score, cv_disc, np.sort(np.mean(ths, axis=0))
    return raw_score, raw_disc, None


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
    val_preds, pred_dim = normalize("val_preds", val_preds_raw, len(val))
    normalize("test_preds", test_preds_raw, len(val))

    (val_preds_none, none_out), _ = _run_timed(CONTRACT_TIMEOUT_S, module.fit_and_predict, train, val, None)
    normalize("val_preds(test_df=None)", val_preds_none, len(val))
    if none_out is not None:
        raise AssertionError("test_preds must be None when test_df is None")

    dim_label = "1D" if pred_dim == 1 else f"2D({pred_dim})"
    print(f"OK contract: {len(train)} train rows, {len(val)} val/test rows, output={dim_label} in {elapsed:.2f}s")
    print(
        f"  sample preds min/med/max/std = "
        f"{val_preds.min():.2f}/{np.median(val_preds):.2f}/{val_preds.max():.2f}/{val_preds.std():.2f}"
    )
    if len(val) > 1 and val_preds.std() < 1e-6:
        print("WARNING: sample predictions are constant (near-zero variance)")

    dev_train_path = SAMPLE / "dev_train.pkl"
    dev_val_path = SAMPLE / "dev_val.pkl"
    dev_targets_path = SAMPLE / "dev_targets.npy"
    if not no_feedback and dev_train_path.is_file() and dev_val_path.is_file() and dev_targets_path.is_file():
        dev_train = pd.read_pickle(dev_train_path)
        dev_val = pd.read_pickle(dev_val_path)
        dev_targets = np.load(dev_targets_path, allow_pickle=False)
        probe_n = min(512, len(dev_train))
        probe_df = dev_train.sample(n=probe_n, random_state=42).reset_index(drop=True)
        probe_targets = probe_df["Response"].to_numpy(dtype=np.int64)
        probe_features = probe_df.drop(columns=["Response"])
        (dev_preds_raw, probe_preds_raw), dev_elapsed = _run_timed(
            DEV_TIMEOUT_S, module.fit_and_predict, dev_train, dev_val, probe_features,
        )
        dev_preds, _ = normalize("dev_preds", dev_preds_raw, len(dev_val))
        probe_preds, _ = normalize("probe_preds", probe_preds_raw, len(probe_features))
        raw_score = _qwk(dev_targets, dev_preds)
        cal_score, dev_disc, chosen_th = _dev_nested_qwk(dev_targets, dev_preds)
        probe_disc = _apply_thresholds(probe_preds, chosen_th) if chosen_th is not None else _discretize(probe_preds)
        train_probe_qwk = _qwk(probe_targets, probe_disc)
        overfit_gap = train_probe_qwk - cal_score
        dev_rmse = float(np.sqrt(np.mean((np.clip(dev_preds, 1.0, 8.0) - dev_targets) ** 2)))
        delta_str = ""
        if PARENT_DEV_REF.is_file():
            try:
                pinfo = json.loads(PARENT_DEV_REF.read_text())
                ref = pinfo.get("parent_dev_metric")
                if ref is not None:
                    delta_str = f", vs_parent_dev={cal_score - float(ref):+.5f} (parent_dev={float(ref):.5f})"
            except (OSError, ValueError):
                pass
        if args.json_out is not None:
            args.json_out.write_text(json.dumps({
                "dev_metric": float(cal_score),
                "raw_metric": float(raw_score),
                "train_probe_metric": float(train_probe_qwk),
                "overfit_gap": float(overfit_gap),
                "dev_train_rows": len(dev_train),
                "dev_val_rows": len(dev_val),
                "elapsed_s": round(float(dev_elapsed), 3),
            }, indent=2))
        print(
            f"OK dev_slice: QWK={cal_score:.5f} (raw={raw_score:.5f}{delta_str}), "
            f"train_probe={train_probe_qwk:.5f}, overfit_gap={overfit_gap:+.5f}, RMSE={dev_rmse:.4f} "
            f"on {len(dev_train)}/{len(dev_val)} rows in {dev_elapsed:.2f}s"
        )
        _print_dev_slices(dev_val, dev_targets, dev_disc)
        if dev_preds.std() < 1e-6:
            print("WARNING: dev predictions are constant; check feature encoding and target mapping")
        elif pred_dim == 1 and len(np.unique(np.round(dev_preds, 6))) <= 8:
            print("WARNING: dev predictions appear discretized (<= 8 unique values); return continuous scores or 2D probabilities")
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
