"""Frozen QWK metric, isolated candidate runner and slice diagnostics for Prudential."""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from autoresearch.task import CandidateError

from .prepare_data import FEATURE_COLUMNS, TARGET
from .worker import validate_predictions


TASK_DIR = Path(__file__).resolve().parent
KEYWORD_COLUMNS = [f"Medical_Keyword_{i}" for i in range(1, 49)]
DEFAULT_THRESHOLDS = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)
_QWK_WEIGHTS = np.square(np.subtract.outer(np.arange(8), np.arange(8))).astype(np.float64)


def discretize_predictions(predictions: np.ndarray) -> np.ndarray:
    validated = validate_predictions(predictions, len(predictions))
    return np.clip(np.rint(validated), 1, 8).astype(np.int64)


def _fast_qwk_discrete(y_true_zero: np.ndarray, y_pred_zero: np.ndarray) -> float:
    n = len(y_true_zero)
    if n == 0:
        return 0.0
    conf = np.bincount(y_true_zero * 8 + y_pred_zero, minlength=64).reshape(8, 8).astype(np.float64)
    hist_t = conf.sum(axis=1)
    hist_p = conf.sum(axis=0)
    expected = np.outer(hist_t, hist_p) / float(n)
    denom = float(np.sum(_QWK_WEIGHTS * expected))
    numer = float(np.sum(_QWK_WEIGHTS * conf))
    if denom <= 0.0:
        return 1.0 if numer == 0.0 else 0.0
    return 1.0 - numer / denom


def _apply_thresholds(preds: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.asarray(thresholds, dtype=np.float64))
    return (np.digitize(preds, ordered) + 1).astype(np.int64)


def _prep_sorted_prefix(preds: np.ndarray, y_true_zero: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    order = np.argsort(preds, kind="mergesort")
    sorted_preds = preds[order]
    sorted_y = y_true_zero[order]
    cum = np.zeros((len(sorted_preds) + 1, 8), dtype=np.float64)
    if len(sorted_preds):
        np.add.at(cum[1:], (np.arange(len(sorted_preds)), sorted_y), 1.0)
        np.cumsum(cum, axis=0, out=cum)
    hist_t = cum[-1]
    return sorted_preds, cum, hist_t, float(len(sorted_preds))


def _qwk_from_prefix(sorted_preds: np.ndarray, cum: np.ndarray, hist_t: np.ndarray,
                     n: float, thresholds: np.ndarray) -> float:
    if n <= 0.0:
        return 0.0
    idx = np.searchsorted(sorted_preds, thresholds, side="left")
    bounds = np.empty(9, dtype=np.int64)
    bounds[0] = 0
    bounds[1:8] = idx
    bounds[8] = int(n)
    conf_pt = cum[bounds[1:]] - cum[bounds[:-1]]
    hist_p = conf_pt.sum(axis=1)
    expected = np.outer(hist_p, hist_t) / n
    denom = float(np.sum(_QWK_WEIGHTS * expected))
    numer = float(np.sum(_QWK_WEIGHTS * conf_pt))
    if denom <= 0.0:
        return 1.0 if numer == 0.0 else 0.0
    return 1.0 - numer / denom


def _fit_thresholds(oof_preds: np.ndarray, oof_targets: np.ndarray) -> tuple[np.ndarray, float]:
    preds = np.asarray(oof_preds, dtype=np.float64)
    y_true_zero = np.asarray(oof_targets, dtype=np.int64) - 1
    sorted_preds, cum, hist_t, n = _prep_sorted_prefix(preds, y_true_zero)
    if n <= 0.0:
        return DEFAULT_THRESHOLDS.copy(), 0.0

    p_min = float(sorted_preds[0])
    p_max = float(sorted_preds[-1])
    spread = max(float(np.percentile(sorted_preds, 95) - np.percentile(sorted_preds, 5)), 1.0)
    eps = max(1e-6, 1e-5 * spread)
    lo_bound = min(1.0, p_min) - 0.5 * spread
    hi_bound = max(8.0, p_max) + 0.5 * spread

    # Compare default midpoints and empirical target-CDF quantiles (affine-invariant).
    cum_freq = np.clip(np.cumsum(hist_t)[:-1] / n, 1e-6, 1.0 - 1e-6)
    q_init = np.quantile(sorted_preds, cum_freq).astype(np.float64)
    for k in range(1, 7):
        if q_init[k] <= q_init[k - 1] + eps:
            q_init[k] = q_init[k - 1] + eps

    thresholds = DEFAULT_THRESHOLDS.copy()
    best_score = _qwk_from_prefix(sorted_preds, cum, hist_t, n, thresholds)
    q_score = _qwk_from_prefix(sorted_preds, cum, hist_t, n, q_init)
    if q_score > best_score:
        thresholds, best_score = q_init.copy(), q_score

    for frac in (0.12, 0.045, 0.015, 0.005, 0.0015):
        step = frac * spread
        for _ in range(2):
            changed = False
            for k in range(7):
                lo = lo_bound if k == 0 else thresholds[k - 1] + eps
                hi = hi_bound if k == 6 else thresholds[k + 1] - eps
                center = thresholds[k]
                grid = np.clip(center + np.linspace(-3.0 * step, 3.0 * step, 13), lo, hi)
                best_val = thresholds[k]
                for val in grid:
                    thresholds[k] = val
                    score = _qwk_from_prefix(sorted_preds, cum, hist_t, n, thresholds)
                    if score > best_score:
                        best_score = score
                        best_val = val
                        changed = True
                thresholds[k] = best_val
            if not changed:
                break
    return thresholds, float(best_score)


def nested_cv_qwk(
    oof_preds: np.ndarray,
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
) -> tuple[float, list[float], np.ndarray, np.ndarray | None]:
    """Evaluate continuous predictions via leak-free outer nested-CV QWK thresholding."""
    y_true = np.asarray(oof_targets, dtype=np.int64)
    preds = validate_predictions(oof_preds, len(y_true))
    default_disc = discretize_predictions(preds)
    default_qwk = float(qwk(y_true, default_disc))
    default_folds = [
        float(qwk(y_true[fold_ids == k], default_disc[fold_ids == k]))
        for k in range(n_folds)
    ]
    if n_folds < 2:
        return default_qwk, default_folds, default_disc, None

    cv_disc = np.empty_like(y_true)
    fold_thresholds = []
    cv_folds = []
    for fold_idx in range(n_folds):
        train_mask = fold_ids != fold_idx
        val_mask = ~train_mask
        if not np.any(train_mask) or not np.any(val_mask):
            return default_qwk, default_folds, default_disc, None
        th, _ = _fit_thresholds(preds[train_mask], y_true[train_mask])
        fold_thresholds.append(th)
        fold_disc = _apply_thresholds(preds[val_mask], th)
        cv_disc[val_mask] = fold_disc
        cv_folds.append(float(qwk(y_true[val_mask], fold_disc)))
    cv_qwk = float(qwk(y_true, cv_disc))
    if cv_qwk > default_qwk + 1e-6:
        chosen = np.sort(np.mean(fold_thresholds, axis=0))
        return cv_qwk, cv_folds, cv_disc, chosen
    return default_qwk, default_folds, default_disc, None


def qwk(targets: np.ndarray, predictions: np.ndarray) -> float:
    if not len(targets):
        raise ValueError("QWK requires at least one observation")
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = discretize_predictions(predictions)
    if np.unique(y_true).size < 2 and np.unique(y_pred).size < 2:
        return 1.0 if y_true[0] == y_pred[0] else 0.0
    score = float(cohen_kappa_score(y_true, y_pred, labels=list(range(1, 9)), weights="quadratic"))
    return 0.0 if not np.isfinite(score) else score


def ordinal_residuals(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    y_true = np.asarray(targets, dtype=np.float64)
    y_pred = np.clip(validate_predictions(predictions, len(y_true)), 1.0, 8.0)
    return y_pred - y_true


def run_candidate(solution: Path, train: pd.DataFrame | None, val: pd.DataFrame, test: pd.DataFrame | None,
                  *, timeout_s: float, scratch_dir: Path,
                  train_path: Path | None = None) -> tuple[np.ndarray, np.ndarray | None, int]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    if timeout_s <= 0:
        raise CandidateError("Candidate wall-clock budget exhausted")
    deadline = time.monotonic() + timeout_s
    resolved_train = Path(train_path).resolve() if train_path is not None else None
    if resolved_train is None and train is None:
        raise ValueError("run_candidate requires either train DataFrame or train_path")
    with tempfile.TemporaryDirectory(prefix="candidate-", dir=scratch_dir) as directory:
        stage = Path(directory).resolve()
        shutil.copyfile(solution, stage / "solution.py")
        shutil.copyfile(TASK_DIR / "worker.py", stage / "worker.py")
        if resolved_train is None:
            train.to_pickle(stage / "train.pkl")
        val.to_pickle(stage / "val.pkl")
        if test is not None:
            test.to_pickle(stage / "test.pkl")
        env = {"PATH": os.defpath, "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        if resolved_train is not None:
            env["AUTORESEARCH_TRAIN_PKL"] = str(resolved_train)
        command = [sys.executable, "-I", "worker.py"]
        started = time.monotonic()
        if started >= deadline:
            raise CandidateError(f"Candidate exceeded {timeout_s:g}s wall-clock timeout during input staging")
        with (stage / "worker.log").open("w+", encoding="utf-8", errors="replace") as log:
            with subprocess.Popen(command, cwd=stage, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True) as process:
                try:
                    process.wait(timeout=deadline - started)
                except subprocess.TimeoutExpired as exc:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise CandidateError(f"Candidate exceeded {timeout_s:g}s wall-clock timeout") from exc
                if process.returncode:
                    log.seek(max(0, log.tell() - 4096))
                    tail = log.read()
                    if process.returncode == -signal.SIGKILL:
                        raise CandidateError(f"Candidate was killed (SIGKILL, likely OOM):\n{tail}")
                    raise CandidateError(f"Candidate exited with code {process.returncode}:\n{tail}")
        try:
            rss = int((stage / "peak_rss.txt").read_text())
            if rss <= 0:
                raise ValueError("Expected a positive peak RSS")
            val_preds = validate_predictions(np.load(stage / "val_preds.npy", allow_pickle=False), len(val))
            test_preds = None
            if test is not None:
                test_preds = validate_predictions(np.load(stage / "test_preds.npy", allow_pickle=False), len(test))
        except (OSError, ValueError) as exc:
            raise CandidateError(f"Invalid candidate outputs: {exc}") from exc
        return val_preds, test_preds, rss


def training_probe(train: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    n = min(2048, len(train))
    probe = train.sample(n=n, random_state=seed).reset_index(drop=True)
    return probe[FEATURE_COLUMNS].copy(), probe[TARGET].to_numpy(dtype=np.int64)


def diagnostics(val: pd.DataFrame, targets: np.ndarray, predictions: np.ndarray,
                fold_scores: list[float], train_metric: float, parent: dict | None = None, *,
                discrete_preds: np.ndarray | None = None,
                thresholds: np.ndarray | None = None) -> dict:
    y_true = np.asarray(targets, dtype=np.int64)
    y_raw = validate_predictions(predictions, len(y_true))
    y_disc = discretize_predictions(y_raw) if discrete_preds is None else np.asarray(discrete_preds, dtype=np.int64)
    y_cont = np.clip(y_raw, 1.0, 8.0)

    bmi = val["BMI"].to_numpy(dtype=np.float64)
    kw_count = val[KEYWORD_COLUMNS].to_numpy(dtype=np.int64).sum(axis=1)
    na_count = val.isna().sum(axis=1).to_numpy(dtype=np.int64)

    qwk_groups = {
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
    slices: dict[str, dict] = {}
    for group, masks in qwk_groups.items():
        slices[group] = {}
        for name, mask in masks.items():
            score = qwk(y_true[mask], y_disc[mask]) if mask.any() else None
            entry: dict[str, object] = {"count": int(mask.sum()), "qwk": round(score, 5) if score is not None else None}
            if parent is not None and group in parent.get("slices", {}):
                previous = parent["slices"][group][name].get("qwk")
                entry["delta_vs_parent"] = round(score - previous, 5) if score is not None and previous is not None else None
            slices[group][name] = entry

    per_class: dict[str, dict] = {}
    for cls in range(1, 9):
        mask = y_true == cls
        key = str(cls)
        if mask.any():
            mae = float(np.mean(np.abs(y_disc[mask] - cls)))
            exact = float(np.mean(y_disc[mask] == cls))
            mean_pred = float(np.mean(y_cont[mask]))
        else:
            mae = exact = mean_pred = None
        entry = {
            "count": int(mask.sum()),
            "pred_count": int((y_disc == cls).sum()),
            "exact_acc": round(exact, 4) if exact is not None else None,
            "mae": round(mae, 4) if mae is not None else None,
            "mean_pred": round(mean_pred, 3) if mean_pred is not None else None,
        }
        if parent is not None and "Response" in parent.get("slices", {}):
            previous = parent["slices"]["Response"][key].get("mae")
            entry["mae_delta_vs_parent"] = round(mae - previous, 4) if mae is not None and previous is not None else None
        per_class[key] = entry
    slices["Response"] = per_class

    score = qwk(y_true, y_disc)
    raw_default_qwk = qwk(y_true, y_raw)
    return {
        "train_metric": round(train_metric, 6),
        "primary_metric": score,
        "raw_default_qwk": round(raw_default_qwk, 6),
        "overfit_gap": round(train_metric - score, 6),
        "mean_metric": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "fold_metrics": [round(float(s), 6) for s in fold_scores],
        "oof_rmse": round(float(np.sqrt(np.mean((y_cont - y_true) ** 2))), 5),
        "unique_pred_count": int(np.unique(np.round(y_raw, 6)).size),
        "calibrated_thresholds": [round(float(t), 5) for t in thresholds] if thresholds is not None else None,
        "slices": slices,
    }


class ValidationData:
    def __init__(self, directory: Path):
        meta = json.loads((directory / "metadata.json").read_text())
        self.n_folds = int(meta["n_folds"])
        self._train_path = directory / "train.pkl"
        self._corpus: pd.DataFrame | None = None
        self.fold_ids = np.load(directory / "fold_ids.npy", allow_pickle=False)
        self.folds = [
            (
                pd.read_pickle(directory / f"val_{index}.pkl"),
                np.load(directory / f"targets_{index}.npy", allow_pickle=False),
            )
            for index in range(self.n_folds)
        ]
        self._cache_lock = threading.Lock()
        self._cache_dir: tempfile.TemporaryDirectory[str] | None = None
        self._fold_train_paths: dict[int, Path] = {}
        self._probe_cache: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}

    @property
    def corpus(self) -> pd.DataFrame:
        if self._corpus is None:
            self._corpus = pd.read_pickle(self._train_path)
        return self._corpus

    def training(self, fold: int) -> pd.DataFrame:
        return self.corpus.loc[self.fold_ids != fold].reset_index(drop=True)

    def fold_inputs(self, fold: int) -> tuple[Path, pd.DataFrame, np.ndarray]:
        with self._cache_lock:
            if fold not in self._fold_train_paths:
                if self._cache_dir is None:
                    self._cache_dir = tempfile.TemporaryDirectory(prefix="autoresearch-prudential-folds-")
                cache_root = Path(self._cache_dir.name)
                train = self.training(fold)
                tmp_path = cache_root / f".train_fold_{fold}.tmp.pkl"
                target_path = cache_root / f"train_fold_{fold}.pkl"
                train.to_pickle(tmp_path)
                os.chmod(tmp_path, 0o444)
                os.replace(tmp_path, target_path)
                self._fold_train_paths[fold] = target_path
                self._probe_cache[fold] = training_probe(train, fold)
                if len(self._fold_train_paths) == len(self.folds):
                    # Release full training corpus once every fold pickle is materialized on disk.
                    self._corpus = None
                    gc.collect()
            probe, probe_targets = self._probe_cache[fold]
            return self._fold_train_paths[fold], probe, probe_targets

    def close(self) -> None:
        with self._cache_lock:
            self._corpus = None
            self._fold_train_paths.clear()
            self._probe_cache.clear()
            if self._cache_dir is not None:
                self._cache_dir.cleanup()
                self._cache_dir = None
            gc.collect()

    def targets(self) -> np.ndarray:
        return np.concatenate([targets for _, targets in self.folds])


def compute_residuals(data: ValidationData, predictions: np.ndarray) -> np.ndarray:
    return ordinal_residuals(data.targets(), predictions)


def evaluate(solution: Path, data: ValidationData, output_dir: Path, *, timeout_s: float,
             prune_stage1: Callable[[float], bool] | None = None, parent: dict | None = None) -> dict:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    vals, targets, predictions, train_targets, train_predictions = [], [], [], [], []
    peak_rss = 0
    stage1_score = 0.0
    for index, (val, truth) in enumerate(data.folds):
        train_path, probe, probe_targets = data.fold_inputs(index)
        val_preds, probe_preds, rss = run_candidate(
            solution, None, val, probe, timeout_s=timeout_s - (time.monotonic() - started),
            scratch_dir=output_dir, train_path=train_path,
        )
        peak_rss = max(peak_rss, rss)
        if index == 0:
            raw_fold0 = qwk(truth, val_preds)
            probe_th, _ = _fit_thresholds(probe_preds, probe_targets)
            cal_fold0 = qwk(truth, _apply_thresholds(val_preds, probe_th))
            stage1_score = max(raw_fold0, cal_fold0)
            if prune_stage1 is not None and prune_stage1(stage1_score):
                return {"status": "stage1_pruned", "stage1_metric": stage1_score, "peak_rss_kib": peak_rss,
                        "duration_s": time.monotonic() - started}
        vals.append(val)
        targets.append(truth)
        predictions.append(val_preds)
        train_targets.append(probe_targets)
        train_predictions.append(probe_preds)
    oof_preds = np.concatenate(predictions)
    oof_targets = np.concatenate(targets)
    fold_ids = np.concatenate([
        np.full(len(truth), fold_idx, dtype=np.int64)
        for fold_idx, truth in enumerate(targets)
    ])
    _, fold_scores, oof_disc, chosen_thresholds = nested_cv_qwk(
        oof_preds, oof_targets, fold_ids, len(data.folds),
    )
    all_train_targets = np.concatenate(train_targets)
    all_train_preds = np.concatenate(train_predictions)
    train_disc = (
        _apply_thresholds(all_train_preds, chosen_thresholds)
        if chosen_thresholds is not None
        else discretize_predictions(all_train_preds)
    )
    train_metric = qwk(all_train_targets, train_disc)
    report = diagnostics(
        pd.concat(vals, ignore_index=True), oof_targets, oof_preds, fold_scores, train_metric, parent,
        discrete_preds=oof_disc, thresholds=chosen_thresholds,
    )
    np.save(output_dir / "oof_preds.npy", oof_preds, allow_pickle=False)
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return {"status": "evaluated", "stage1_metric": stage1_score, "peak_rss_kib": peak_rss,
            "duration_s": time.monotonic() - started, **report}


def smoke_test(solution: Path, sample_dir: Path, *, timeout_s: float, scratch_dir: Path) -> None:
    run_candidate(solution, pd.read_pickle(sample_dir / "train.pkl"), pd.read_pickle(sample_dir / "val.pkl"),
                  None, timeout_s=timeout_s, scratch_dir=scratch_dir)
