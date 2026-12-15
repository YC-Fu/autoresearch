"""Frozen QWK metric, isolated candidate runner, nested-CV stacking, and EDA for Prudential."""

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
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score

from autoresearch.config import build_worker_env
from autoresearch.task import CandidateError, EnsembleResult, pairwise_correlations

from .prepare_data import FEATURE_COLUMNS, TARGET
from .worker import validate_predictions


TASK_DIR = Path(__file__).resolve().parent
KEYWORD_COLUMNS = [f"Medical_Keyword_{i}" for i in range(1, 49)]
DEFAULT_THRESHOLDS = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)
_QWK_WEIGHTS = np.square(np.subtract.outer(np.arange(8), np.arange(8))).astype(np.float64)
_RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 500.0)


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
    y_pred = validate_predictions(predictions, len(y_true))
    if len(y_pred) and (float(np.min(y_pred)) < 0.5 or float(np.max(y_pred)) > 8.5):
        std = float(np.std(y_pred))
        if std > 1e-8:
            y_pred = (y_pred - float(np.mean(y_pred))) / std * float(np.std(y_true)) + float(np.mean(y_true))
    return np.clip(y_pred, 1.0, 8.0) - y_true


_BLEND_MEAN = 4.5
_BLEND_STD = 2.0


def _standardize_for_blend(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std > 1e-8:
        return (arr - mean) / std * _BLEND_STD + _BLEND_MEAN, mean, std
    return arr.copy(), mean, 0.0


def _evaluate_blend_oof(blended_oof: np.ndarray, oof_targets: np.ndarray,
                        fold_ids: np.ndarray, n_folds: int) -> tuple[float, np.ndarray | None]:
    score, _, _, chosen = nested_cv_qwk(blended_oof, oof_targets, fold_ids, n_folds)
    return float(score), chosen


def _build_stacking_features(
    candidates: list[dict],
    n_rows: int,
    selected_indices: list[int],
) -> tuple[np.ndarray, list[tuple[int, int, int]], list[int]]:
    """Build meta-feature matrix from 1D OOF + optional 2D OOF probabilities."""
    blocks: list[np.ndarray] = []
    member_slices: list[tuple[int, int, int]] = []
    use_proba_ids: list[int] = []
    col_offset = 0
    for idx in selected_indices:
        cand = candidates[idx]
        pid = int(cand["program_id"])
        oof_1d = validate_predictions(np.asarray(cand["oof"], dtype=np.float64), n_rows).reshape(-1, 1)
        proba = cand.get("oof_proba")
        if (
            isinstance(proba, np.ndarray)
            and proba.ndim == 2
            and proba.shape[0] == n_rows
            and proba.shape[1] in (7, 8)
            and np.isfinite(proba).all()
        ):
            block = np.hstack([oof_1d, proba.astype(np.float64)])
            use_proba_ids.append(pid)
        else:
            block = oof_1d
        blocks.append(block)
        member_slices.append((pid, col_offset, col_offset + block.shape[1]))
        col_offset += block.shape[1]
    return np.hstack(blocks), member_slices, use_proba_ids


def _ridge_loo_predictions(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[Ridge, np.ndarray]:
    """Fit Ridge(alpha) and return exact closed-form LOO predictions on training rows."""
    model = Ridge(alpha=float(alpha))
    model.fit(x_tr, y_tr)
    y_hat = model.predict(x_tr)
    x_c = x_tr - np.mean(x_tr, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x_c, full_matrices=False)
    shrink = (s ** 2) / (s ** 2 + float(alpha))
    h_diag = np.sum((u ** 2) * shrink[None, :], axis=1) + 1.0 / max(len(y_tr), 1)
    denom = np.maximum(1.0 - h_diag, 1e-6)
    y_loo = y_tr - (y_tr - y_hat) / denom
    return model, y_loo


def _evaluate_qwk_ridge_stacking(
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    candidates: list[dict],
    selected_indices: list[int],
) -> tuple[float, np.ndarray, np.ndarray | None, float, dict[int, float], list[int]]:
    """Strict nested-CV Level-2 Ridge stacking with exact Ridge LOO threshold fitting per outer fold."""
    y_true = np.asarray(oof_targets, dtype=np.int64)
    y_float = y_true.astype(np.float64)
    x_meta, member_slices, use_proba_ids = _build_stacking_features(candidates, len(y_true), selected_indices)

    best_score = -1.0
    best_oof = np.zeros(len(y_true), dtype=np.float64)
    best_thresholds: np.ndarray | None = None
    best_alpha = _RIDGE_ALPHAS[0]
    best_coef_abs: np.ndarray | None = None

    for alpha in _RIDGE_ALPHAS:
        oof_pred = np.empty(len(y_true), dtype=np.float64)
        oof_disc = np.empty(len(y_true), dtype=np.int64)
        fold_thresholds: list[np.ndarray] = []
        fold_coefs: list[np.ndarray] = []
        valid = True
        for fold_idx in range(n_folds):
            train_mask = fold_ids != fold_idx
            val_mask = ~train_mask
            if not np.any(train_mask) or not np.any(val_mask):
                valid = False
                break
            x_tr = x_meta[train_mask]
            x_va = x_meta[val_mask]
            mean = np.mean(x_tr, axis=0)
            std = np.std(x_tr, axis=0)
            std = np.where(std > 1e-8, std, 1.0)
            x_tr_s = (x_tr - mean) / std
            x_va_s = (x_va - mean) / std
            model, y_loo = _ridge_loo_predictions(x_tr_s, y_float[train_mask], alpha)
            th, _ = _fit_thresholds(y_loo, y_true[train_mask])
            fold_thresholds.append(th)
            fold_coefs.append(np.abs(np.asarray(model.coef_, dtype=np.float64)))
            va_pred = model.predict(x_va_s)
            oof_pred[val_mask] = va_pred
            oof_disc[val_mask] = _apply_thresholds(va_pred, th)
        if not valid:
            continue
        score = float(qwk(y_true, oof_disc))
        if score > best_score:
            best_score = score
            best_oof = oof_pred
            best_thresholds = np.sort(np.mean(fold_thresholds, axis=0))
            best_alpha = float(alpha)
            best_coef_abs = np.mean(fold_coefs, axis=0)

    member_weights: dict[int, float] = {}
    if best_coef_abs is not None:
        raw = {pid: float(np.sum(best_coef_abs[s:e])) for pid, s, e in member_slices}
        total = sum(raw.values())
        if total > 1e-12:
            member_weights = {pid: val / total for pid, val in raw.items()}
        else:
            equal = 1.0 / len(member_slices)
            member_weights = {pid: equal for pid, _, _ in member_slices}
    return best_score, best_oof, best_thresholds, best_alpha, member_weights, use_proba_ids


def _select_qwk_ridge_stacking(
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    candidates: list[dict],
    keep_idx: list[int],
    best_single_idx: int,
    *,
    max_members: int = 5,
    min_weight: float = 0.05,
    min_gain: float = 1e-4,
) -> tuple[list[int], float, np.ndarray | None, np.ndarray | None, float, dict[int, float], list[int]]:
    """Greedy forward subset selection for nested-CV Level-2 Ridge stacking."""
    n_models = len(candidates)
    cap = max(2, min(n_models, max_members))
    best_indices: list[int] = []
    best_res: tuple[float, np.ndarray, np.ndarray | None, float, dict[int, float], list[int]] | None = None

    seed_subsets: list[list[int]] = []
    if len(keep_idx) >= 2:
        seed_subsets.append(list(keep_idx[:cap]))
    for j in range(n_models):
        if j != best_single_idx:
            pair = [best_single_idx, j]
            if pair not in seed_subsets:
                seed_subsets.append(pair)

    for subset in seed_subsets:
        res = _evaluate_qwk_ridge_stacking(oof_targets, fold_ids, n_folds, candidates, subset)
        if res[4] and min(res[4].values()) < min_weight - 1e-12:
            continue
        if best_res is None or res[0] > best_res[0] + 1e-12:
            best_indices = list(subset)
            best_res = res

    if best_res is None:
        return [], -1.0, None, None, 10.0, {}, []

    while len(best_indices) < cap:
        best_add_idx: int | None = None
        best_add_res = best_res
        for j in range(n_models):
            if j in best_indices:
                continue
            cand_subset = [*best_indices, j]
            res = _evaluate_qwk_ridge_stacking(oof_targets, fold_ids, n_folds, candidates, cand_subset)
            if res[4] and min(res[4].values()) < min_weight - 1e-12:
                continue
            if res[0] > best_add_res[0] + min_gain:
                best_add_idx = j
                best_add_res = res
        if best_add_idx is None:
            break
        best_indices.append(best_add_idx)
        best_res = best_add_res

    return (best_indices, *best_res)


def _select_qwk_ensemble(
    oof_matrix: np.ndarray,
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    *,
    min_weight: float = 0.05,
    min_gain: float = 1e-4,
    max_members: int = 5,
    standardize: bool = True,
) -> tuple[list[int], np.ndarray, float, np.ndarray | None, list[float], int, float]:
    """Sorted-init monotone simplex search optimizing scale-invariant nested-CV QWK."""
    n_models = oof_matrix.shape[1]
    single_evals = [_evaluate_blend_oof(oof_matrix[:, i], oof_targets, fold_ids, n_folds) for i in range(n_models)]
    single_scores = [float(score) for score, _ in single_evals]
    order = [int(i) for i in np.argsort(single_scores)[::-1]]
    best_single_idx = order[0]
    best_single_oof, best_single_thresholds = single_evals[best_single_idx]

    weights = np.zeros(n_models, dtype=np.float64)
    weights[best_single_idx] = 1.0
    best_score, best_thresholds = float(best_single_oof), best_single_thresholds

    if n_models > 1:
        if standardize:
            std_cols = [_standardize_for_blend(oof_matrix[:, i])[0] for i in range(n_models)]
            blend_matrix = np.column_stack(std_cols)
        else:
            blend_matrix = oof_matrix

        cap = max(1, min(n_models, max_members))
        while True:
            n_active = int(np.count_nonzero(weights > 0.0))
            if n_active >= cap:
                break
            probe_alphas = (0.50, 0.25) if n_active == 1 else (round(1.0 / (n_active + 1), 4), 0.15)
            probe_alphas = tuple(dict.fromkeys(a for a in probe_alphas if a >= min_weight - 1e-12))
            if not probe_alphas:
                break
            best_add: tuple[float, np.ndarray | None, np.ndarray] | None = None
            for i in range(n_models):
                if weights[i] > 0.0:
                    continue
                for alpha in probe_alphas:
                    cand_w = weights * (1.0 - alpha)
                    cand_w[i] += alpha
                    if np.any((cand_w > 0.0) & (cand_w < min_weight - 1e-12)):
                        continue
                    score, thresholds = _evaluate_blend_oof(blend_matrix @ cand_w, oof_targets, fold_ids, n_folds)
                    if score > best_score + min_gain and (best_add is None or score > best_add[0]):
                        best_add = (score, thresholds, cand_w)
            if best_add is None:
                break
            best_score, best_thresholds, weights = best_add

        for step in (0.25, 0.125, 0.0625):
            if step < min_weight - 1e-12:
                continue
            for _ in range(3):
                active = [i for i in range(n_models) if weights[i] > 0.0]
                if len(active) <= 1:
                    break
                best_move: tuple[float, np.ndarray | None, np.ndarray] | None = None
                for i in active:
                    cand_w = weights * (1.0 - step)
                    cand_w[i] += step
                    if np.any((cand_w > 0.0) & (cand_w < min_weight - 1e-12)):
                        continue
                    score, thresholds = _evaluate_blend_oof(blend_matrix @ cand_w, oof_targets, fold_ids, n_folds)
                    if score > best_score + min_gain and (best_move is None or score > best_move[0]):
                        best_move = (score, thresholds, cand_w)
                for i in active:
                    cand_w = weights.copy()
                    cand_w[i] = 0.0
                    cand_w /= float(cand_w.sum())
                    score, thresholds = _evaluate_blend_oof(blend_matrix @ cand_w, oof_targets, fold_ids, n_folds)
                    if score >= best_score and (best_move is None or score > best_move[0]):
                        best_move = (score, thresholds, cand_w)
                if best_move is None:
                    break
                best_score, best_thresholds, weights = best_move

        active = [i for i in range(n_models) if weights[i] > 0.0]
        if len(active) == cap and n_models > cap:
            inactive = [j for j in range(n_models) if weights[j] == 0.0]
            best_swap: tuple[float, np.ndarray | None, np.ndarray] | None = None
            for i in active:
                if i == best_single_idx:
                    continue
                for j in inactive:
                    cand_w = weights.copy()
                    cand_w[j] = cand_w[i]
                    cand_w[i] = 0.0
                    score, thresholds = _evaluate_blend_oof(blend_matrix @ cand_w, oof_targets, fold_ids, n_folds)
                    if score > best_score + min_gain and (best_swap is None or score > best_swap[0]):
                        best_swap = (score, thresholds, cand_w)
            if best_swap is not None:
                best_score, best_thresholds, weights = best_swap

    keep_idx = [int(i) for i in range(n_models) if weights[i] > 0.0]
    final_weights = weights[keep_idx]
    final_weights /= float(final_weights.sum())
    if best_score <= best_single_oof + 1e-12 or len(keep_idx) == 1:
        return (
            [best_single_idx],
            np.array([1.0], dtype=np.float64),
            best_single_oof,
            best_single_thresholds,
            single_scores,
            best_single_idx,
            best_single_oof,
        )
    return keep_idx, final_weights, float(best_score), best_thresholds, single_scores, best_single_idx, best_single_oof


def _evaluate_qwk_ensemble(
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    candidates: list[dict],
    *,
    min_weight: float = 0.05,
    min_gain: float = 1e-4,
    max_members: int = 5,
    standardize: bool = True,
) -> EnsembleResult:
    if not candidates:
        raise ValueError("Ensemble evaluation requires at least one candidate")
    y_true = np.asarray(oof_targets, dtype=np.int64)
    program_ids = [int(cand["program_id"]) for cand in candidates]
    oof_cols = [validate_predictions(np.asarray(cand["oof"], dtype=np.float64), len(y_true)) for cand in candidates]
    oof_matrix = np.column_stack(oof_cols)

    std_cols = []
    member_stats: dict[int, dict[str, float]] = {}
    for pid, col in zip(program_ids, oof_cols, strict=True):
        s_col, mean, std = _standardize_for_blend(col)
        std_cols.append(s_col)
        member_stats[pid] = {"mean": mean, "std": std}
    blend_matrix = np.column_stack(std_cols) if standardize else oof_matrix

    y_std, _, _ = _standardize_for_blend(y_true.astype(np.float64))
    pairwise_corr = pairwise_correlations(program_ids, np.column_stack(std_cols) - y_std[:, None])

    keep_idx, weights, linear_metric, chosen_thresholds, single_scores, best_single_idx, best_single_metric = (
        _select_qwk_ensemble(
            oof_matrix, y_true, fold_ids, n_folds,
            min_weight=min_weight, min_gain=min_gain, max_members=max_members, standardize=standardize,
        )
    )
    single_metrics = {pid: float(score) for pid, score in zip(program_ids, single_scores, strict=True)}
    best_single_id = program_ids[best_single_idx]

    # Compare linear simplex blend vs regularized nested-CV Level-2 Ridge Stacking
    # using greedy forward subset selection so weak candidates never dilute the stack.
    use_stacking = False
    stack_indices: list[int] = []
    stack_score = -1.0
    stack_oof: np.ndarray | None = None
    stack_thresholds: np.ndarray | None = None
    stack_alpha = 10.0
    stack_weights: dict[int, float] = {}
    stack_proba_ids: list[int] = []
    if len(candidates) >= 2 and n_folds >= 2:
        (
            stack_indices,
            stack_score,
            stack_oof,
            stack_thresholds,
            stack_alpha,
            stack_weights,
            stack_proba_ids,
        ) = _select_qwk_ridge_stacking(
            y_true, fold_ids, n_folds, candidates, keep_idx, best_single_idx,
            max_members=max_members, min_weight=min_weight, min_gain=min_gain,
        )
        if stack_indices and stack_score > max(linear_metric, best_single_metric) + min_gain:
            use_stacking = True

    if use_stacking and stack_oof is not None:
        ensemble_metric = float(stack_score)
        blended_oof = stack_oof
        final_weights = stack_weights
        loo_drops = {
            pid: max(0.0, ensemble_metric - single_metrics.get(pid, best_single_metric))
            for pid in final_weights
        }
        extra: dict[str, object] = {
            "method": "ridge_stacking",
            "ridge_alpha": stack_alpha,
            "stack_member_ids": [program_ids[idx] for idx in stack_indices],
            "use_proba_ids": stack_proba_ids,
            "linear_blend_metric": float(linear_metric),
            "thresholds": [round(float(t), 5) for t in stack_thresholds] if stack_thresholds is not None else None,
            "thresholds_raw": stack_thresholds,
            "standardized": True,
            "member_stats": {program_ids[idx]: member_stats[program_ids[idx]] for idx in stack_indices},
        }
        return EnsembleResult(
            weights=final_weights,
            ensemble_metric=ensemble_metric,
            best_single_metric=float(best_single_metric),
            best_single_id=best_single_id,
            single_metrics=single_metrics,
            gain=max(0.0, float(ensemble_metric - best_single_metric)),
            loo_drops=loo_drops,
            blended_oof=blended_oof,
            pairwise_corr=pairwise_corr,
            extra=extra,
        )

    used_standardized = bool(standardize and len(keep_idx) > 1)
    if used_standardized:
        blended_oof = blend_matrix[:, keep_idx] @ weights
    else:
        blended_oof = oof_matrix[:, keep_idx[0]].copy()

    loo_drops = {}
    for pos, idx in enumerate(keep_idx):
        pid = program_ids[idx]
        if len(keep_idx) == 1:
            loo_drops[pid] = 0.0
        elif len(keep_idx) == 2:
            other_idx = keep_idx[1 - pos]
            loo_drops[pid] = max(0.0, linear_metric - single_scores[other_idx])
        else:
            rem_positions = [p for p in range(len(keep_idx)) if p != pos]
            rem_idx = [keep_idx[p] for p in rem_positions]
            rem_w = weights[rem_positions].copy()
            rem_w /= float(rem_w.sum())
            loo_metric, _ = _evaluate_blend_oof(blend_matrix[:, rem_idx] @ rem_w, y_true, fold_ids, n_folds)
            loo_drops[pid] = max(0.0, linear_metric - loo_metric)

    extra = {
        "method": "linear_blend" if len(keep_idx) > 1 else "single",
        "stacking_oof_metric": round(float(stack_score), 6) if stack_score >= 0.0 else None,
        "thresholds": [round(float(t), 5) for t in chosen_thresholds] if chosen_thresholds is not None else None,
        "thresholds_raw": chosen_thresholds,
        "standardized": used_standardized,
        "member_stats": {program_ids[idx]: member_stats[program_ids[idx]] for idx in keep_idx},
    }
    return EnsembleResult(
        weights={program_ids[idx]: float(w) for idx, w in zip(keep_idx, weights, strict=True)},
        ensemble_metric=float(linear_metric),
        best_single_metric=float(best_single_metric),
        best_single_id=best_single_id,
        single_metrics=single_metrics,
        gain=max(0.0, float(linear_metric - best_single_metric)),
        loo_drops=loo_drops,
        blended_oof=blended_oof,
        pairwise_corr=pairwise_corr,
        extra=extra,
    )


def evaluate_ensemble(
    data: ValidationData,
    candidates: list[dict],
    *,
    min_weight: float = 0.05,
    max_members: int = 5,
) -> EnsembleResult:
    oof_targets = data.targets().astype(np.int64)
    fold_ids = np.concatenate([
        np.full(len(truth), fold_idx, dtype=np.int64)
        for fold_idx, (_, truth) in enumerate(data.folds)
    ])
    return _evaluate_qwk_ensemble(
        oof_targets, fold_ids, len(data.folds), candidates,
        min_weight=min_weight, max_members=max_members,
    )


def ensemble_diagnostics(data: ValidationData, blended_oof: np.ndarray) -> dict:
    vals = [val for val, _ in data.folds]
    targets_list = [truth for _, truth in data.folds]
    oof_targets = np.concatenate(targets_list).astype(np.int64)
    fold_ids = np.concatenate([
        np.full(len(truth), fold_idx, dtype=np.int64)
        for fold_idx, truth in enumerate(targets_list)
    ])
    overall, fold_scores, oof_disc, chosen = nested_cv_qwk(blended_oof, oof_targets, fold_ids, len(data.folds))
    return diagnostics(
        pd.concat(vals, ignore_index=True), oof_targets, blended_oof, fold_scores, overall,
        discrete_preds=oof_disc, thresholds=chosen,
    )


def run_candidate_full(
    solution: Path,
    train: pd.DataFrame | None,
    val: pd.DataFrame,
    test: pd.DataFrame | None,
    *,
    timeout_s: float,
    scratch_dir: Path,
    train_path: Path | None = None,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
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
        extra_env = {"AUTORESEARCH_TRAIN_PKL": str(resolved_train)} if resolved_train is not None else None
        env = build_worker_env(
            num_threads,
            gpu_mem_fraction=gpu_mem_fraction,
            isolated=True,
            extra=extra_env,
        )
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
            val_proba = None
            val_proba_path = stage / "val_proba.npy"
            if val_proba_path.is_file():
                val_proba = np.load(val_proba_path, allow_pickle=False).astype(np.float64)
            test_preds = None
            test_proba = None
            if test is not None:
                test_preds = validate_predictions(np.load(stage / "test_preds.npy", allow_pickle=False), len(test))
                test_proba_path = stage / "test_proba.npy"
                if test_proba_path.is_file():
                    test_proba = np.load(test_proba_path, allow_pickle=False).astype(np.float64)
        except (OSError, ValueError) as exc:
            raise CandidateError(f"Invalid candidate outputs: {exc}") from exc
        return val_preds, test_preds, val_proba, test_proba, rss


def run_candidate(
    solution: Path,
    train: pd.DataFrame | None,
    val: pd.DataFrame,
    test: pd.DataFrame | None,
    *,
    timeout_s: float,
    scratch_dir: Path,
    train_path: Path | None = None,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    val_preds, test_preds, _, _, rss = run_candidate_full(
        solution, train, val, test,
        timeout_s=timeout_s, scratch_dir=scratch_dir, train_path=train_path,
        num_threads=num_threads, gpu_mem_fraction=gpu_mem_fraction,
    )
    return val_preds, test_preds, rss


def training_probe(train: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    n = min(2048, len(train))
    probe = train.sample(n=n, random_state=seed).reset_index(drop=True)
    return probe[FEATURE_COLUMNS].copy(), probe[TARGET].to_numpy(dtype=np.int64)


def diagnostics(val: pd.DataFrame, targets: np.ndarray, predictions: np.ndarray,
                fold_scores: list[float], train_metric: float, parent: dict | None = None, *,
                discrete_preds: np.ndarray | None = None,
                thresholds: np.ndarray | None = None,
                pred_dim: int = 1) -> dict:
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
        "pred_dim": int(pred_dim),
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


def generate_eda(data: ValidationData, _baseline_diag: dict | None = None) -> str:
    """Prudential domain-specific EDA supplement for Step 0."""
    df = pd.concat([val for val, _ in data.folds], ignore_index=True)
    y = data.targets().astype(np.float64)
    lines = ["## Domain EDA (Prudential Life Insurance)"]
    if "Product_Info_2" in df.columns:
        prod = df["Product_Info_2"].astype(str)
        top_prods = prod.value_counts().head(8)
        parts = [f"{k} (n={int(v)}, mean_y={float(y[prod == k].mean()):.2f})" for k, v in top_prods.items()]
        lines.append("- Top `Product_Info_2` categories: " + ", ".join(parts))
    kw_cols = [c for c in KEYWORD_COLUMNS if c in df.columns]
    if kw_cols:
        kw_mat = df[kw_cols].to_numpy(dtype=np.float64)
        kw_sum = kw_mat.sum(axis=1)
        lines.append(
            f"- `Medical_Keyword_*` sum per applicant: mean={float(kw_sum.mean()):.2f}, "
            f"p90={float(np.percentile(kw_sum, 90)):.1f}, max={int(kw_sum.max())}."
        )
        kw_corrs = []
        for idx, col in enumerate(kw_cols):
            col_vals = kw_mat[:, idx]
            if float(np.std(col_vals)) > 1e-12:
                corr = float(np.corrcoef(col_vals, y)[0, 1])
                if np.isfinite(corr):
                    kw_corrs.append((abs(corr), corr, float(col_vals.mean()), col))
        kw_corrs.sort(reverse=True)
        if kw_corrs:
            top_kw = ", ".join(f"`{c}` (r={r:+.3f}, rate={rate:.1%})" for _, r, rate, c in kw_corrs[:6])
            lines.append("- Most target-correlated medical keywords: " + top_kw)
    na_count = df.isna().sum(axis=1).to_numpy(dtype=np.int64)
    buckets = [("<=5", na_count <= 5), ("6", na_count == 6), ("7", na_count == 7), (">=8", na_count >= 8)]
    b_parts = [f"{name}: n={int(m.sum())}, mean_y={float(y[m].mean()):.2f}" for name, m in buckets if m.any()]
    if b_parts:
        lines.append("- Row missingness vs mean Response: " + "; ".join(b_parts))
    return "\n".join(lines)


def evaluate(
    solution: Path,
    data: ValidationData,
    output_dir: Path,
    *,
    timeout_s: float,
    prune_stage1: Callable[[float], bool] | None = None,
    parent: dict | None = None,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> dict:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    vals, targets, predictions, probas, train_targets, train_predictions = [], [], [], [], [], []
    peak_rss = 0
    stage1_score = 0.0
    for index, (val, truth) in enumerate(data.folds):
        train_path, probe, probe_targets = data.fold_inputs(index)
        val_preds, probe_preds, val_proba, _, rss = run_candidate_full(
            solution, None, val, probe,
            timeout_s=timeout_s - (time.monotonic() - started),
            scratch_dir=output_dir, train_path=train_path,
            num_threads=num_threads, gpu_mem_fraction=gpu_mem_fraction,
        )
        peak_rss = max(peak_rss, rss)
        if index == 0:
            raw_fold0 = qwk(truth, val_preds)
            if len(truth) >= 16:
                half_ids = np.arange(len(truth), dtype=np.int64) % 2
                cal_fold0, _, _, _ = nested_cv_qwk(val_preds, truth, half_ids, 2)
            else:
                cal_fold0 = raw_fold0
            stage1_score = max(raw_fold0, cal_fold0)
            if prune_stage1 is not None and prune_stage1(stage1_score):
                return {"status": "stage1_pruned", "stage1_metric": stage1_score, "peak_rss_kib": peak_rss,
                        "duration_s": time.monotonic() - started}
        vals.append(val)
        targets.append(truth)
        predictions.append(val_preds)
        if val_proba is not None:
            probas.append(val_proba)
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
    pred_dim = 1
    if len(probas) == len(data.folds) and len({p.shape[1] for p in probas}) == 1:
        oof_proba = np.vstack(probas)
        pred_dim = int(oof_proba.shape[1])
        np.save(output_dir / "oof_proba.npy", oof_proba, allow_pickle=False)
    report = diagnostics(
        pd.concat(vals, ignore_index=True), oof_targets, oof_preds, fold_scores, train_metric, parent,
        discrete_preds=oof_disc, thresholds=chosen_thresholds, pred_dim=pred_dim,
    )
    np.save(output_dir / "oof_preds.npy", oof_preds, allow_pickle=False)
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return {"status": "evaluated", "stage1_metric": stage1_score, "peak_rss_kib": peak_rss,
            "duration_s": time.monotonic() - started, **report}


def smoke_test(solution: Path, sample_dir: Path, *, timeout_s: float, scratch_dir: Path,
               num_threads: int = 2) -> None:
    run_candidate(
        solution, pd.read_pickle(sample_dir / "train.pkl"), pd.read_pickle(sample_dir / "val.pkl"),
        None, timeout_s=timeout_s, scratch_dir=scratch_dir, num_threads=num_threads,
    )
