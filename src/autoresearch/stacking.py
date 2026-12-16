"""Shared nested-CV Level-2 Ridge stacking and greedy subset selection engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from sklearn.linear_model import Ridge

from autoresearch.config import DEFAULT_ENSEMBLE_MAX_MEMBERS, DEFAULT_ENSEMBLE_MIN_WEIGHT
from autoresearch.metrics import Direction, is_better, signed_improvement


DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 300.0, 1000.0)
_PROBA_EPS = 1e-4

T = TypeVar("T")


@dataclass(frozen=True)
class StackingEval:
    score: float
    oof_pred: np.ndarray
    alpha: float
    weights: dict[int, float]
    fold_artifacts: list[object]


def standardize_train_eval(x_tr: np.ndarray, x_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize meta-features using training-split statistics only."""
    mean = np.mean(x_tr, axis=0)
    std = np.std(x_tr, axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return (x_tr - mean) / std, (x_ev - mean) / std


def fit_ridge_loo(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[Ridge, np.ndarray]:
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


def fit_ridge_meta(
    x_oof: np.ndarray,
    y_oof: np.ndarray,
    x_test: np.ndarray,
    alpha: float,
    *,
    need_loo: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit standardized Level-2 Ridge on full OOF and predict on test meta-features."""
    x_tr_s, x_te_s = standardize_train_eval(x_oof, x_test)
    if need_loo:
        model, y_loo = fit_ridge_loo(x_tr_s, y_oof, alpha)
        return np.asarray(model.predict(x_te_s), dtype=np.float64), y_loo
    model = Ridge(alpha=float(alpha))
    model.fit(x_tr_s, y_oof)
    return np.asarray(model.predict(x_te_s), dtype=np.float64), None


def probability_meta_block(
    pred_1d: np.ndarray,
    proba: np.ndarray | None,
    *,
    valid_cols: tuple[int, ...] = (7, 8),
) -> tuple[np.ndarray, bool]:
    """Build [1D, p, logit(p)] meta-feature block when valid 2D probabilities exist."""
    col = np.asarray(pred_1d, dtype=np.float64).reshape(-1, 1)
    n_rows = col.shape[0]
    if (
        isinstance(proba, np.ndarray)
        and proba.ndim == 2
        and proba.shape[0] == n_rows
        and proba.shape[1] in valid_cols
        and np.isfinite(proba).all()
    ):
        p = proba.astype(np.float64, copy=False)
        p_clip = np.clip(p, _PROBA_EPS, 1.0 - _PROBA_EPS)
        logit = np.log(p_clip / (1.0 - p_clip))
        return np.hstack([col, p, logit]), True
    return col, False


def aggregate_member_weights(
    coef_abs: np.ndarray | None,
    member_slices: list[tuple[int, int, int]],
) -> dict[int, float]:
    """Normalize absolute Ridge coefficient mass into per-member weights."""
    if not member_slices:
        return {}
    if coef_abs is None:
        equal = 1.0 / len(member_slices)
        return {pid: equal for pid, _, _ in member_slices}
    raw = {pid: float(np.sum(coef_abs[s:e])) for pid, s, e in member_slices}
    total = sum(raw.values())
    if total > 1e-12:
        return {pid: val / total for pid, val in raw.items()}
    equal = 1.0 / len(member_slices)
    return {pid: equal for pid, _, _ in member_slices}


def nested_cv_ridge_stacking(
    x_meta: np.ndarray,
    y_ridge: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    member_slices: list[tuple[int, int, int]],
    *,
    direction: Direction,
    score_oof: Callable[[np.ndarray, list[object]], float],
    on_fold: Callable[[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], object] | None = None,
    alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS,
    need_loo: bool = False,
) -> StackingEval | None:
    """Evaluate Level-2 Ridge stacking under strict outer nested CV across a regularization grid."""
    n_rows = len(y_ridge)
    best_score: float | None = None
    best_oof: np.ndarray | None = None
    best_alpha = float(alphas[0])
    best_coef_abs: np.ndarray | None = None
    best_artifacts: list[object] = []

    for alpha in alphas:
        oof_pred = np.empty(n_rows, dtype=np.float64)
        fold_coefs: list[np.ndarray] = []
        fold_artifacts: list[object] = []
        valid = True
        for fold_idx in range(n_folds):
            val_mask = fold_ids == fold_idx
            train_mask = ~val_mask
            if not np.any(train_mask) or not np.any(val_mask):
                valid = False
                break
            x_tr_s, x_va_s = standardize_train_eval(x_meta[train_mask], x_meta[val_mask])
            if need_loo:
                model, y_loo = fit_ridge_loo(x_tr_s, y_ridge[train_mask], alpha)
            else:
                model = Ridge(alpha=float(alpha))
                model.fit(x_tr_s, y_ridge[train_mask])
                y_loo = None
            va_pred = np.asarray(model.predict(x_va_s), dtype=np.float64)
            oof_pred[val_mask] = va_pred
            fold_coefs.append(np.abs(np.asarray(model.coef_, dtype=np.float64)))
            if on_fold is not None:
                fold_artifacts.append(on_fold(fold_idx, train_mask, val_mask, va_pred, y_loo))
        if not valid:
            continue
        score = float(score_oof(oof_pred, fold_artifacts))
        if best_score is None or is_better(score, best_score, direction):
            best_score = score
            best_oof = oof_pred
            best_alpha = float(alpha)
            best_coef_abs = np.mean(fold_coefs, axis=0)
            best_artifacts = fold_artifacts

    if best_score is None or best_oof is None:
        return None
    weights = aggregate_member_weights(best_coef_abs, member_slices)
    return StackingEval(
        score=best_score,
        oof_pred=best_oof,
        alpha=best_alpha,
        weights=weights,
        fold_artifacts=best_artifacts,
    )


def greedy_select_ridge_stacking(
    n_models: int,
    keep_idx: list[int],
    best_single_idx: int,
    *,
    direction: Direction,
    evaluate_subset: Callable[[list[int]], tuple[StackingEval | None, T]],
    max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
    min_gain: float = 1e-4,
) -> tuple[list[int], StackingEval, T] | None:
    """Greedy forward subset selection for Level-2 Ridge stacking with min_weight enforcement."""
    if n_models < 2:
        return None
    cap = max(2, min(n_models, max_members))
    seed_subsets: list[list[int]] = []
    if len(keep_idx) >= 2:
        seed_subsets.append(list(keep_idx[:cap]))
    for j in range(n_models):
        if j != best_single_idx:
            pair = [best_single_idx, j]
            if pair not in seed_subsets:
                seed_subsets.append(pair)

    best_indices: list[int] = []
    best_eval: StackingEval | None = None
    best_payload: T | None = None

    for subset in seed_subsets:
        ev, payload = evaluate_subset(subset)
        if ev is None:
            continue
        if ev.weights and min(ev.weights.values()) < min_weight - 1e-12:
            continue
        if best_eval is None or signed_improvement(ev.score, best_eval.score, direction) > 1e-12:
            best_indices = list(subset)
            best_eval = ev
            best_payload = payload

    if best_eval is None:
        return None

    while len(best_indices) < cap:
        best_add_idx: int | None = None
        best_add_eval = best_eval
        best_add_payload = best_payload
        for j in range(n_models):
            if j in best_indices:
                continue
            ev, payload = evaluate_subset([*best_indices, j])
            if ev is None:
                continue
            if ev.weights and min(ev.weights.values()) < min_weight - 1e-12:
                continue
            if signed_improvement(ev.score, best_add_eval.score, direction) > min_gain:
                best_add_idx = j
                best_add_eval = ev
                best_add_payload = payload
        if best_add_idx is None:
            break
        best_indices.append(best_add_idx)
        best_eval = best_add_eval
        best_payload = best_add_payload

    return best_indices, best_eval, best_payload  # type: ignore[return-value]
