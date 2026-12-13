"""Score the private holdout or export the official Prudential submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import discretize_predictions, qwk, run_candidate
from .prepare_data import ID_COL, TARGET, read_applicants


DEFAULT_THRESHOLDS = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], dtype=np.float64)
_QWK_WEIGHTS = np.square(np.subtract.outer(np.arange(8), np.arange(8))).astype(np.float64)


def _load_final_inputs(prepared: Path, raw_dir: Path,
                       private_dir: Path) -> tuple[Path, pd.DataFrame, np.ndarray | None, str]:
    train_path = (prepared / "train.pkl").resolve()
    train_ids = pd.read_pickle(train_path)[ID_COL]
    targets = None
    synthetic = json.loads((prepared / "metadata.json").read_text())["synthetic"]
    if private_dir.exists():
        test = pd.read_pickle(private_dir / "test.pkl")
        targets = np.load(private_dir / "targets.npy", allow_pickle=False)
        source = "private_test"
    elif synthetic:
        raise FileNotFoundError("Synthetic campaign requires the prepared private_test holdout")
    else:
        test = read_applicants(raw_dir / "test.csv", labeled=False)
        if len(test) != 19_765:
            raise ValueError(f"Official test.csv must contain 19765 rows, received {len(test)}")
        source = "kaggle"
    if len(test) == 0 or not test[ID_COL].is_unique or test[ID_COL].isna().any():
        raise ValueError("Final test requires non-empty, unique applicant IDs")
    if test[ID_COL].isin(train_ids).any():
        raise ValueError("Final test contains training applicant IDs")
    return train_path, test, targets, source


def _write_submission(output: Path, test: pd.DataFrame, responses: np.ndarray) -> None:
    classes = discretize_predictions(responses)
    submission = pd.DataFrame({ID_COL: test[ID_COL].to_numpy(dtype=np.int64), TARGET: classes})
    submission.to_csv(output / ".submission.tmp", index=False)
    (output / ".submission.tmp").replace(output / "submission.csv")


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
    y_true_zero = np.asarray(oof_targets, dtype=np.int64) - 1
    sorted_preds, cum, hist_t, n = _prep_sorted_prefix(oof_preds, y_true_zero)
    if n <= 0.0:
        return DEFAULT_THRESHOLDS.copy(), 0.0

    # Compare default midpoints and empirical target-CDF quantiles (affine-invariant).
    cum_freq = np.clip(np.cumsum(hist_t)[:-1] / n, 1e-6, 1.0 - 1e-6)
    q_init = np.clip(np.quantile(sorted_preds, cum_freq), 1.0, 8.0)
    for k in range(1, 7):
        if q_init[k] <= q_init[k - 1] + 1e-4:
            q_init[k] = min(8.0, q_init[k - 1] + 1e-4)

    thresholds = DEFAULT_THRESHOLDS.copy()
    best_score = _qwk_from_prefix(sorted_preds, cum, hist_t, n, thresholds)
    q_score = _qwk_from_prefix(sorted_preds, cum, hist_t, n, q_init)
    if q_score > best_score:
        thresholds, best_score = q_init.copy(), q_score

    for step in (0.40, 0.15, 0.05, 0.015, 0.004):
        for _ in range(2):
            changed = False
            for k in range(7):
                lo = 1.0 if k == 0 else thresholds[k - 1] + 1e-4
                hi = 8.0 if k == 6 else thresholds[k + 1] - 1e-4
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


def _evaluate_blend_oof(blended_oof: np.ndarray, oof_targets: np.ndarray,
                        fold_ids: np.ndarray, n_folds: int) -> tuple[float, np.ndarray | None]:
    default_qwk = float(qwk(oof_targets, blended_oof))
    if n_folds >= 2:
        cv_preds = np.empty_like(oof_targets)
        fold_thresholds = []
        for fold_idx in range(n_folds):
            train_mask = fold_ids != fold_idx
            val_mask = ~train_mask
            if not np.any(train_mask) or not np.any(val_mask):
                continue
            th, _ = _fit_thresholds(blended_oof[train_mask], oof_targets[train_mask])
            fold_thresholds.append(th)
            cv_preds[val_mask] = _apply_thresholds(blended_oof[val_mask], th)
        if len(fold_thresholds) == n_folds:
            fitted_qwk = float(qwk(oof_targets, cv_preds))
            chosen = np.sort(np.mean(fold_thresholds, axis=0))
        else:
            chosen, fitted_qwk = _fit_thresholds(blended_oof, oof_targets)
    else:
        chosen, fitted_qwk = _fit_thresholds(blended_oof, oof_targets)
    if fitted_qwk > default_qwk + 1e-6:
        return float(fitted_qwk), chosen
    return default_qwk, None


def _select_qwk_ensemble(
    oof_matrix: np.ndarray,
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    *,
    min_weight: float = 0.05,
    min_gain: float = 1e-4,
) -> tuple[list[int], np.ndarray, float, np.ndarray | None, list[float], int, float]:
    """Sorted-init monotone simplex search optimizing nested-CV QWK."""
    n_models = oof_matrix.shape[1]
    single_scores = [float(qwk(oof_targets, oof_matrix[:, i])) for i in range(n_models)]
    order = [int(i) for i in np.argsort(single_scores)[::-1]]
    best_single_idx = order[0]
    best_single_oof = float(single_scores[best_single_idx])

    weights = np.zeros(n_models, dtype=np.float64)
    weights[best_single_idx] = 1.0
    init_score, init_thresholds = _evaluate_blend_oof(
        oof_matrix[:, best_single_idx], oof_targets, fold_ids, n_folds,
    )
    if init_score > best_single_oof + 1e-6:
        best_score, best_thresholds = init_score, init_thresholds
    else:
        best_score, best_thresholds = best_single_oof, None

    if n_models > 1:
        # Sorted ensemble initialization: compare equal-weight top-k blends against best single.
        for k in range(2, n_models + 1):
            if 1.0 / k < min_weight - 1e-12:
                break
            cand_w = np.zeros(n_models, dtype=np.float64)
            cand_w[order[:k]] = 1.0 / k
            score, thresholds = _evaluate_blend_oof(oof_matrix @ cand_w, oof_targets, fold_ids, n_folds)
            if score > best_score + min_gain:
                best_score, best_thresholds, weights = score, thresholds, cand_w

        # Monotone simplex coordinate ascent with backward drop (never accepts worsening moves).
        for step in (0.50, 0.25, 0.125, 0.0625):
            if step < min_weight - 1e-12:
                continue
            for _ in range(4):
                best_move: tuple[float, np.ndarray | None, np.ndarray] | None = None
                for i in range(n_models):
                    cand_w = weights * (1.0 - step)
                    cand_w[i] += step
                    if np.any((cand_w > 0.0) & (cand_w < min_weight - 1e-12)):
                        continue
                    score, thresholds = _evaluate_blend_oof(oof_matrix @ cand_w, oof_targets, fold_ids, n_folds)
                    if score > best_score + min_gain and (best_move is None or score > best_move[0]):
                        best_move = (score, thresholds, cand_w)
                active = [i for i in range(n_models) if weights[i] > 0.0]
                if len(active) > 1:
                    for i in active:
                        cand_w = weights.copy()
                        cand_w[i] = 0.0
                        cand_w /= float(cand_w.sum())
                        score, thresholds = _evaluate_blend_oof(oof_matrix @ cand_w, oof_targets, fold_ids, n_folds)
                        if score >= best_score and (best_move is None or score > best_move[0]):
                            best_move = (score, thresholds, cand_w)
                if best_move is None:
                    break
                best_score, best_thresholds, weights = best_move

    keep_idx = [int(i) for i in range(n_models) if weights[i] > 0.0]
    final_weights = weights[keep_idx]
    final_weights /= float(final_weights.sum())
    if best_score < best_single_oof:
        return (
            [best_single_idx],
            np.array([1.0], dtype=np.float64),
            best_single_oof,
            None,
            single_scores,
            best_single_idx,
            best_single_oof,
        )
    return keep_idx, final_weights, float(best_score), best_thresholds, single_scores, best_single_idx, best_single_oof


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float) -> dict:
    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    _, estimates, rss = run_candidate(
        solution, None, test.iloc[:1], test, timeout_s=timeout_s,
        scratch_dir=output, train_path=train_path,
    )
    responses = discretize_predictions(estimates)
    results = {"source": source, "mode": "single", "rows": len(test), "peak_rss_kib": rss}
    if targets is not None:
        results["primary_metric"] = qwk(targets, responses)
    _write_submission(output, test, responses)
    return results


def final_test_ensemble(candidates: list[dict], prepared: Path, output: Path, *, raw_dir: Path,
                        private_dir: Path, timeout_s: float, min_weight: float = 0.05) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    n_folds = int(json.loads((prepared / "metadata.json").read_text())["n_folds"])
    fold_targets = [
        np.load(prepared / f"targets_{index}.npy", allow_pickle=False).astype(np.int64)
        for index in range(n_folds)
    ]
    oof_targets = np.concatenate(fold_targets)
    fold_ids = np.concatenate([
        np.full(len(targets_fold), index, dtype=np.int64)
        for index, targets_fold in enumerate(fold_targets)
    ])

    oof_cols = []
    for cand in candidates:
        oof = np.clip(np.load(cand["oof_path"], allow_pickle=False).astype(np.float64), 1.0, 8.0)
        if oof.shape != oof_targets.shape:
            raise ValueError(f"Candidate {cand['program_id']} OOF shape {oof.shape} != {oof_targets.shape}")
        oof_cols.append(oof)
    oof_matrix = np.column_stack(oof_cols)
    keep_idx, weights, ensemble_oof, chosen_thresholds, single_scores, _, best_single_oof = _select_qwk_ensemble(
        oof_matrix, oof_targets, fold_ids, n_folds, min_weight=min_weight,
    )
    kept = [candidates[i] for i in keep_idx]

    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    member_preds = []
    peak_rss = 0
    for member in kept:
        _, estimates, rss = run_candidate(
            member["solution_path"], None, test.iloc[:1], test, timeout_s=timeout_s,
            scratch_dir=output, train_path=train_path,
        )
        peak_rss = max(peak_rss, rss)
        member_preds.append(np.clip(estimates, 1.0, 8.0))

    blended_test = np.column_stack(member_preds) @ weights
    if chosen_thresholds is not None:
        responses = _apply_thresholds(blended_test, chosen_thresholds)
    else:
        responses = discretize_predictions(blended_test)

    results = {
        "source": source,
        "mode": "ensemble",
        "rows": len(test),
        "peak_rss_kib": peak_rss,
        "single_winner_oof_metric": best_single_oof,
        "ensemble_oof_metric": ensemble_oof,
        "thresholds": [round(float(t), 5) for t in chosen_thresholds] if chosen_thresholds is not None else None,
        "members": [
            {
                "program_id": int(member["program_id"]),
                "island": member["island"],
                "weight": round(float(weight), 6),
                "oof_metric": float(single_scores[idx]),
            }
            for idx, member, weight in zip(keep_idx, kept, weights, strict=True)
        ],
    }
    if targets is not None:
        results["primary_metric"] = qwk(targets, responses)
    _write_submission(output, test, responses)
    return results
