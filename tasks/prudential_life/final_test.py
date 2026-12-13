"""Score the private holdout or export the official Prudential submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import (
    DEFAULT_THRESHOLDS,
    _apply_thresholds,
    _fast_qwk_discrete,
    _fit_thresholds,
    _prep_sorted_prefix,
    _qwk_from_prefix,
    discretize_predictions,
    nested_cv_qwk,
    qwk,
    run_candidate,
)
from .prepare_data import ID_COL, TARGET, read_applicants
from .worker import validate_predictions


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


def _evaluate_blend_oof(blended_oof: np.ndarray, oof_targets: np.ndarray,
                        fold_ids: np.ndarray, n_folds: int) -> tuple[float, np.ndarray | None]:
    score, _, _, chosen = nested_cv_qwk(blended_oof, oof_targets, fold_ids, n_folds)
    return float(score), chosen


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
    single_evals = [_evaluate_blend_oof(oof_matrix[:, i], oof_targets, fold_ids, n_folds) for i in range(n_models)]
    single_scores = [float(score) for score, _ in single_evals]
    order = [int(i) for i in np.argsort(single_scores)[::-1]]
    best_single_idx = order[0]
    best_single_oof, best_single_thresholds = single_evals[best_single_idx]

    weights = np.zeros(n_models, dtype=np.float64)
    weights[best_single_idx] = 1.0
    best_score, best_thresholds = float(best_single_oof), best_single_thresholds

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
            best_single_thresholds,
            single_scores,
            best_single_idx,
            best_single_oof,
        )
    return keep_idx, final_weights, float(best_score), best_thresholds, single_scores, best_single_idx, best_single_oof


def _load_oof_layout(prepared: Path) -> tuple[int, np.ndarray, np.ndarray]:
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
    return n_folds, oof_targets, fold_ids


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, oof_path: Path | None = None) -> dict:
    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    _, estimates, rss = run_candidate(
        solution, None, test.iloc[:1], test, timeout_s=timeout_s,
        scratch_dir=output, train_path=train_path,
    )
    chosen_thresholds = None
    if oof_path is not None and Path(oof_path).is_file():
        n_folds, oof_targets, fold_ids = _load_oof_layout(prepared)
        oof = validate_predictions(np.load(oof_path, allow_pickle=False), len(oof_targets))
        _, chosen_thresholds = _evaluate_blend_oof(oof, oof_targets, fold_ids, n_folds)
    if chosen_thresholds is not None:
        responses = _apply_thresholds(estimates, chosen_thresholds)
    else:
        responses = discretize_predictions(estimates)
    results = {
        "source": source,
        "mode": "single",
        "rows": len(test),
        "peak_rss_kib": rss,
        "thresholds": [round(float(t), 5) for t in chosen_thresholds] if chosen_thresholds is not None else None,
    }
    if targets is not None:
        results["primary_metric"] = qwk(targets, responses)
    _write_submission(output, test, responses)
    return results


def final_test_ensemble(candidates: list[dict], prepared: Path, output: Path, *, raw_dir: Path,
                        private_dir: Path, timeout_s: float, min_weight: float = 0.05) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    n_folds, oof_targets, fold_ids = _load_oof_layout(prepared)

    oof_cols = []
    for cand in candidates:
        oof = validate_predictions(np.load(cand["oof_path"], allow_pickle=False), len(oof_targets))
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
        member_preds.append(validate_predictions(estimates, len(test)))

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
