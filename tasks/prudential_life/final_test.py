"""Score the private holdout or export the official Prudential submission."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autoresearch.config import DEFAULT_ENSEMBLE_MAX_MEMBERS, DEFAULT_ENSEMBLE_MIN_WEIGHT
from autoresearch.stacking import fit_ridge_meta, probability_meta_block

from .evaluate import (
    _BLEND_MEAN,
    _BLEND_STD,
    ValidationData,
    _apply_thresholds,
    _build_stacking_features,
    _evaluate_blend_oof,
    _evaluate_qwk_ensemble,
    _fit_thresholds,
    discretize_predictions,
    qwk,
    run_candidate_full,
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


def _predict_test_5fold_bagging(
    solution: Path,
    data: ValidationData,
    test: pd.DataFrame,
    output: Path,
    *,
    timeout_s: float,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Train on each prepared CV fold and average 1D test predictions + optional 2D probabilities."""
    per_member_budget = max(float(timeout_s) * 1.5, float(timeout_s))
    started = time.monotonic()
    fold_preds: list[np.ndarray] = []
    fold_probas: list[np.ndarray] = []
    peak_rss = 0
    for fold_idx, (val, _) in enumerate(data.folds):
        train_path, _, _ = data.fold_inputs(fold_idx)
        remaining = per_member_budget - (time.monotonic() - started)
        _, test_preds, _, test_proba, rss = run_candidate_full(
            solution, None, val, test,
            timeout_s=remaining, scratch_dir=output, train_path=train_path,
            num_threads=num_threads, gpu_mem_fraction=gpu_mem_fraction,
        )
        peak_rss = max(peak_rss, rss)
        fold_preds.append(validate_predictions(test_preds, len(test)))
        if test_proba is not None:
            fold_probas.append(test_proba)
    mean_preds = np.mean(np.column_stack(fold_preds), axis=1)
    mean_proba = None
    if len(fold_probas) == len(data.folds) and len({p.shape for p in fold_probas}) == 1:
        mean_proba = np.mean(np.stack(fold_probas, axis=0), axis=0)
    return mean_preds, mean_proba, peak_rss


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, oof_path: Path | None = None, num_threads: int = 4) -> dict:
    _, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    val_data = ValidationData(prepared)
    try:
        n_folds = val_data.n_folds
        estimates, _, rss = _predict_test_5fold_bagging(
            solution, val_data, test, output, timeout_s=timeout_s, num_threads=num_threads,
        )
    finally:
        val_data.close()
    chosen_thresholds = None
    if oof_path is not None and Path(oof_path).is_file():
        oof_n_folds, oof_targets, fold_ids = _load_oof_layout(prepared)
        oof = validate_predictions(np.load(oof_path, allow_pickle=False), len(oof_targets))
        _, chosen_thresholds = _evaluate_blend_oof(oof, oof_targets, fold_ids, oof_n_folds)
    if chosen_thresholds is not None:
        responses = _apply_thresholds(estimates, chosen_thresholds)
    else:
        responses = discretize_predictions(estimates)
    results = {
        "source": source,
        "mode": "single",
        "bagging_folds": n_folds,
        "rows": len(test),
        "peak_rss_kib": rss,
        "thresholds": [round(float(t), 5) for t in chosen_thresholds] if chosen_thresholds is not None else None,
    }
    if targets is not None:
        results["primary_metric"] = qwk(targets, responses)
    _write_submission(output, test, responses)
    return results


def final_test_ensemble(candidates: list[dict], prepared: Path, output: Path, *, raw_dir: Path,
                        private_dir: Path, timeout_s: float, min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
                        max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS, num_threads: int = 4) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    n_folds, oof_targets, fold_ids = _load_oof_layout(prepared)

    eval_candidates = []
    cand_by_id: dict[int, dict] = {}
    for cand in candidates:
        oof = validate_predictions(np.load(cand["oof_path"], allow_pickle=False), len(oof_targets))
        pid = int(cand["program_id"])
        oof_proba = None
        proba_path = cand.get("oof_proba_path")
        if proba_path and Path(proba_path).is_file():
            oof_proba = np.load(proba_path, allow_pickle=False).astype(np.float64)
        eval_candidates.append({"program_id": pid, "oof": oof, "oof_proba": oof_proba})
        cand_by_id[pid] = cand

    ens = _evaluate_qwk_ensemble(
        oof_targets, fold_ids, n_folds, eval_candidates,
        min_weight=min_weight, max_members=max_members,
    )
    method = str(ens.extra.get("method", "linear_blend"))
    kept_ids = (
        [int(pid) for pid in ens.extra.get("stack_member_ids", [])]
        if method == "ridge_stacking"
        else list(ens.weights.keys())
    )
    kept = [cand_by_id[pid] for pid in kept_ids]
    weights = np.array([ens.weights[pid] for pid in kept_ids], dtype=np.float64)
    chosen_thresholds = ens.extra.get("thresholds_raw")
    used_standardized = bool(ens.extra.get("standardized", False))
    member_stats: dict[int, dict[str, float]] = ens.extra.get("member_stats", {})

    _, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    member_preds: list[np.ndarray] = []
    member_probas: dict[int, np.ndarray | None] = {}
    peak_rss = 0
    val_data = ValidationData(prepared)
    try:
        bagging_folds = val_data.n_folds
        for member in kept:
            pid = int(member["program_id"])
            estimates, test_proba, rss = _predict_test_5fold_bagging(
                member["solution_path"], val_data, test, output,
                timeout_s=timeout_s, num_threads=num_threads,
            )
            peak_rss = max(peak_rss, rss)
            member_preds.append(validate_predictions(estimates, len(test)))
            member_probas[pid] = test_proba
    finally:
        val_data.close()

    if method == "ridge_stacking":
        alpha = float(ens.extra.get("ridge_alpha", 10.0))
        use_proba_ids = set(int(pid) for pid in ens.extra.get("use_proba_ids", []))
        id_to_eval_idx = {int(c["program_id"]): i for i, c in enumerate(eval_candidates)}
        sel_indices = [id_to_eval_idx[pid] for pid in kept_ids]
        x_oof, _, _ = _build_stacking_features(eval_candidates, len(oof_targets), sel_indices)
        test_blocks = []
        for pid, est in zip(kept_ids, member_preds, strict=True):
            proba = member_probas.get(pid) if pid in use_proba_ids else None
            block, _ = probability_meta_block(est, proba, valid_cols=(7, 8))
            test_blocks.append(block)
        x_test = np.hstack(test_blocks)
        blended_test, y_loo = fit_ridge_meta(
            x_oof, oof_targets.astype(np.float64), x_test, alpha, need_loo=chosen_thresholds is None,
        )
        if chosen_thresholds is None and y_loo is not None:
            chosen_thresholds, _ = _fit_thresholds(y_loo, oof_targets)
    else:
        scaled_preds = []
        for member, est in zip(kept, member_preds, strict=True):
            arr = est
            if used_standardized:
                stats = member_stats.get(int(member["program_id"]), {})
                std = float(stats.get("std", 0.0))
                mean = float(stats.get("mean", 0.0))
                if std > 1e-8:
                    arr = (arr - mean) / std * _BLEND_STD + _BLEND_MEAN
            scaled_preds.append(arr)
        blended_test = np.column_stack(scaled_preds) @ weights

    if chosen_thresholds is not None:
        responses = _apply_thresholds(blended_test, chosen_thresholds)
    else:
        responses = discretize_predictions(blended_test)

    results = {
        "source": source,
        "mode": "ensemble",
        "ensemble_method": method,
        "bagging_folds": bagging_folds,
        "rows": len(test),
        "peak_rss_kib": peak_rss,
        "single_winner_oof_metric": ens.best_single_metric,
        "ensemble_oof_metric": ens.ensemble_metric,
        "standardized_blend": used_standardized,
        "thresholds": [round(float(t), 5) for t in chosen_thresholds] if chosen_thresholds is not None else None,
        "members": [
            {
                "program_id": int(member["program_id"]),
                "branch": member.get("branch"),
                "weight": round(float(weight), 6),
                "oof_metric": float(ens.single_metrics[int(member["program_id"])]),
            }
            for member, weight in zip(kept, weights, strict=True)
        ],
    }
    if targets is not None:
        results["primary_metric"] = qwk(targets, responses)
    _write_submission(output, test, responses)
    return results
