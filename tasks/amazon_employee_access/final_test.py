"""Score the private holdout or export the official Amazon Employee Access submission."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autoresearch.config import DEFAULT_ENSEMBLE_MAX_MEMBERS, DEFAULT_ENSEMBLE_MIN_WEIGHT
from autoresearch.stacking import fit_ridge_meta

from .evaluate import (
    ValidationData,
    _build_stacking_features,
    _evaluate_auc_ensemble,
    _score_meta_block,
    roc_auc,
    run_candidate,
    to_probability_scale,
)
from .prepare_data import (
    FEATURE_COLUMNS,
    SUBMISSION_ID_COL,
    SUBMISSION_TARGET_COL,
    TEST_ID_COL,
    read_requests,
)
from .worker import validate_predictions


def _load_final_inputs(
    prepared: Path, raw_dir: Path, private_dir: Path
) -> tuple[pd.DataFrame, pd.Series, np.ndarray | None, str]:
    targets = None
    synthetic = json.loads((prepared / "metadata.json").read_text())["synthetic"]
    if private_dir.exists():
        test = pd.read_pickle(private_dir / "test.pkl")
        targets = np.load(private_dir / "targets.npy", allow_pickle=False)
        source = "private_test"
    elif synthetic:
        raise FileNotFoundError("Synthetic campaign requires the prepared private_test holdout")
    else:
        test = read_requests(raw_dir / "test.csv", labeled=False)
        if len(test) != 58_921:
            raise ValueError(f"Official test.csv must contain 58921 rows, received {len(test)}")
        source = "kaggle"
    if len(test) == 0 or not test[TEST_ID_COL].is_unique or test[TEST_ID_COL].isna().any():
        raise ValueError("Final test requires non-empty, unique test IDs")
    test_ids = test[TEST_ID_COL].reset_index(drop=True)
    test_features = test[FEATURE_COLUMNS].reset_index(drop=True)
    return test_features, test_ids, targets, source


def _write_submission(output: Path, test_ids: pd.Series, scores: np.ndarray) -> None:
    probs = to_probability_scale(validate_predictions(scores, len(test_ids)))
    submission = pd.DataFrame(
        {
            SUBMISSION_ID_COL: test_ids.to_numpy(dtype=np.int64),
            SUBMISSION_TARGET_COL: probs,
        }
    )
    tmp = output / ".submission.tmp"
    submission.to_csv(tmp, index=False)
    tmp.replace(output / "submission.csv")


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
    test_features: pd.DataFrame,
    output: Path,
    *,
    timeout_s: float,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> tuple[np.ndarray, int]:
    per_member_budget = max(float(timeout_s) * 1.5, float(timeout_s))
    started = time.monotonic()
    fold_preds: list[np.ndarray] = []
    peak_rss = 0
    for fold_idx, (val, _) in enumerate(data.folds):
        train_path, _, _ = data.fold_inputs(fold_idx)
        remaining = per_member_budget - (time.monotonic() - started)
        _, test_preds, rss = run_candidate(
            solution, None, val, test_features,
            timeout_s=remaining, scratch_dir=output, train_path=train_path,
            num_threads=num_threads, gpu_mem_fraction=gpu_mem_fraction,
        )
        peak_rss = max(peak_rss, rss)
        fold_preds.append(validate_predictions(test_preds, len(test_features)))
    return np.mean(np.column_stack(fold_preds), axis=1), peak_rss


def final_test(
    solution: Path,
    prepared: Path,
    output: Path,
    *,
    raw_dir: Path,
    private_dir: Path,
    timeout_s: float,
    oof_path: Path | None = None,
    num_threads: int = 4,
) -> dict:
    del oof_path
    test_features, test_ids, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    val_data = ValidationData(prepared)
    try:
        n_folds = val_data.n_folds
        estimates, rss = _predict_test_5fold_bagging(
            solution, val_data, test_features, output, timeout_s=timeout_s, num_threads=num_threads,
        )
    finally:
        val_data.close()
    results: dict[str, object] = {
        "source": source,
        "mode": "single",
        "bagging_folds": n_folds,
        "rows": len(test_features),
        "peak_rss_kib": rss,
    }
    if targets is not None:
        results["primary_metric"] = roc_auc(targets, estimates)
    _write_submission(output, test_ids, estimates)
    return results


def final_test_ensemble(
    candidates: list[dict],
    prepared: Path,
    output: Path,
    *,
    raw_dir: Path,
    private_dir: Path,
    timeout_s: float,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
    max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
    num_threads: int = 4,
) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    n_folds, oof_targets, fold_ids = _load_oof_layout(prepared)

    eval_candidates = []
    cand_by_id: dict[int, dict] = {}
    for cand in candidates:
        oof = validate_predictions(np.load(cand["oof_path"], allow_pickle=False), len(oof_targets))
        pid = int(cand["program_id"])
        eval_candidates.append({"program_id": pid, "oof": oof})
        cand_by_id[pid] = cand

    ens = _evaluate_auc_ensemble(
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
    member_stats: dict[int, dict[str, float]] = ens.extra.get("member_stats", {})

    test_features, test_ids, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    member_preds: list[np.ndarray] = []
    peak_rss = 0
    val_data = ValidationData(prepared)
    try:
        bagging_folds = val_data.n_folds
        for member in kept:
            estimates, rss = _predict_test_5fold_bagging(
                member["solution_path"], val_data, test_features, output,
                timeout_s=timeout_s, num_threads=num_threads,
            )
            peak_rss = max(peak_rss, rss)
            member_preds.append(validate_predictions(estimates, len(test_features)))
    finally:
        val_data.close()

    if method == "ridge_stacking":
        alpha = float(ens.extra.get("ridge_alpha", 10.0))
        logit_ids = {int(pid) for pid in ens.extra.get("logit_ids", [])}
        id_to_eval_idx = {int(c["program_id"]): i for i, c in enumerate(eval_candidates)}
        sel_indices = [id_to_eval_idx[pid] for pid in kept_ids]
        x_oof, _, _ = _build_stacking_features(eval_candidates, len(oof_targets), sel_indices)
        x_test = np.hstack([_score_meta_block(est, pid in logit_ids) for pid, est in zip(kept_ids, member_preds, strict=True)])
        blended_test, _ = fit_ridge_meta(x_oof, oof_targets.astype(np.float64), x_test, alpha, need_loo=False)
    elif len(kept) > 1:
        scaled = []
        for member, est in zip(kept, member_preds, strict=True):
            stats = member_stats.get(int(member["program_id"]), {})
            mean = float(stats.get("mean", 0.0))
            std = float(stats.get("std", 0.0))
            scaled.append((est - mean) / std if std > 1e-8 else np.zeros_like(est))
        blended_test = np.column_stack(scaled) @ weights
    else:
        blended_test = member_preds[0]

    results: dict[str, object] = {
        "source": source,
        "mode": "ensemble",
        "ensemble_method": method,
        "bagging_folds": bagging_folds,
        "rows": len(test_features),
        "peak_rss_kib": peak_rss,
        "single_winner_oof_metric": ens.best_single_metric,
        "ensemble_oof_metric": ens.ensemble_metric,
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
        results["primary_metric"] = roc_auc(targets, blended_test)
    _write_submission(output, test_ids, blended_test)
    return results
