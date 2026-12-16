"""Score the private holdout or export the official competition submission."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autoresearch.config import DEFAULT_ENSEMBLE_MAX_MEMBERS, DEFAULT_ENSEMBLE_MIN_WEIGHT
from autoresearch.stacking import fit_ridge_meta

from .evaluate import ValidationData, _evaluate_log_convex_ensemble, rmsle, run_candidate
from .prepare_data import elapsed_time, read_trips


def _load_final_inputs(prepared: Path, raw_dir: Path,
                       private_dir: Path) -> tuple[Path, pd.DataFrame, np.ndarray | None, str]:
    train_path = (prepared / "train.pkl").resolve()
    train_ids = pd.read_pickle(train_path)["TRIP_ID"]
    targets = None
    synthetic = json.loads((prepared / "metadata.json").read_text())["synthetic"]
    if private_dir.exists():
        test = pd.read_pickle(private_dir / "test.pkl")
        targets = np.load(private_dir / "targets.npy", allow_pickle=False)
        source = "private_test"
    elif synthetic:
        raise FileNotFoundError("Synthetic campaign requires the prepared private_test holdout")
    else:
        test = read_trips(raw_dir / "test.csv")
        if len(test) != 320:
            raise ValueError(f"Official test.csv must contain 320 rows, received {len(test)}")
        source = "kaggle"
    if len(test) == 0 or not test["TRIP_ID"].is_unique or test["TRIP_ID"].isna().any():
        raise ValueError("Final test requires non-empty, unique trip IDs")
    if test["TRIP_ID"].isin(train_ids).any():
        raise ValueError("Final test contains training trip IDs")
    return train_path, test, targets, source


def _write_submission(output: Path, test: pd.DataFrame, estimates: np.ndarray) -> None:
    submission = pd.DataFrame({"TRIP_ID": test["TRIP_ID"].to_numpy(), "TRAVEL_TIME": estimates})
    submission.to_csv(output / ".submission.tmp", index=False)
    (output / ".submission.tmp").replace(output / "submission.csv")


def _predict_test_5fold_bagging(
    solution: Path,
    data: ValidationData,
    test: pd.DataFrame,
    output: Path,
    *,
    timeout_s: float,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> tuple[np.ndarray, int]:
    """Train on each prepared CV fold and average test predictions in log1p space (RMSLE-aligned)."""
    per_member_budget = max(float(timeout_s) * 1.5, float(timeout_s))
    started = time.monotonic()
    min_elapsed = elapsed_time(test)
    fold_log_preds: list[np.ndarray] = []
    peak_rss = 0
    for fold_idx, (val, _) in enumerate(data.folds):
        train_path, _, _ = data.fold_inputs(fold_idx)
        remaining = per_member_budget - (time.monotonic() - started)
        _, test_preds, rss = run_candidate(
            solution,
            None,
            val,
            test,
            timeout_s=remaining,
            scratch_dir=output,
            train_path=train_path,
            num_threads=num_threads,
            gpu_mem_fraction=gpu_mem_fraction,
        )
        assert test_preds is not None
        violations = int((test_preds < min_elapsed).sum())
        if violations:
            raise ValueError(f"Fold {fold_idx} estimates violate elapsed time for {violations} trips")
        peak_rss = max(peak_rss, rss)
        fold_log_preds.append(np.log1p(test_preds))
    mean_log = np.mean(np.column_stack(fold_log_preds), axis=1)
    bagged = np.maximum(np.expm1(mean_log), min_elapsed)
    return bagged, peak_rss


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, num_threads: int = 4) -> dict:
    _, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    val_data = ValidationData(prepared)
    try:
        bagging_folds = len(val_data.folds)
        estimates, rss = _predict_test_5fold_bagging(
            solution, val_data, test, output, timeout_s=timeout_s, num_threads=num_threads,
        )
    finally:
        val_data.close()
    results = {
        "source": source,
        "mode": "single",
        "bagging_folds": bagging_folds,
        "rows": len(test),
        "peak_rss_kib": rss,
    }
    if targets is not None:
        results["primary_metric"] = rmsle(targets, estimates)
    _write_submission(output, test, estimates)
    return results


def final_test_ensemble(candidates: list[dict], prepared: Path, output: Path, *, raw_dir: Path,
                        private_dir: Path, timeout_s: float,
                        min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
                        max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
                        num_threads: int = 4) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    cutoffs = json.loads((prepared / "metadata.json").read_text())["cutoffs"]
    fold_targets = [
        np.load(prepared / f"targets_{index}.npy", allow_pickle=False) for index in range(len(cutoffs))
    ]
    oof_targets = np.concatenate(fold_targets)
    eval_candidates = []
    cand_by_id: dict[int, dict] = {}
    oof_log_by_id: dict[int, np.ndarray] = {}
    for cand in candidates:
        oof = np.load(cand["oof_path"], allow_pickle=False).astype(np.float64)
        if oof.shape != oof_targets.shape:
            raise ValueError(f"Candidate {cand['program_id']} OOF shape {oof.shape} != {oof_targets.shape}")
        pid = int(cand["program_id"])
        eval_candidates.append({"program_id": pid, "oof": oof})
        cand_by_id[pid] = cand
        oof_log_by_id[pid] = np.log1p(oof)

    ens = _evaluate_log_convex_ensemble(
        oof_targets, [len(t) for t in fold_targets], eval_candidates,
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

    _, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    min_elapsed = elapsed_time(test)
    member_log_preds = []
    peak_rss = 0
    val_data = ValidationData(prepared)
    try:
        bagging_folds = len(val_data.folds)
        for member in kept:
            try:
                estimates, rss = _predict_test_5fold_bagging(
                    member["solution_path"], val_data, test, output,
                    timeout_s=timeout_s, num_threads=num_threads,
                )
            except ValueError as exc:
                raise ValueError(f"Ensemble member {member['program_id']}: {exc}") from exc
            peak_rss = max(peak_rss, rss)
            member_log_preds.append(np.log1p(estimates))
    finally:
        val_data.close()

    if method == "ridge_stacking":
        alpha = float(ens.extra.get("ridge_alpha", 10.0))
        x_oof = np.column_stack([oof_log_by_id[pid] for pid in kept_ids])
        x_test = np.column_stack(member_log_preds)
        blended_log, _ = fit_ridge_meta(x_oof, np.log1p(oof_targets), x_test, alpha, need_loo=False)
    else:
        blended_log = np.column_stack(member_log_preds) @ weights

    blended = np.maximum(np.expm1(blended_log), min_elapsed)
    results = {
        "source": source,
        "mode": "ensemble",
        "ensemble_method": method,
        "bagging_folds": bagging_folds,
        "rows": len(test),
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
        results["primary_metric"] = rmsle(targets, blended)
    _write_submission(output, test, blended)
    return results
