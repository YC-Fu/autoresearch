"""Score the private holdout or export the official Prudential submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import (
    _BLEND_MEAN,
    _BLEND_STD,
    DEFAULT_THRESHOLDS,
    _apply_thresholds,
    _evaluate_blend_oof,
    _evaluate_qwk_ensemble,
    _fast_qwk_discrete,
    _fit_thresholds,
    _prep_sorted_prefix,
    _qwk_from_prefix,
    _select_qwk_ensemble,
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
                        private_dir: Path, timeout_s: float, min_weight: float = 0.05,
                        max_members: int = 5) -> dict:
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

    ens = _evaluate_qwk_ensemble(
        oof_targets, fold_ids, n_folds, eval_candidates,
        min_weight=min_weight, max_members=max_members,
    )
    kept_ids = list(ens.weights.keys())
    kept = [cand_by_id[pid] for pid in kept_ids]
    weights = np.array([ens.weights[pid] for pid in kept_ids], dtype=np.float64)
    chosen_thresholds = ens.extra.get("thresholds_raw")
    used_standardized = bool(ens.extra.get("standardized", False))
    member_stats: dict[int, dict[str, float]] = ens.extra.get("member_stats", {})

    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    member_preds = []
    peak_rss = 0
    for member in kept:
        _, estimates, rss = run_candidate(
            member["solution_path"], None, test.iloc[:1], test, timeout_s=timeout_s,
            scratch_dir=output, train_path=train_path,
        )
        peak_rss = max(peak_rss, rss)
        est = validate_predictions(estimates, len(test))
        if used_standardized:
            stats = member_stats.get(int(member["program_id"]), {})
            std = float(stats.get("std", 0.0))
            mean = float(stats.get("mean", 0.0))
            if std > 1e-8:
                est = (est - mean) / std * _BLEND_STD + _BLEND_MEAN
        member_preds.append(est)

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
        "single_winner_oof_metric": ens.best_single_metric,
        "ensemble_oof_metric": ens.ensemble_metric,
        "standardized_blend": used_standardized,
        "thresholds": [round(float(t), 5) for t in chosen_thresholds] if chosen_thresholds is not None else None,
        "members": [
            {
                "program_id": int(member["program_id"]),
                "island": member["island"],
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
