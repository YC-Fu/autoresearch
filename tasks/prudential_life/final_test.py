"""Score the private holdout or export the official Prudential submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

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


def _fit_convex_weights(preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
    n_models = preds.shape[1]
    if n_models == 1:
        return np.array([1.0], dtype=np.float64)
    init = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    def loss_and_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        residual = preds @ weights - targets
        loss = float(np.mean(residual ** 2))
        grad = (2.0 / len(targets)) * (preds.T @ residual)
        return loss, grad

    opt = minimize(
        loss_and_grad,
        init,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-12, "maxiter": 200},
    )
    weights = np.clip(opt.x if opt.success else init, 0.0, 1.0)
    total = float(weights.sum())
    return weights / total if total > 0 else init


def _fit_thresholds(oof_preds: np.ndarray, oof_targets: np.ndarray) -> tuple[np.ndarray, float]:
    y_true_zero = np.asarray(oof_targets, dtype=np.int64) - 1

    def objective(raw: np.ndarray) -> float:
        thresholds = np.sort(np.clip(raw, 1.0, 8.0))
        y_pred_zero = np.digitize(oof_preds, thresholds)
        return -_fast_qwk_discrete(y_true_zero, y_pred_zero)

    opt = minimize(
        objective,
        DEFAULT_THRESHOLDS.copy(),
        method="Powell",
        options={"maxiter": 300, "xtol": 1e-4, "ftol": 1e-6},
    )
    thresholds = np.sort(np.clip(opt.x, 1.0, 8.0))
    score = qwk(oof_targets, _apply_thresholds(oof_preds, thresholds))
    return thresholds, score


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, use_docker: bool, docker_image: str) -> dict:
    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    _, estimates, rss = run_candidate(
        solution, None, test.iloc[:1], test, timeout_s=timeout_s, use_docker=use_docker,
        docker_image=docker_image, scratch_dir=output, train_path=train_path,
    )
    responses = discretize_predictions(estimates)
    results = {"source": source, "mode": "single", "rows": len(test), "peak_rss_kib": rss}
    if targets is not None:
        results["primary_metric"] = qwk(targets, responses)
    _write_submission(output, test, responses)
    return results


def final_test_ensemble(candidates: list[dict], prepared: Path, output: Path, *, raw_dir: Path,
                        private_dir: Path, timeout_s: float, use_docker: bool, docker_image: str,
                        min_weight: float = 0.05) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    n_folds = int(json.loads((prepared / "metadata.json").read_text())["n_folds"])
    oof_targets = np.concatenate([
        np.load(prepared / f"targets_{index}.npy", allow_pickle=False) for index in range(n_folds)
    ]).astype(np.int64)
    oof_targets_f = oof_targets.astype(np.float64)

    oof_cols = []
    for cand in candidates:
        oof = np.clip(np.load(cand["oof_path"], allow_pickle=False).astype(np.float64), 1.0, 8.0)
        if oof.shape != oof_targets.shape:
            raise ValueError(f"Candidate {cand['program_id']} OOF shape {oof.shape} != {oof_targets.shape}")
        oof_cols.append(oof)
    oof_matrix = np.column_stack(oof_cols)
    single_scores = [qwk(oof_targets, col) for col in oof_cols]
    best_single_idx = int(np.argmax(single_scores))
    best_single_oof = float(single_scores[best_single_idx])

    raw_weights = _fit_convex_weights(oof_matrix, oof_targets_f)
    keep_idx = [i for i, weight in enumerate(raw_weights) if weight >= min_weight]
    if not keep_idx:
        keep_idx = [best_single_idx]
    kept = [candidates[i] for i in keep_idx]
    kept_matrix = oof_matrix[:, keep_idx]
    weights = _fit_convex_weights(kept_matrix, oof_targets_f)

    blended_oof = kept_matrix @ weights
    default_oof_qwk = qwk(oof_targets, blended_oof)
    fitted_thresholds, fitted_oof_qwk = _fit_thresholds(blended_oof, oof_targets)
    if fitted_oof_qwk > default_oof_qwk + 1e-6:
        chosen_thresholds: np.ndarray | None = fitted_thresholds
        ensemble_oof = float(fitted_oof_qwk)
    else:
        chosen_thresholds = None
        ensemble_oof = float(default_oof_qwk)

    if ensemble_oof < best_single_oof:
        keep_idx = [best_single_idx]
        kept = [candidates[best_single_idx]]
        weights = np.array([1.0], dtype=np.float64)
        chosen_thresholds = None
        ensemble_oof = best_single_oof

    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    member_preds = []
    peak_rss = 0
    for member in kept:
        _, estimates, rss = run_candidate(
            member["solution_path"], None, test.iloc[:1], test, timeout_s=timeout_s, use_docker=use_docker,
            docker_image=docker_image, scratch_dir=output, train_path=train_path,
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
