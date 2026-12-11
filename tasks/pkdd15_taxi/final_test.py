"""Score the private holdout or export the official competition submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .evaluate import rmsle, run_candidate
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


def _fit_log_convex_weights(log_preds: np.ndarray, log_targets: np.ndarray) -> np.ndarray:
    n_models = log_preds.shape[1]
    if n_models == 1:
        return np.array([1.0], dtype=np.float64)
    init = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    def loss_and_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        residual = log_preds @ weights - log_targets
        loss = float(np.mean(residual ** 2))
        grad = (2.0 / len(log_targets)) * (log_preds.T @ residual)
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


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, use_docker: bool, docker_image: str) -> dict:
    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    _, estimates, rss = run_candidate(
        solution, None, test.iloc[:1], test, timeout_s=timeout_s, use_docker=use_docker,
        docker_image=docker_image, scratch_dir=output, train_path=train_path,
    )
    violations = int((estimates < elapsed_time(test)).sum())
    if violations:
        raise ValueError(f"Final estimates violate elapsed time for {violations} trips")
    results = {"source": source, "mode": "single", "rows": len(test), "peak_rss_kib": rss}
    if targets is not None:
        results["primary_metric"] = rmsle(targets, estimates)
    _write_submission(output, test, estimates)
    return results


def final_test_ensemble(candidates: list[dict], prepared: Path, output: Path, *, raw_dir: Path,
                        private_dir: Path, timeout_s: float, use_docker: bool, docker_image: str,
                        min_weight: float = 0.05) -> dict:
    if not candidates:
        raise ValueError("Ensemble final test requires at least one candidate")
    cutoffs = json.loads((prepared / "metadata.json").read_text())["cutoffs"]
    oof_targets = np.concatenate([
        np.load(prepared / f"targets_{index}.npy", allow_pickle=False) for index in range(len(cutoffs))
    ])
    log_targets = np.log1p(oof_targets.astype(np.float64))
    log_cols = []
    for cand in candidates:
        oof = np.load(cand["oof_path"], allow_pickle=False).astype(np.float64)
        if oof.shape != oof_targets.shape:
            raise ValueError(f"Candidate {cand['program_id']} OOF shape {oof.shape} != {oof_targets.shape}")
        log_cols.append(np.log1p(oof))
    log_matrix = np.column_stack(log_cols)
    single_scores = [rmsle(oof_targets, np.expm1(col)) for col in log_cols]
    best_single_idx = int(np.argmin(single_scores))
    best_single_oof = float(single_scores[best_single_idx])

    raw_weights = _fit_log_convex_weights(log_matrix, log_targets)
    keep_idx = [i for i, weight in enumerate(raw_weights) if weight >= min_weight]
    if not keep_idx:
        keep_idx = [best_single_idx]
    kept = [candidates[i] for i in keep_idx]
    kept_matrix = log_matrix[:, keep_idx]
    weights = _fit_log_convex_weights(kept_matrix, log_targets)
    ensemble_oof = float(np.sqrt(np.mean((kept_matrix @ weights - log_targets) ** 2)))

    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    min_elapsed = elapsed_time(test)
    member_log_preds = []
    peak_rss = 0
    for member in kept:
        _, estimates, rss = run_candidate(
            member["solution_path"], None, test.iloc[:1], test, timeout_s=timeout_s, use_docker=use_docker,
            docker_image=docker_image, scratch_dir=output, train_path=train_path,
        )
        violations = int((estimates < min_elapsed).sum())
        if violations:
            raise ValueError(
                f"Ensemble member {member['program_id']} estimates violate elapsed time for {violations} trips"
            )
        peak_rss = max(peak_rss, rss)
        member_log_preds.append(np.log1p(estimates))

    blended_log = np.column_stack(member_log_preds) @ weights
    blended = np.maximum(np.expm1(blended_log), min_elapsed)
    results = {
        "source": source,
        "mode": "ensemble",
        "rows": len(test),
        "peak_rss_kib": peak_rss,
        "single_winner_oof_metric": best_single_oof,
        "ensemble_oof_metric": ensemble_oof,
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
        results["primary_metric"] = rmsle(targets, blended)
    _write_submission(output, test, blended)
    return results
