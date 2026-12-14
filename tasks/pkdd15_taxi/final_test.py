"""Score the private holdout or export the official competition submission."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .evaluate import _evaluate_log_convex_ensemble, rmsle, run_candidate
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


def final_test(solution: Path, prepared: Path, output: Path, *, raw_dir: Path, private_dir: Path,
               timeout_s: float, num_threads: int = 4) -> dict:
    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    _, estimates, rss = run_candidate(
        solution, None, test.iloc[:1], test, timeout_s=timeout_s,
        scratch_dir=output, train_path=train_path, num_threads=num_threads,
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
                        private_dir: Path, timeout_s: float,
                        min_weight: float = 0.05, max_members: int = 5,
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

    train_path, test, targets, source = _load_final_inputs(prepared, raw_dir, private_dir)
    min_elapsed = elapsed_time(test)
    member_log_preds = []
    peak_rss = 0
    for member in kept:
        _, estimates, rss = run_candidate(
            member["solution_path"], None, test.iloc[:1], test, timeout_s=timeout_s,
            scratch_dir=output, train_path=train_path, num_threads=num_threads,
        )
        violations = int((estimates < min_elapsed).sum())
        if violations:
            raise ValueError(
                f"Ensemble member {member['program_id']} estimates violate elapsed time for {violations} trips"
            )
        peak_rss = max(peak_rss, rss)
        member_log_preds.append(np.log1p(estimates))

    if method == "ridge_stacking":
        alpha = float(ens.extra.get("ridge_alpha", 10.0))
        x_oof = np.column_stack([oof_log_by_id[pid] for pid in kept_ids])
        x_test = np.column_stack(member_log_preds)
        mean = np.mean(x_oof, axis=0)
        std = np.std(x_oof, axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        model = Ridge(alpha=alpha)
        model.fit((x_oof - mean) / std, np.log1p(oof_targets))
        blended_log = model.predict((x_test - mean) / std)
    else:
        blended_log = np.column_stack(member_log_preds) @ weights

    blended = np.maximum(np.expm1(blended_log), min_elapsed)
    results = {
        "source": source,
        "mode": "ensemble",
        "ensemble_method": method,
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
