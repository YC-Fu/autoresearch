"""Frozen metric, candidate runner, nested-CV stacking, and EDA for pkdd15_taxi."""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from autoresearch.config import build_worker_env
from autoresearch.task import CandidateError, EnsembleResult, pairwise_correlations

from .prepare_data import COLUMNS, TARGET, elapsed_time
from .worker import validate_predictions


TASK_DIR = Path(__file__).resolve().parent
_RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 500.0)


def log_residuals(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    targets = validate_predictions(targets, len(targets))
    predictions = validate_predictions(predictions, len(targets))
    return np.log1p(predictions) - np.log1p(targets)


def rmsle(targets: np.ndarray, predictions: np.ndarray) -> float:
    if not len(targets):
        raise ValueError("RMSLE requires at least one observation")
    return float(np.sqrt(np.mean(log_residuals(targets, predictions) ** 2)))


def run_candidate(
    solution: Path,
    train: pd.DataFrame | None,
    val: pd.DataFrame,
    test: pd.DataFrame | None,
    *,
    timeout_s: float,
    scratch_dir: Path,
    train_path: Path | None = None,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    if timeout_s <= 0:
        raise CandidateError("Candidate wall-clock budget exhausted")
    deadline = time.monotonic() + timeout_s
    resolved_train = Path(train_path).resolve() if train_path is not None else None
    if resolved_train is None and train is None:
        raise ValueError("run_candidate requires either train DataFrame or train_path")
    with tempfile.TemporaryDirectory(prefix="candidate-", dir=scratch_dir) as directory:
        stage = Path(directory).resolve()
        shutil.copyfile(solution, stage / "solution.py")
        shutil.copyfile(TASK_DIR / "worker.py", stage / "worker.py")
        if resolved_train is None:
            train.to_pickle(stage / "train.pkl")
        val.to_pickle(stage / "val.pkl")
        if test is not None:
            test.to_pickle(stage / "test.pkl")
        extra_env = {"AUTORESEARCH_TRAIN_PKL": str(resolved_train)} if resolved_train is not None else None
        env = build_worker_env(
            num_threads,
            gpu_mem_fraction=gpu_mem_fraction,
            isolated=True,
            extra=extra_env,
        )
        command = [sys.executable, "-I", "worker.py"]
        started = time.monotonic()
        if started >= deadline:
            raise CandidateError(f"Candidate exceeded {timeout_s:g}s wall-clock timeout during input staging")
        with (stage / "worker.log").open("w+", encoding="utf-8", errors="replace") as log:
            with subprocess.Popen(command, cwd=stage, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True) as process:
                try:
                    process.wait(timeout=deadline - started)
                except subprocess.TimeoutExpired as exc:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise CandidateError(f"Candidate exceeded {timeout_s:g}s wall-clock timeout") from exc
                if process.returncode:
                    log.seek(max(0, log.tell() - 4096))
                    tail = log.read()
                    if process.returncode == -signal.SIGKILL:
                        raise CandidateError(f"Candidate was killed (SIGKILL, likely OOM):\n{tail}")
                    raise CandidateError(f"Candidate exited with code {process.returncode}:\n{tail}")
        try:
            rss = int((stage / "peak_rss.txt").read_text())
            if rss <= 0:
                raise ValueError("Expected a positive peak RSS")
            val_preds = validate_predictions(np.load(stage / "val_preds.npy", allow_pickle=False), len(val))
            test_preds = None
            if test is not None:
                test_preds = validate_predictions(np.load(stage / "test_preds.npy", allow_pickle=False), len(test))
        except (OSError, ValueError) as exc:
            raise CandidateError(f"Invalid candidate outputs: {exc}") from exc
        return val_preds, test_preds, rss


def training_probe(train: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    n = min(256, len(train))
    weights = train[TARGET].clip(lower=15).to_numpy(dtype=np.float64)
    probe = train.sample(n=n, weights=weights, random_state=seed)
    rng = np.random.default_rng(seed)
    lengths = probe["POLYLINE"].map(len).to_numpy()
    prefixes = rng.integers(1, np.maximum(2, lengths))
    inputs = probe[COLUMNS].copy()
    inputs["POLYLINE"] = [points[:length] for points, length in zip(inputs["POLYLINE"], prefixes, strict=True)]
    return inputs, probe[TARGET].to_numpy()


def diagnostics(val: pd.DataFrame, targets: np.ndarray, predictions: np.ndarray,
                fold_scores: list[float], train_metric: float, parent: dict | None = None) -> dict:
    lengths = val["POLYLINE"].map(len).to_numpy()
    types = val["CALL_TYPE"].to_numpy()
    groups = {
        "CALL_TYPE": {name: types == name for name in "ABC"},
        "prefix_length": {"1": lengths == 1, "2-10": (lengths >= 2) & (lengths <= 10),
                          "11-30": (lengths >= 11) & (lengths <= 30), ">30": lengths > 30},
        "TRAVEL_TIME": {"<300s": targets < 300, "300-900s": (targets >= 300) & (targets < 900),
                        "900-1800s": (targets >= 900) & (targets <= 1800), ">1800s": targets > 1800},
    }
    slices = {}
    for group, masks in groups.items():
        slices[group] = {}
        for name, mask in masks.items():
            score = rmsle(targets[mask], predictions[mask]) if mask.any() else None
            entry = {"count": int(mask.sum()), "rmsle": score}
            if parent is not None:
                previous = parent["slices"][group][name]["rmsle"]
                entry["delta_vs_parent"] = score - previous if score is not None and previous is not None else None
            slices[group][name] = entry
    violations = predictions < elapsed_time(val)
    score = rmsle(targets, predictions)
    return {"train_metric": train_metric, "primary_metric": score, "overfit_gap": score - train_metric,
            "mean_metric": float(np.mean(fold_scores)), "fold_std": float(np.std(fold_scores)),
            "fold_metrics": fold_scores, "slices": slices,
            "lower_bound_violations": {"count": int(violations.sum()), "rate": float(violations.mean())}}


class ValidationData:
    def __init__(self, directory: Path):
        self.cutoffs = json.loads((directory / "metadata.json").read_text())["cutoffs"]
        self._train_path = directory / "train.pkl"
        self._corpus: pd.DataFrame | None = None
        self.folds = [(pd.read_pickle(directory / f"val_{index}.pkl"),
                       np.load(directory / f"targets_{index}.npy", allow_pickle=False))
                      for index in range(len(self.cutoffs))]
        self._cache_lock = threading.Lock()
        self._cache_dir: tempfile.TemporaryDirectory[str] | None = None
        self._fold_train_paths: dict[int, Path] = {}
        self._probe_cache: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}

    @property
    def corpus(self) -> pd.DataFrame:
        if self._corpus is None:
            self._corpus = pd.read_pickle(self._train_path)
        return self._corpus

    def training(self, fold: int) -> pd.DataFrame:
        corpus = self.corpus
        return corpus.loc[corpus["TIMESTAMP"] + corpus[TARGET] < self.cutoffs[fold]].reset_index(drop=True)

    def fold_inputs(self, fold: int) -> tuple[Path, pd.DataFrame, np.ndarray]:
        with self._cache_lock:
            if fold not in self._fold_train_paths:
                if self._cache_dir is None:
                    self._cache_dir = tempfile.TemporaryDirectory(prefix="autoresearch-folds-")
                cache_root = Path(self._cache_dir.name)
                train = self.training(fold)
                tmp_path = cache_root / f".train_fold_{fold}.tmp.pkl"
                target_path = cache_root / f"train_fold_{fold}.pkl"
                train.to_pickle(tmp_path)
                os.chmod(tmp_path, 0o444)
                os.replace(tmp_path, target_path)
                self._fold_train_paths[fold] = target_path
                self._probe_cache[fold] = training_probe(train, fold)
                if len(self._fold_train_paths) == len(self.folds):
                    self._corpus = None
                    gc.collect()
            probe, probe_targets = self._probe_cache[fold]
            return self._fold_train_paths[fold], probe, probe_targets

    def close(self) -> None:
        with self._cache_lock:
            self._corpus = None
            self._fold_train_paths.clear()
            self._probe_cache.clear()
            if self._cache_dir is not None:
                self._cache_dir.cleanup()
                self._cache_dir = None
            gc.collect()

    def targets(self) -> np.ndarray:
        return np.concatenate([targets for _, targets in self.folds])


def compute_residuals(data: ValidationData, predictions: np.ndarray) -> np.ndarray:
    return log_residuals(data.targets(), predictions)


def generate_eda(data: ValidationData, _baseline_diag: dict | None = None) -> str:
    """PKDD15 Taxi domain-specific EDA supplement for Step 0."""
    df = pd.concat([val for val, _ in data.folds], ignore_index=True)
    y = data.targets().astype(np.float64)
    lengths = df["POLYLINE"].map(len).to_numpy()
    lines = ["## Domain EDA (PKDD15 Taxi Trip Time)"]
    if "CALL_TYPE" in df.columns:
        parts = []
        for ctype in ("A", "B", "C"):
            mask = df["CALL_TYPE"].to_numpy() == ctype
            if mask.any():
                parts.append(f"`{ctype}`: n={int(mask.sum())}, median_y={float(np.median(y[mask])):.0f}s")
        if parts:
            lines.append("- `CALL_TYPE` distribution: " + "; ".join(parts))
    lines.append(
        f"- Visible `POLYLINE` prefix length quantiles: p10={int(np.percentile(lengths, 10))}, "
        f"median={int(np.median(lengths))}, p90={int(np.percentile(lengths, 90))}, max={int(lengths.max())}."
    )
    lines.append(
        f"- Target `TRAVEL_TIME` quantiles: p10={float(np.percentile(y, 10)):.0f}s, "
        f"median={float(np.median(y)):.0f}s, p90={float(np.percentile(y, 90)):.0f}s, "
        f"p99={float(np.percentile(y, 99)):.0f}s."
    )
    return "\n".join(lines)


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


def _evaluate_log_ridge_stacking(
    log_matrix: np.ndarray,
    log_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    selected_indices: list[int],
    program_ids: list[int],
) -> tuple[float, np.ndarray, float, dict[int, float]]:
    """Strict nested-CV log-space Level-2 Ridge stacking."""
    x_meta = log_matrix[:, selected_indices]
    best_score = float("inf")
    best_oof_log = np.zeros(len(log_targets), dtype=np.float64)
    best_alpha = _RIDGE_ALPHAS[0]
    best_coef_abs: np.ndarray | None = None

    for alpha in _RIDGE_ALPHAS:
        oof_log = np.empty(len(log_targets), dtype=np.float64)
        fold_coefs: list[np.ndarray] = []
        valid = True
        for fold_idx in range(n_folds):
            val_mask = fold_ids == fold_idx
            train_mask = ~val_mask
            if not np.any(train_mask) or not np.any(val_mask):
                valid = False
                break
            x_tr = x_meta[train_mask]
            x_va = x_meta[val_mask]
            mean = np.mean(x_tr, axis=0)
            std = np.std(x_tr, axis=0)
            std = np.where(std > 1e-8, std, 1.0)
            model = Ridge(alpha=float(alpha))
            model.fit((x_tr - mean) / std, log_targets[train_mask])
            oof_log[val_mask] = model.predict((x_va - mean) / std)
            fold_coefs.append(np.abs(np.asarray(model.coef_, dtype=np.float64)))
        if not valid:
            continue
        score = float(np.sqrt(np.mean((oof_log - log_targets) ** 2)))
        if score < best_score:
            best_score = score
            best_oof_log = oof_log
            best_alpha = float(alpha)
            best_coef_abs = np.mean(fold_coefs, axis=0)

    weights: dict[int, float] = {}
    if best_coef_abs is not None:
        total = float(np.sum(best_coef_abs))
        if total > 1e-12:
            weights = {program_ids[idx]: float(c / total) for idx, c in zip(selected_indices, best_coef_abs, strict=True)}
        else:
            equal = 1.0 / len(selected_indices)
            weights = {program_ids[idx]: equal for idx in selected_indices}
    return best_score, best_oof_log, best_alpha, weights


def _evaluate_log_convex_ensemble(
    targets: np.ndarray,
    fold_sizes: list[int] | None,
    candidates: list[dict],
    *,
    min_weight: float = 0.05,
    max_members: int = 5,
) -> EnsembleResult:
    if not candidates:
        raise ValueError("Ensemble evaluation requires at least one candidate")
    oof_targets = validate_predictions(targets, len(targets))
    log_targets = np.log1p(oof_targets)
    program_ids = [int(cand["program_id"]) for cand in candidates]
    log_cols = []
    for cand in candidates:
        oof = validate_predictions(np.asarray(cand["oof"], dtype=np.float64), len(oof_targets))
        log_cols.append(np.log1p(oof))
    log_matrix = np.column_stack(log_cols)
    single_scores = [rmsle(oof_targets, np.expm1(col)) for col in log_cols]
    single_metrics = {pid: float(score) for pid, score in zip(program_ids, single_scores, strict=True)}
    best_single_idx = int(np.argmin(single_scores))
    best_single_id = program_ids[best_single_idx]
    best_single_metric = float(single_scores[best_single_idx])
    pairwise_corr = pairwise_correlations(program_ids, log_matrix - log_targets[:, None])

    raw_weights = _fit_log_convex_weights(log_matrix, log_targets)
    keep_idx = [i for i, weight in enumerate(raw_weights) if weight >= min_weight]
    if len(keep_idx) > max_members:
        keep_idx = sorted(keep_idx, key=lambda i: raw_weights[i], reverse=True)[:max_members]
    if not keep_idx:
        keep_idx = [best_single_idx]
    kept_matrix = log_matrix[:, keep_idx]
    weights = _fit_log_convex_weights(kept_matrix, log_targets)
    blended_log = kept_matrix @ weights
    ensemble_metric = float(np.sqrt(np.mean((blended_log - log_targets) ** 2)))

    extra: dict[str, object] = {}
    nested_linear_metric = ensemble_metric
    has_folds = bool(fold_sizes and len(fold_sizes) >= 2 and sum(fold_sizes) == len(oof_targets))
    fold_ids = (
        np.concatenate([np.full(size, fold_idx, dtype=np.int64) for fold_idx, size in enumerate(fold_sizes)])
        if has_folds and fold_sizes is not None
        else None
    )

    if has_folds and fold_ids is not None and len(keep_idx) > 1:
        nested_log = np.empty_like(log_targets)
        for fold_idx in range(len(fold_sizes or [])):
            val_mask = fold_ids == fold_idx
            train_mask = ~val_mask
            if np.any(train_mask) and np.any(val_mask):
                fold_w = _fit_log_convex_weights(kept_matrix[train_mask], log_targets[train_mask])
                nested_log[val_mask] = kept_matrix[val_mask] @ fold_w
            else:
                nested_log[val_mask] = blended_log[val_mask]
        nested_linear_metric = float(np.sqrt(np.mean((nested_log - log_targets) ** 2)))
        extra["nested_cv_metric"] = nested_linear_metric
        if nested_linear_metric > best_single_metric + 1e-6:
            keep_idx = [best_single_idx]
            kept_matrix = log_matrix[:, keep_idx]
            weights = np.array([1.0], dtype=np.float64)
            blended_log = kept_matrix[:, 0]
            ensemble_metric = best_single_metric
            nested_linear_metric = best_single_metric
            extra["fell_back_to_single"] = True

    if ensemble_metric > best_single_metric + 1e-12:
        keep_idx = [best_single_idx]
        kept_matrix = log_matrix[:, keep_idx]
        weights = np.array([1.0], dtype=np.float64)
        blended_log = kept_matrix[:, 0]
        ensemble_metric = best_single_metric
        nested_linear_metric = best_single_metric

    # Compare against regularized nested-CV Level-2 Ridge Stacking in log space
    # using greedy forward subset selection so weak candidates never dilute the stack.
    if has_folds and fold_ids is not None and len(candidates) >= 2:
        n_folds_val = len(fold_sizes or [])
        cap = max(2, min(len(candidates), max_members))
        seed_subsets: list[list[int]] = []
        if len(keep_idx) >= 2:
            seed_subsets.append(list(keep_idx[:cap]))
        for j in range(len(candidates)):
            if j != best_single_idx:
                pair = [best_single_idx, j]
                if pair not in seed_subsets:
                    seed_subsets.append(pair)
        stack_indices: list[int] = []
        best_stack: tuple[float, np.ndarray, float, dict[int, float]] | None = None
        for subset in seed_subsets:
            res = _evaluate_log_ridge_stacking(
                log_matrix, log_targets, fold_ids, n_folds_val, subset, program_ids,
            )
            if res[3] and min(res[3].values()) < min_weight - 1e-12:
                continue
            if best_stack is None or res[0] < best_stack[0] - 1e-12:
                stack_indices = list(subset)
                best_stack = res
        while best_stack is not None and len(stack_indices) < cap:
            best_add_idx: int | None = None
            best_add_res = best_stack
            for j in range(len(candidates)):
                if j in stack_indices:
                    continue
                res = _evaluate_log_ridge_stacking(
                    log_matrix, log_targets, fold_ids, n_folds_val, [*stack_indices, j], program_ids,
                )
                if res[3] and min(res[3].values()) < min_weight - 1e-12:
                    continue
                if res[0] < best_add_res[0] - 1e-4:
                    best_add_idx = j
                    best_add_res = res
            if best_add_idx is None:
                break
            stack_indices.append(best_add_idx)
            best_stack = best_add_res
        if best_stack is not None:
            stack_score, stack_oof_log, stack_alpha, stack_weights = best_stack
        else:
            stack_score, stack_oof_log, stack_alpha, stack_weights = float("inf"), np.zeros_like(log_targets), 10.0, {}
        if stack_score < min(nested_linear_metric, best_single_metric) - 1e-4:
            loo_drops = {
                pid: max(0.0, single_metrics.get(pid, best_single_metric) - stack_score)
                for pid in stack_weights
            }
            extra.update({
                "method": "ridge_stacking",
                "ridge_alpha": stack_alpha,
                "stack_member_ids": [program_ids[idx] for idx in stack_indices],
                "linear_blend_metric": float(nested_linear_metric),
            })
            return EnsembleResult(
                weights=stack_weights,
                ensemble_metric=float(stack_score),
                best_single_metric=best_single_metric,
                best_single_id=best_single_id,
                single_metrics=single_metrics,
                gain=max(0.0, best_single_metric - float(stack_score)),
                loo_drops=loo_drops,
                blended_oof=np.maximum(0.0, np.expm1(stack_oof_log)),
                pairwise_corr=pairwise_corr,
                extra=extra,
            )
        extra["stacking_oof_metric"] = round(float(stack_score), 6)

    extra["method"] = "linear_blend" if len(keep_idx) > 1 else "single"
    loo_drops = {}
    for pos, idx in enumerate(keep_idx):
        pid = program_ids[idx]
        if len(keep_idx) == 1:
            loo_drops[pid] = 0.0
        else:
            rem_idx = [k for p, k in enumerate(keep_idx) if p != pos]
            rem_matrix = log_matrix[:, rem_idx]
            rem_w = _fit_log_convex_weights(rem_matrix, log_targets)
            loo_metric = float(np.sqrt(np.mean((rem_matrix @ rem_w - log_targets) ** 2)))
            loo_drops[pid] = max(0.0, loo_metric - ensemble_metric)

    return EnsembleResult(
        weights={program_ids[idx]: float(w) for idx, w in zip(keep_idx, weights, strict=True)},
        ensemble_metric=ensemble_metric,
        best_single_metric=best_single_metric,
        best_single_id=best_single_id,
        single_metrics=single_metrics,
        gain=max(0.0, best_single_metric - ensemble_metric),
        loo_drops=loo_drops,
        blended_oof=np.expm1(blended_log),
        pairwise_corr=pairwise_corr,
        extra=extra,
    )


def evaluate_ensemble(
    data: ValidationData,
    candidates: list[dict],
    *,
    min_weight: float = 0.05,
    max_members: int = 5,
) -> EnsembleResult:
    fold_sizes = [len(targets) for _, targets in data.folds]
    return _evaluate_log_convex_ensemble(
        data.targets(), fold_sizes, candidates, min_weight=min_weight, max_members=max_members,
    )


def ensemble_diagnostics(data: ValidationData, blended_oof: np.ndarray) -> dict:
    vals = [val for val, _ in data.folds]
    targets_list = [truth for _, truth in data.folds]
    all_targets = np.concatenate(targets_list)
    preds = validate_predictions(np.asarray(blended_oof, dtype=np.float64), len(all_targets))
    fold_scores = []
    offset = 0
    for truth in targets_list:
        size = len(truth)
        fold_scores.append(rmsle(truth, preds[offset:offset + size]))
        offset += size
    overall = rmsle(all_targets, preds)
    return diagnostics(pd.concat(vals, ignore_index=True), all_targets, preds, fold_scores, overall)


def evaluate(
    solution: Path,
    data: ValidationData,
    output_dir: Path,
    *,
    timeout_s: float,
    prune_stage1: Callable[[float], bool] | None = None,
    parent: dict | None = None,
    num_threads: int = 4,
    gpu_mem_fraction: float | None = None,
) -> dict:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    vals, targets, predictions, train_targets, train_predictions, scores = [], [], [], [], [], []
    peak_rss = 0
    for index, (val, truth) in enumerate(data.folds):
        train_path, probe, probe_targets = data.fold_inputs(index)
        val_preds, probe_preds, rss = run_candidate(
            solution, None, val, probe,
            timeout_s=timeout_s - (time.monotonic() - started),
            scratch_dir=output_dir, train_path=train_path,
            num_threads=num_threads, gpu_mem_fraction=gpu_mem_fraction,
        )
        scores.append(rmsle(truth, val_preds))
        peak_rss = max(peak_rss, rss)
        if index == 0 and prune_stage1 is not None and prune_stage1(scores[0]):
            return {"status": "stage1_pruned", "stage1_metric": scores[0], "peak_rss_kib": peak_rss,
                    "duration_s": time.monotonic() - started}
        vals.append(val)
        targets.append(truth)
        predictions.append(val_preds)
        train_targets.append(probe_targets)
        train_predictions.append(probe_preds)
    oof_preds = np.concatenate(predictions)
    report = diagnostics(pd.concat(vals, ignore_index=True), np.concatenate(targets), oof_preds, scores,
                         rmsle(np.concatenate(train_targets), np.concatenate(train_predictions)), parent)
    np.save(output_dir / "oof_preds.npy", oof_preds, allow_pickle=False)
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return {"status": "evaluated", "stage1_metric": scores[0], "peak_rss_kib": peak_rss,
            "duration_s": time.monotonic() - started, **report}


def smoke_test(solution: Path, sample_dir: Path, *, timeout_s: float, scratch_dir: Path,
               num_threads: int = 2) -> None:
    run_candidate(
        solution, pd.read_pickle(sample_dir / "train.pkl"), pd.read_pickle(sample_dir / "val.pkl"),
        None, timeout_s=timeout_s, scratch_dir=scratch_dir, num_threads=num_threads,
    )
