"""Frozen ROC-AUC metric, isolated candidate runner, nested-CV stacking, and EDA for Amazon Employee Access."""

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
from sklearn.metrics import log_loss, roc_auc_score

from autoresearch.config import (
    DEFAULT_ENSEMBLE_MAX_MEMBERS,
    DEFAULT_ENSEMBLE_MIN_WEIGHT,
    build_worker_env,
)
from autoresearch.metrics import Direction
from autoresearch.stacking import (
    DEFAULT_RIDGE_ALPHAS,
    greedy_select_ridge_stacking,
    nested_cv_ridge_stacking,
)
from autoresearch.task import CandidateError, EnsembleResult, pairwise_correlations

from .prepare_data import FEATURE_COLUMNS, TARGET
from .worker import validate_predictions


TASK_DIR = Path(__file__).resolve().parent
_RIDGE_ALPHAS = DEFAULT_RIDGE_ALPHAS
_PROBA_EPS = 1e-5


def roc_auc(targets: np.ndarray, predictions: np.ndarray) -> float:
    if not len(targets):
        raise ValueError("ROC_AUC requires at least one observation")
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = validate_predictions(predictions, len(y_true))
    if np.unique(y_true).size < 2:
        return 0.5
    score = float(roc_auc_score(y_true, y_pred))
    return 0.5 if not np.isfinite(score) else score


def _is_prob_like(values: np.ndarray) -> bool:
    return len(values) > 0 and float(np.min(values)) >= -1e-4 and float(np.max(values)) <= 1.0 + 1e-4


def to_probability_scale(values: np.ndarray) -> np.ndarray:
    """Map scores to (0, 1) strictly monotonically for residual computation or submission export."""
    arr = np.asarray(values, dtype=np.float64)
    if _is_prob_like(arr):
        return np.clip(arr, 0.0, 1.0)
    # Standardize and apply logistic sigmoid (monotone, preserves ROC-AUC)
    std = float(np.std(arr))
    z = (arr - float(np.mean(arr))) / std if std > 1e-12 else np.zeros_like(arr)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def binary_residuals(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    y_true = np.asarray(targets, dtype=np.float64)
    probs = to_probability_scale(validate_predictions(predictions, len(y_true)))
    return probs - y_true


def _standardize_for_blend(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std > 1e-8:
        return (arr - mean) / std, mean, std
    return np.zeros_like(arr), mean, 0.0


def _score_meta_block(values: np.ndarray, use_logit: bool) -> np.ndarray:
    col = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    if use_logit:
        p = np.clip(col, _PROBA_EPS, 1.0 - _PROBA_EPS)
        logit = np.log(p / (1.0 - p))
        return np.hstack([col, logit])
    return col


def _build_stacking_features(
    candidates: list[dict],
    n_rows: int,
    selected_indices: list[int],
) -> tuple[np.ndarray, list[tuple[int, int, int]], list[int]]:
    blocks: list[np.ndarray] = []
    member_slices: list[tuple[int, int, int]] = []
    logit_ids: list[int] = []
    offset = 0
    for idx in selected_indices:
        cand = candidates[idx]
        pid = int(cand["program_id"])
        oof = validate_predictions(np.asarray(cand["oof"], dtype=np.float64), n_rows)
        use_logit = _is_prob_like(oof)
        if use_logit:
            logit_ids.append(pid)
        block = _score_meta_block(oof, use_logit)
        blocks.append(block)
        member_slices.append((pid, offset, offset + block.shape[1]))
        offset += block.shape[1]
    return np.hstack(blocks), member_slices, logit_ids


def _select_auc_ridge_stacking(
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    candidates: list[dict],
    keep_idx: list[int],
    best_single_idx: int,
    *,
    max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
    min_gain: float = 1e-4,
) -> tuple[list[int], float, np.ndarray | None, float, dict[int, float], list[int]]:
    y_true = np.asarray(oof_targets, dtype=np.int64)
    y_float = y_true.astype(np.float64)

    def eval_subset(subset: list[int]):
        x_meta, member_slices, logit_ids = _build_stacking_features(candidates, len(y_true), subset)

        def score_oof(oof_pred, _artifacts):
            return roc_auc(y_true, oof_pred)

        ev = nested_cv_ridge_stacking(
            x_meta,
            y_float,
            fold_ids,
            n_folds,
            member_slices,
            direction=Direction.MAXIMIZE,
            score_oof=score_oof,
            alphas=_RIDGE_ALPHAS,
            need_loo=False,
        )
        return ev, logit_ids

    selected = greedy_select_ridge_stacking(
        len(candidates),
        keep_idx,
        best_single_idx,
        direction=Direction.MAXIMIZE,
        evaluate_subset=eval_subset,
        max_members=max_members,
        min_weight=min_weight,
        min_gain=min_gain,
    )
    if selected is None:
        return [], -1.0, None, 10.0, {}, []
    indices, ev, logit_ids = selected
    return indices, float(ev.score), ev.oof_pred, float(ev.alpha), ev.weights, logit_ids


def _select_auc_ensemble(
    blend_matrix: np.ndarray,
    oof_targets: np.ndarray,
    single_scores: list[float],
    best_single_idx: int,
    *,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
    min_gain: float = 1e-4,
    max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
) -> tuple[list[int], np.ndarray, float]:
    n_models = blend_matrix.shape[1]
    best_single_oof = float(single_scores[best_single_idx])
    weights = np.zeros(n_models, dtype=np.float64)
    weights[best_single_idx] = 1.0
    best_score = best_single_oof

    if n_models > 1:
        cap = max(1, min(n_models, max_members))
        while True:
            n_active = int(np.count_nonzero(weights > 0.0))
            if n_active >= cap:
                break
            probe_alphas = (0.50, 0.25) if n_active == 1 else (round(1.0 / (n_active + 1), 4), 0.15)
            probe_alphas = tuple(dict.fromkeys(a for a in probe_alphas if a >= min_weight - 1e-12))
            if not probe_alphas:
                break
            best_add: tuple[float, np.ndarray] | None = None
            for i in range(n_models):
                if weights[i] > 0.0:
                    continue
                for alpha in probe_alphas:
                    cand_w = weights * (1.0 - alpha)
                    cand_w[i] += alpha
                    if np.any((cand_w > 0.0) & (cand_w < min_weight - 1e-12)):
                        continue
                    score = roc_auc(oof_targets, blend_matrix @ cand_w)
                    if score > best_score + min_gain and (best_add is None or score > best_add[0]):
                        best_add = (score, cand_w)
            if best_add is None:
                break
            best_score, weights = best_add

        for step in (0.25, 0.125, 0.0625):
            if step < min_weight - 1e-12:
                continue
            for _ in range(3):
                active = [i for i in range(n_models) if weights[i] > 0.0]
                if len(active) <= 1:
                    break
                best_move: tuple[float, np.ndarray] | None = None
                for i in active:
                    cand_w = weights * (1.0 - step)
                    cand_w[i] += step
                    if np.any((cand_w > 0.0) & (cand_w < min_weight - 1e-12)):
                        continue
                    score = roc_auc(oof_targets, blend_matrix @ cand_w)
                    if score > best_score + min_gain and (best_move is None or score > best_move[0]):
                        best_move = (score, cand_w)
                if best_move is None:
                    break
                best_score, weights = best_move

    keep_idx = [int(i) for i in range(n_models) if weights[i] > 0.0]
    final_weights = weights[keep_idx]
    final_weights /= float(final_weights.sum())
    if best_score <= best_single_oof + 1e-12 or len(keep_idx) == 1:
        return [best_single_idx], np.array([1.0], dtype=np.float64), best_single_oof
    return keep_idx, final_weights, float(best_score)


def _evaluate_auc_ensemble(
    oof_targets: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    candidates: list[dict],
    *,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
    min_gain: float = 1e-4,
    max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
) -> EnsembleResult:
    if not candidates:
        raise ValueError("Ensemble evaluation requires at least one candidate")
    y_true = np.asarray(oof_targets, dtype=np.int64)
    program_ids = [int(cand["program_id"]) for cand in candidates]
    oof_cols = [validate_predictions(np.asarray(cand["oof"], dtype=np.float64), len(y_true)) for cand in candidates]
    oof_matrix = np.column_stack(oof_cols)

    std_cols = []
    member_stats: dict[int, dict[str, float]] = {}
    for pid, col in zip(program_ids, oof_cols, strict=True):
        s_col, mean, std = _standardize_for_blend(col)
        std_cols.append(s_col)
        member_stats[pid] = {"mean": mean, "std": std}
    blend_matrix = np.column_stack(std_cols)

    res_matrix = np.column_stack([binary_residuals(y_true, col) for col in oof_cols])
    pairwise_corr = pairwise_correlations(program_ids, res_matrix)

    single_scores = [roc_auc(y_true, col) for col in oof_cols]
    best_single_idx = int(np.argmax(single_scores))
    best_single_metric = float(single_scores[best_single_idx])
    best_single_id = program_ids[best_single_idx]
    single_metrics = {pid: float(score) for pid, score in zip(program_ids, single_scores, strict=True)}

    keep_idx, weights, linear_metric = _select_auc_ensemble(
        blend_matrix, y_true, single_scores, best_single_idx,
        min_weight=min_weight, min_gain=min_gain, max_members=max_members,
    )

    use_stacking = False
    stack_indices: list[int] = []
    stack_score = -1.0
    stack_oof: np.ndarray | None = None
    stack_alpha = 10.0
    stack_weights: dict[int, float] = {}
    logit_ids: list[int] = []
    if len(candidates) >= 2 and n_folds >= 2:
        stack_indices, stack_score, stack_oof, stack_alpha, stack_weights, logit_ids = _select_auc_ridge_stacking(
            y_true, fold_ids, n_folds, candidates, keep_idx, best_single_idx,
            max_members=max_members, min_weight=min_weight, min_gain=min_gain,
        )
        if stack_indices and stack_score > max(linear_metric, best_single_metric) + min_gain:
            use_stacking = True

    if use_stacking and stack_oof is not None:
        ensemble_metric = float(stack_score)
        loo_drops = {
            pid: max(0.0, ensemble_metric - single_metrics.get(pid, best_single_metric))
            for pid in stack_weights
        }
        return EnsembleResult(
            weights=stack_weights,
            ensemble_metric=ensemble_metric,
            best_single_metric=best_single_metric,
            best_single_id=best_single_id,
            single_metrics=single_metrics,
            gain=max(0.0, ensemble_metric - best_single_metric),
            loo_drops=loo_drops,
            blended_oof=stack_oof,
            pairwise_corr=pairwise_corr,
            extra={
                "method": "ridge_stacking",
                "ridge_alpha": stack_alpha,
                "stack_member_ids": [program_ids[idx] for idx in stack_indices],
                "logit_ids": logit_ids,
                "linear_blend_metric": float(linear_metric),
                "standardized": True,
                "member_stats": {program_ids[idx]: member_stats[program_ids[idx]] for idx in stack_indices},
            },
        )

    blended_oof = blend_matrix[:, keep_idx] @ weights if len(keep_idx) > 1 else oof_matrix[:, keep_idx[0]].copy()
    loo_drops = {}
    for pos, idx in enumerate(keep_idx):
        pid = program_ids[idx]
        if len(keep_idx) == 1:
            loo_drops[pid] = 0.0
        elif len(keep_idx) == 2:
            loo_drops[pid] = max(0.0, linear_metric - single_scores[keep_idx[1 - pos]])
        else:
            rem_positions = [p for p in range(len(keep_idx)) if p != pos]
            rem_idx = [keep_idx[p] for p in rem_positions]
            rem_w = weights[rem_positions].copy()
            rem_w /= float(rem_w.sum())
            loo_drops[pid] = max(0.0, linear_metric - roc_auc(y_true, blend_matrix[:, rem_idx] @ rem_w))

    return EnsembleResult(
        weights={program_ids[idx]: float(w) for idx, w in zip(keep_idx, weights, strict=True)},
        ensemble_metric=float(linear_metric),
        best_single_metric=best_single_metric,
        best_single_id=best_single_id,
        single_metrics=single_metrics,
        gain=max(0.0, float(linear_metric - best_single_metric)),
        loo_drops=loo_drops,
        blended_oof=blended_oof,
        pairwise_corr=pairwise_corr,
        extra={
            "method": "linear_blend" if len(keep_idx) > 1 else "single",
            "stacking_oof_metric": round(float(stack_score), 6) if stack_score >= 0.0 else None,
            "standardized": len(keep_idx) > 1,
            "member_stats": {program_ids[idx]: member_stats[program_ids[idx]] for idx in keep_idx},
        },
    )


def evaluate_ensemble(
    data: ValidationData,
    candidates: list[dict],
    *,
    min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT,
    max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS,
) -> EnsembleResult:
    oof_targets = data.targets().astype(np.int64)
    fold_ids = np.concatenate([
        np.full(len(truth), fold_idx, dtype=np.int64)
        for fold_idx, (_, truth) in enumerate(data.folds)
    ])
    return _evaluate_auc_ensemble(
        oof_targets, fold_ids, len(data.folds), candidates,
        min_weight=min_weight, max_members=max_members,
    )


def ensemble_diagnostics(data: ValidationData, blended_oof: np.ndarray) -> dict:
    vals = [val for val, _ in data.folds]
    targets_list = [truth for _, truth in data.folds]
    oof_targets = np.concatenate(targets_list).astype(np.int64)
    fold_ids = np.concatenate([
        np.full(len(truth), fold_idx, dtype=np.int64)
        for fold_idx, truth in enumerate(targets_list)
    ])
    fold_scores = [roc_auc(oof_targets[fold_ids == k], blended_oof[fold_ids == k]) for k in range(len(data.folds))]
    overall = roc_auc(oof_targets, blended_oof)
    return diagnostics(pd.concat(vals, ignore_index=True), oof_targets, blended_oof, fold_scores, overall)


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
            with subprocess.Popen(
                command, cwd=stage, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            ) as process:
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
    n = min(4096, len(train))
    probe = train.sample(n=n, random_state=seed).reset_index(drop=True)
    return probe[FEATURE_COLUMNS].copy(), probe[TARGET].to_numpy(dtype=np.int64)


def diagnostics(
    val: pd.DataFrame,
    targets: np.ndarray,
    predictions: np.ndarray,
    fold_scores: list[float],
    train_metric: float,
    parent: dict | None = None,
) -> dict:
    y_true = np.asarray(targets, dtype=np.int64)
    y_raw = validate_predictions(predictions, len(y_true))
    probs = to_probability_scale(y_raw)

    res_freq = val["RESOURCE"].map(val["RESOURCE"].value_counts()).to_numpy(dtype=np.int64)
    mgr_freq = val["MGR_ID"].map(val["MGR_ID"].value_counts()).to_numpy(dtype=np.int64)
    desc_freq = val["ROLE_FAMILY_DESC"].map(val["ROLE_FAMILY_DESC"].value_counts()).to_numpy(dtype=np.int64)
    dept_freq = val["ROLE_DEPTNAME"].map(val["ROLE_DEPTNAME"].value_counts()).to_numpy(dtype=np.int64)

    auc_groups = {
        "resource_freq": {
            "1": res_freq == 1,
            "2-5": (res_freq >= 2) & (res_freq <= 5),
            "6-20": (res_freq >= 6) & (res_freq <= 20),
            ">20": res_freq > 20,
        },
        "mgr_freq": {
            "1": mgr_freq == 1,
            "2-5": (mgr_freq >= 2) & (mgr_freq <= 5),
            "6-20": (mgr_freq >= 6) & (mgr_freq <= 20),
            ">20": mgr_freq > 20,
        },
        "role_family_desc_freq": {
            "1": desc_freq == 1,
            "2-10": (desc_freq >= 2) & (desc_freq <= 10),
            ">10": desc_freq > 10,
        },
        "dept_freq": {
            "<=20": dept_freq <= 20,
            "21-100": (dept_freq >= 21) & (dept_freq <= 100),
            ">100": dept_freq > 100,
        },
    }
    slices: dict[str, dict] = {}
    for group, masks in auc_groups.items():
        slices[group] = {}
        for name, mask in masks.items():
            sub_y = y_true[mask]
            score = roc_auc(sub_y, y_raw[mask]) if (mask.any() and np.unique(sub_y).size >= 2) else None
            entry: dict[str, object] = {
                "count": int(mask.sum()),
                "neg_count": int((sub_y == 0).sum()),
                "roc_auc": round(score, 5) if score is not None else None,
            }
            if parent is not None and group in parent.get("slices", {}):
                previous = parent["slices"][group][name].get("roc_auc")
                entry["delta_vs_parent"] = round(score - previous, 5) if score is not None and previous is not None else None
            slices[group][name] = entry

    score = roc_auc(y_true, y_raw)
    oof_ll = (
        round(float(log_loss(y_true, np.clip(y_raw, 1e-6, 1.0 - 1e-6), labels=[0, 1])), 5)
        if _is_prob_like(y_raw)
        else None
    )
    brier = round(float(np.mean((probs - y_true.astype(np.float64)) ** 2)), 5)
    return {
        "train_metric": round(float(train_metric), 6),
        "primary_metric": score,
        "overfit_gap": round(float(train_metric - score), 6),
        "mean_metric": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "fold_metrics": [round(float(s), 6) for s in fold_scores],
        "oof_log_loss": oof_ll,
        "oof_brier": brier,
        "unique_pred_count": int(np.unique(np.round(y_raw, 8)).size),
        "slices": slices,
    }


class ValidationData:
    def __init__(self, directory: Path):
        meta = json.loads((directory / "metadata.json").read_text())
        self.n_folds = int(meta["n_folds"])
        self._train_path = directory / "train.pkl"
        self._corpus: pd.DataFrame | None = None
        self.fold_ids = np.load(directory / "fold_ids.npy", allow_pickle=False)
        self.folds = [
            (
                pd.read_pickle(directory / f"val_{index}.pkl"),
                np.load(directory / f"targets_{index}.npy", allow_pickle=False),
            )
            for index in range(self.n_folds)
        ]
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
        return self.corpus.loc[self.fold_ids != fold].reset_index(drop=True)

    def fold_inputs(self, fold: int) -> tuple[Path, pd.DataFrame, np.ndarray]:
        with self._cache_lock:
            if fold not in self._fold_train_paths:
                if self._cache_dir is None:
                    self._cache_dir = tempfile.TemporaryDirectory(prefix="autoresearch-amazon-folds-")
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
    return binary_residuals(data.targets(), predictions)


def generate_eda(data: ValidationData, _baseline_diag: dict | None = None) -> str:
    """Amazon Employee Access domain-specific EDA supplement for Step 0."""
    df = pd.concat([val for val, _ in data.folds], ignore_index=True)
    y = data.targets().astype(np.int64)
    pos_rate = float(y.mean())
    lines = [
        "## Domain EDA (Amazon Employee Access Challenge)",
        f"- Total rows: {len(df)}, positive (`ACTION=1`) rate: {pos_rate:.4%} ({int(y.sum())} pos / {int((y == 0).sum())} neg).",
    ]
    card_parts = []
    for col in FEATURE_COLUMNS:
        vc = df[col].value_counts()
        singletons = int((vc == 1).sum())
        card_parts.append(f"`{col}`={len(vc)} (singletons={singletons})")
    lines.append("- Feature cardinalities: " + ", ".join(card_parts))
    bijection = (
        df.groupby("ROLE_TITLE")["ROLE_CODE"].nunique().max() == 1
        and df.groupby("ROLE_CODE")["ROLE_TITLE"].nunique().max() == 1
    )
    if bijection:
        lines.append("- `ROLE_TITLE` and `ROLE_CODE` form an exact 1-to-1 bijection; avoid redundant duplicate encoding.")
    for col in ("RESOURCE", "MGR_ID", "ROLE_FAMILY_DESC"):
        vc = df[col].value_counts()
        freq = df[col].map(vc)
        singleton_mask = (freq == 1).to_numpy()
        freq_mask = (freq > 10).to_numpy()
        if singleton_mask.any() and freq_mask.any():
            lines.append(
                f"- `{col}` tail effect: singleton rows n={int(singleton_mask.sum())} "
                f"(pos_rate={float(y[singleton_mask].mean()):.3%}) vs freq>10 n={int(freq_mask.sum())} "
                f"(pos_rate={float(y[freq_mask].mean()):.3%})."
            )
    return "\n".join(lines)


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
    vals, targets, predictions, train_targets, train_predictions, fold_scores = [], [], [], [], [], []
    peak_rss = 0
    stage1_score = 0.5
    for index, (val, truth) in enumerate(data.folds):
        train_path, probe, probe_targets = data.fold_inputs(index)
        val_preds, probe_preds, rss = run_candidate(
            solution, None, val, probe,
            timeout_s=timeout_s - (time.monotonic() - started),
            scratch_dir=output_dir, train_path=train_path,
            num_threads=num_threads, gpu_mem_fraction=gpu_mem_fraction,
        )
        peak_rss = max(peak_rss, rss)
        fold_score = roc_auc(truth, val_preds)
        if index == 0:
            stage1_score = fold_score
            if prune_stage1 is not None and prune_stage1(stage1_score):
                return {
                    "status": "stage1_pruned",
                    "stage1_metric": stage1_score,
                    "peak_rss_kib": peak_rss,
                    "duration_s": time.monotonic() - started,
                }
        vals.append(val)
        targets.append(truth)
        predictions.append(val_preds)
        fold_scores.append(fold_score)
        train_targets.append(probe_targets)
        train_predictions.append(probe_preds)

    oof_preds = np.concatenate(predictions)
    oof_targets = np.concatenate(targets)
    all_train_targets = np.concatenate(train_targets)
    all_train_preds = np.concatenate(train_predictions)
    train_metric = roc_auc(all_train_targets, all_train_preds)
    report = diagnostics(
        pd.concat(vals, ignore_index=True), oof_targets, oof_preds, fold_scores, train_metric, parent,
    )
    np.save(output_dir / "oof_preds.npy", oof_preds, allow_pickle=False)
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return {
        "status": "evaluated",
        "stage1_metric": stage1_score,
        "peak_rss_kib": peak_rss,
        "duration_s": time.monotonic() - started,
        **report,
    }


def smoke_test(
    solution: Path, sample_dir: Path, *, timeout_s: float, scratch_dir: Path, num_threads: int = 2
) -> None:
    run_candidate(
        solution, pd.read_pickle(sample_dir / "train.pkl"), pd.read_pickle(sample_dir / "val.pkl"),
        None, timeout_s=timeout_s, scratch_dir=scratch_dir, num_threads=num_threads,
    )
