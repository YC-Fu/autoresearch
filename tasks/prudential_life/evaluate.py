"""Frozen QWK metric, isolated candidate runner and slice diagnostics for Prudential."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from autoresearch.task import CandidateError

from .prepare_data import FEATURE_COLUMNS, TARGET
from .worker import validate_predictions


TASK_DIR = Path(__file__).resolve().parent
KEYWORD_COLUMNS = [f"Medical_Keyword_{i}" for i in range(1, 49)]


def discretize_predictions(predictions: np.ndarray) -> np.ndarray:
    validated = validate_predictions(predictions, len(predictions))
    return np.clip(np.rint(validated), 1, 8).astype(np.int64)


def qwk(targets: np.ndarray, predictions: np.ndarray) -> float:
    if not len(targets):
        raise ValueError("QWK requires at least one observation")
    y_true = np.asarray(targets, dtype=np.int64)
    y_pred = discretize_predictions(predictions)
    if np.unique(y_true).size < 2 and np.unique(y_pred).size < 2:
        return 1.0 if y_true[0] == y_pred[0] else 0.0
    score = float(cohen_kappa_score(y_true, y_pred, labels=list(range(1, 9)), weights="quadratic"))
    return 0.0 if not np.isfinite(score) else score


def ordinal_residuals(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    y_true = np.asarray(targets, dtype=np.float64)
    y_pred = np.clip(validate_predictions(predictions, len(y_true)), 1.0, 8.0)
    return y_pred - y_true


def run_candidate(solution: Path, train: pd.DataFrame | None, val: pd.DataFrame, test: pd.DataFrame | None,
                  *, timeout_s: float, use_docker: bool = False,
                  docker_image: str = "autoresearch:local", scratch_dir: Path,
                  train_path: Path | None = None) -> tuple[np.ndarray, np.ndarray | None, int]:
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
        env = {"PATH": os.defpath, "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        if resolved_train is not None and not use_docker:
            env["AUTORESEARCH_TRAIN_PKL"] = str(resolved_train)
        docker_name = f"autoresearch-{uuid.uuid4().hex}"
        command = [sys.executable, "-I", "worker.py"]
        process_env = env
        if use_docker:
            command = ["docker", "run", "--rm", "--name", docker_name, "--network", "none",
                       "--user", f"{os.getuid()}:{os.getgid()}", "--volume", f"{stage}:/io",
                       "--workdir", "/io"]
            if resolved_train is not None:
                command.extend(["--volume", f"{resolved_train}:/io/train.pkl:ro"])
            for key, value in env.items():
                if key != "PATH":
                    command.extend(["--env", f"{key}={value}"])
            command.extend([docker_image, "python", "-I", "worker.py"])
            process_env = None
        started = time.monotonic()
        if started >= deadline:
            raise CandidateError(f"Candidate exceeded {timeout_s:g}s wall-clock timeout during input staging")
        with (stage / "worker.log").open("w+", encoding="utf-8", errors="replace") as log:
            with subprocess.Popen(command, cwd=stage, env=process_env, stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True) as process:
                try:
                    process.wait(timeout=deadline - started)
                except subprocess.TimeoutExpired as exc:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    if use_docker:
                        subprocess.run(["docker", "rm", "-f", docker_name], capture_output=True, timeout=10)
                    raise CandidateError(f"Candidate exceeded {timeout_s:g}s wall-clock timeout") from exc
                if process.returncode:
                    log.seek(max(0, log.tell() - 4096))
                    raise CandidateError(f"Candidate exited with code {process.returncode}:\n" + log.read())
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
    n = min(2048, len(train))
    probe = train.sample(n=n, random_state=seed).reset_index(drop=True)
    return probe[FEATURE_COLUMNS].copy(), probe[TARGET].to_numpy(dtype=np.int64)


def diagnostics(val: pd.DataFrame, targets: np.ndarray, predictions: np.ndarray,
                fold_scores: list[float], train_metric: float, parent: dict | None = None) -> dict:
    y_true = np.asarray(targets, dtype=np.int64)
    y_disc = discretize_predictions(predictions)
    y_cont = np.clip(validate_predictions(predictions, len(y_true)), 1.0, 8.0)

    bmi = val["BMI"].to_numpy(dtype=np.float64)
    kw_count = val[KEYWORD_COLUMNS].to_numpy(dtype=np.int64).sum(axis=1)
    na_count = val.isna().sum(axis=1).to_numpy(dtype=np.int64)

    qwk_groups = {
        "BMI": {
            "<0.38": bmi < 0.38,
            "0.38-0.46": (bmi >= 0.38) & (bmi < 0.46),
            "0.46-0.56": (bmi >= 0.46) & (bmi < 0.56),
            ">=0.56": bmi >= 0.56,
        },
        "medical_keywords": {
            "0": kw_count == 0,
            "1-2": (kw_count >= 1) & (kw_count <= 2),
            "3-5": (kw_count >= 3) & (kw_count <= 5),
            ">5": kw_count > 5,
        },
        "missing_fields": {
            "<=5": na_count <= 5,
            "6": na_count == 6,
            "7": na_count == 7,
            ">=8": na_count >= 8,
        },
    }
    slices: dict[str, dict] = {}
    for group, masks in qwk_groups.items():
        slices[group] = {}
        for name, mask in masks.items():
            score = qwk(y_true[mask], y_cont[mask]) if mask.any() else None
            entry: dict[str, object] = {"count": int(mask.sum()), "qwk": round(score, 5) if score is not None else None}
            if parent is not None and group in parent.get("slices", {}):
                previous = parent["slices"][group][name].get("qwk")
                entry["delta_vs_parent"] = round(score - previous, 5) if score is not None and previous is not None else None
            slices[group][name] = entry

    per_class: dict[str, dict] = {}
    for cls in range(1, 9):
        mask = y_true == cls
        key = str(cls)
        if mask.any():
            mae = float(np.mean(np.abs(y_disc[mask] - cls)))
            exact = float(np.mean(y_disc[mask] == cls))
            mean_pred = float(np.mean(y_cont[mask]))
        else:
            mae = exact = mean_pred = None
        entry = {
            "count": int(mask.sum()),
            "pred_count": int((y_disc == cls).sum()),
            "exact_acc": round(exact, 4) if exact is not None else None,
            "mae": round(mae, 4) if mae is not None else None,
            "mean_pred": round(mean_pred, 3) if mean_pred is not None else None,
        }
        if parent is not None and "Response" in parent.get("slices", {}):
            previous = parent["slices"]["Response"][key].get("mae")
            entry["mae_delta_vs_parent"] = round(mae - previous, 4) if mae is not None and previous is not None else None
        per_class[key] = entry
    slices["Response"] = per_class

    score = qwk(y_true, y_cont)
    return {
        "train_metric": round(train_metric, 6),
        "primary_metric": score,
        "overfit_gap": round(train_metric - score, 6),
        "mean_metric": float(np.mean(fold_scores)),
        "fold_std": float(np.std(fold_scores)),
        "fold_metrics": [round(float(s), 6) for s in fold_scores],
        "oof_rmse": round(float(np.sqrt(np.mean((y_cont - y_true) ** 2))), 5),
        "slices": slices,
    }


class ValidationData:
    def __init__(self, directory: Path):
        meta = json.loads((directory / "metadata.json").read_text())
        self.n_folds = int(meta["n_folds"])
        self.corpus = pd.read_pickle(directory / "train.pkl")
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

    def training(self, fold: int) -> pd.DataFrame:
        return self.corpus.loc[self.fold_ids != fold].reset_index(drop=True)

    def fold_inputs(self, fold: int) -> tuple[Path, pd.DataFrame, np.ndarray]:
        with self._cache_lock:
            if fold not in self._fold_train_paths:
                if self._cache_dir is None:
                    self._cache_dir = tempfile.TemporaryDirectory(prefix="autoresearch-prudential-folds-")
                cache_root = Path(self._cache_dir.name)
                train = self.training(fold)
                tmp_path = cache_root / f".train_fold_{fold}.tmp.pkl"
                target_path = cache_root / f"train_fold_{fold}.pkl"
                train.to_pickle(tmp_path)
                os.chmod(tmp_path, 0o444)
                os.replace(tmp_path, target_path)
                self._fold_train_paths[fold] = target_path
                self._probe_cache[fold] = training_probe(train, fold)
            probe, probe_targets = self._probe_cache[fold]
            return self._fold_train_paths[fold], probe, probe_targets

    def close(self) -> None:
        with self._cache_lock:
            self._fold_train_paths.clear()
            self._probe_cache.clear()
            if self._cache_dir is not None:
                self._cache_dir.cleanup()
                self._cache_dir = None

    def targets(self) -> np.ndarray:
        return np.concatenate([targets for _, targets in self.folds])


def compute_residuals(data: ValidationData, predictions: np.ndarray) -> np.ndarray:
    return ordinal_residuals(data.targets(), predictions)


def evaluate(solution: Path, data: ValidationData, output_dir: Path, *, timeout_s: float,
             prune_stage1: Callable[[float], bool] | None = None, parent: dict | None = None,
             use_docker: bool = False, docker_image: str = "autoresearch:local") -> dict:
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    vals, targets, predictions, train_targets, train_predictions, scores = [], [], [], [], [], []
    peak_rss = 0
    for index, (val, truth) in enumerate(data.folds):
        train_path, probe, probe_targets = data.fold_inputs(index)
        val_preds, probe_preds, rss = run_candidate(
            solution, None, val, probe, timeout_s=timeout_s - (time.monotonic() - started),
            use_docker=use_docker, docker_image=docker_image, scratch_dir=output_dir,
            train_path=train_path,
        )
        scores.append(qwk(truth, val_preds))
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
                         qwk(np.concatenate(train_targets), np.concatenate(train_predictions)), parent)
    np.save(output_dir / "oof_preds.npy", oof_preds, allow_pickle=False)
    (output_dir / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return {"status": "evaluated", "stage1_metric": scores[0], "peak_rss_kib": peak_rss,
            "duration_s": time.monotonic() - started, **report}


def smoke_test(solution: Path, sample_dir: Path, *, timeout_s: float, use_docker: bool,
               docker_image: str, scratch_dir: Path) -> None:
    run_candidate(solution, pd.read_pickle(sample_dir / "train.pkl"), pd.read_pickle(sample_dir / "val.pkl"),
                  None, timeout_s=timeout_s, use_docker=use_docker, docker_image=docker_image,
                  scratch_dir=scratch_dir)
