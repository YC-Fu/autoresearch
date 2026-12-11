"""Frozen metric, candidate runner and validation diagnostics."""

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

from autoresearch.task import CandidateError

from .prepare_data import COLUMNS, TARGET, elapsed_time
from .worker import validate_predictions


TASK_DIR = Path(__file__).resolve().parent


def log_residuals(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    targets = validate_predictions(targets, len(targets))
    predictions = validate_predictions(predictions, len(targets))
    return np.log1p(predictions) - np.log1p(targets)


def rmsle(targets: np.ndarray, predictions: np.ndarray) -> float:
    if not len(targets):
        raise ValueError("RMSLE requires at least one observation")
    return float(np.sqrt(np.mean(log_residuals(targets, predictions) ** 2)))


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
            process_env = None  # Docker CLI uses the caller's context. Container env is explicit.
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
                        pass  # The process group exited as the timeout expired.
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
    # Sample completed trips proportional to duration so probe matches snapshot length-biased physics.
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
        self.corpus = pd.read_pickle(directory / "train.pkl")
        self.folds = [(pd.read_pickle(directory / f"val_{index}.pkl"),
                       np.load(directory / f"targets_{index}.npy", allow_pickle=False))
                      for index in range(len(self.cutoffs))]
        self._cache_lock = threading.Lock()
        self._cache_dir: tempfile.TemporaryDirectory[str] | None = None
        self._fold_train_paths: dict[int, Path] = {}
        self._probe_cache: dict[int, tuple[pd.DataFrame, np.ndarray]] = {}

    def training(self, fold: int) -> pd.DataFrame:
        return self.corpus.loc[self.corpus["TIMESTAMP"] + self.corpus[TARGET] < self.cutoffs[fold]].reset_index(drop=True)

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
    return log_residuals(data.targets(), predictions)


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


def smoke_test(solution: Path, sample_dir: Path, *, timeout_s: float, use_docker: bool,
               docker_image: str, scratch_dir: Path) -> None:
    run_candidate(solution, pd.read_pickle(sample_dir / "train.pkl"), pd.read_pickle(sample_dir / "val.pkl"),
                  None, timeout_s=timeout_s, use_docker=use_docker, docker_image=docker_image,
                  scratch_dir=scratch_dir)
