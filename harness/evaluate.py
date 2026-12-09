"""Frozen metric, candidate runner and validation diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from harness.prepare_data import COLUMNS, TARGET, elapsed_time
from harness.worker import validate_predictions


HARNESS = Path(__file__).resolve().parent


class IntegrityError(ValueError):
    pass


class CandidateError(RuntimeError):
    pass


def compute_harness_hashes(harness_dir: Path = HARNESS) -> dict[str, str]:
    hashes = {}
    for path in sorted(harness_dir.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            with path.open("rb") as stream:
                hashes[path.relative_to(harness_dir).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def verify_harness_integrity(expected: dict[str, str], harness_dir: Path = HARNESS) -> None:
    actual = compute_harness_hashes(harness_dir)
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    if changed:
        raise IntegrityError(f"Frozen harness integrity check failed: {', '.join(changed)}")


def rmsle(targets: np.ndarray, predictions: np.ndarray) -> float:
    targets = validate_predictions(targets, len(targets))
    predictions = validate_predictions(predictions, len(targets))
    if not len(targets):
        raise ValueError("RMSLE requires at least one observation")
    return float(np.sqrt(np.mean((np.log1p(predictions) - np.log1p(targets)) ** 2)))


def run_candidate(solution: Path, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame | None,
                  *, timeout_s: float, use_docker: bool = False,
                  docker_image: str = "autoresearch:local", scratch_dir: Path) -> tuple[np.ndarray, np.ndarray | None, int]:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    if timeout_s <= 0:
        raise CandidateError("Candidate wall-clock budget exhausted")
    deadline = time.monotonic() + timeout_s
    with tempfile.TemporaryDirectory(prefix="candidate-", dir=scratch_dir) as directory:
        stage = Path(directory).resolve()
        shutil.copyfile(solution, stage / "solution.py")
        shutil.copyfile(HARNESS / "worker.py", stage / "worker.py")
        train.to_pickle(stage / "train.pkl")
        val.to_pickle(stage / "val.pkl")
        if test is not None:
            test.to_pickle(stage / "test.pkl")
        env = {"PATH": os.defpath, "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        docker_name = f"autoresearch-{uuid.uuid4().hex}"
        command = [sys.executable, "-I", "worker.py"]
        process_env = env
        if use_docker:
            command = ["docker", "run", "--rm", "--name", docker_name, "--network", "none",
                       "--user", f"{os.getuid()}:{os.getgid()}", "--volume", f"{stage}:/io",
                       "--workdir", "/io"]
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
    probe = train.sample(n=min(256, len(train)), random_state=seed)
    rng = np.random.default_rng(seed)
    lengths = probe["POLYLINE"].map(len).to_numpy()
    prefixes = rng.integers(1, np.maximum(2, lengths))
    inputs = probe[COLUMNS].copy()
    inputs["POLYLINE"] = [points[:length] for points, length in zip(inputs["POLYLINE"], prefixes, strict=True)]
    return inputs, probe[TARGET].to_numpy()


def diagnostics(val: pd.DataFrame, targets: np.ndarray, predictions: np.ndarray,
                fold_scores: list[float], train_rmsle: float, parent: dict | None = None) -> dict:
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
    return {"train_rmsle": train_rmsle, "val_rmsle": score, "overfit_gap": score - train_rmsle,
            "mean_rmsle": float(np.mean(fold_scores)), "fold_std": float(np.std(fold_scores)),
            "fold_rmsle": fold_scores, "slices": slices,
            "lower_bound_violations": {"count": int(violations.sum()), "rate": float(violations.mean())}}


class ValidationData:
    def __init__(self, directory: Path):
        self.cutoffs = json.loads((directory / "metadata.json").read_text())["cutoffs"]
        self.corpus = pd.read_pickle(directory / "train.pkl")
        self.folds = [(pd.read_pickle(directory / f"val_{index}.pkl"),
                       np.load(directory / f"targets_{index}.npy", allow_pickle=False))
                      for index in range(len(self.cutoffs))]

    def training(self, fold: int) -> pd.DataFrame:
        return self.corpus.loc[self.corpus["TIMESTAMP"] + self.corpus[TARGET] < self.cutoffs[fold]].reset_index(drop=True)

    def targets(self) -> np.ndarray:
        return np.concatenate([targets for _, targets in self.folds])


def evaluate(solution: Path, data: ValidationData, output_dir: Path, harness_hashes: dict[str, str], *,
             timeout_s: float, stage1_threshold: float | None = None, parent: dict | None = None,
             use_docker: bool = False, docker_image: str = "autoresearch:local") -> dict:
    verify_harness_integrity(harness_hashes)
    if stage1_threshold is not None and (not math.isfinite(stage1_threshold) or stage1_threshold < 0):
        raise ValueError("Stage 1 threshold must be finite and non-negative")
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    vals, targets, predictions, train_targets, train_predictions, scores = [], [], [], [], [], []
    peak_rss = 0
    for index, (val, truth) in enumerate(data.folds):
        verify_harness_integrity(harness_hashes)
        train = data.training(index)
        probe, probe_targets = training_probe(train, index)
        val_preds, probe_preds, rss = run_candidate(
            solution, train, val, probe, timeout_s=timeout_s - (time.monotonic() - started),
            use_docker=use_docker, docker_image=docker_image, scratch_dir=output_dir,
        )
        scores.append(rmsle(truth, val_preds))
        peak_rss = max(peak_rss, rss)
        if index == 0 and stage1_threshold is not None and scores[0] > stage1_threshold:
            return {"status": "stage1_pruned", "stage1_rmsle": scores[0], "peak_rss_kib": peak_rss,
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
    return {"status": "evaluated", "stage1_rmsle": scores[0], "peak_rss_kib": peak_rss,
            "duration_s": time.monotonic() - started, **report}
