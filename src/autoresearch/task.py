from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import tasks
from autoresearch.metrics import Direction, is_better


class IntegrityError(ValueError):
    """Task files differ from the frozen campaign snapshot."""


class CandidateError(RuntimeError):
    """A candidate failed to execute or violated the task's output contract."""


def validate_task_name(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Invalid task name: {name!r}")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def task_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if "__pycache__" in relative.parts:
            continue
        if path.is_symlink():
            raise ValueError(f"Symbolic links are not allowed in task directories: {relative}")
        if path.is_file():
            hashes[relative.as_posix()] = file_hash(path)
    return hashes


def verify_task_hashes(directory: Path, expected: dict[str, str]) -> None:
    actual = task_hashes(directory)
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    if changed:
        raise IntegrityError(f"Frozen task integrity check failed for {directory.name}: {', '.join(changed)}")


@dataclass(frozen=True)
class EnsembleResult:
    weights: dict[int, float]
    ensemble_metric: float
    best_single_metric: float
    best_single_id: int
    single_metrics: dict[int, float]
    gain: float
    loo_drops: dict[int, float]
    blended_oof: np.ndarray
    pairwise_corr: list[dict[str, object]]
    extra: dict[str, object]


@dataclass(frozen=True)
class Task:
    name: str
    directory: Path
    hashes: dict[str, str]
    metric_name: str
    direction: Direction
    load_validation: Callable[[Path], object]
    evaluate: Callable[..., dict]
    smoke_test: Callable[..., None]
    compute_residuals: Callable[[object, np.ndarray], np.ndarray]
    final_test: Callable[..., dict]
    mock_proposal: Callable[[str, str, int], tuple[str, dict]] | None
    final_test_ensemble: Callable[..., dict] | None = None
    evaluate_ensemble: Callable[..., EnsembleResult] | None = None
    ensemble_diagnostics: Callable[..., dict] | None = None

    @property
    def program_md_path(self) -> Path:
        return self.directory / "program.md"

    @property
    def baseline_solution_path(self) -> Path:
        return self.directory / "baseline" / "solution.py"

    @property
    def check_script_path(self) -> Path | None:
        path = self.directory / "check_solution.py"
        return path if path.is_file() else None

    def metadata(self) -> dict[str, str]:
        return {"task": self.name, "metric_name": self.metric_name, "direction": self.direction.value}

    def verify_integrity(self) -> None:
        verify_task_hashes(self.directory, self.hashes)


def pairwise_correlations(program_ids: list[int], matrix: np.ndarray) -> list[dict[str, object]]:
    """Compute pairwise Pearson correlations between columns of a 2D array."""
    pairs: list[dict[str, object]] = []
    n_models = len(program_ids)
    for i in range(n_models):
        a = np.asarray(matrix[:, i], dtype=np.float64)
        a_centered = a - float(np.mean(a))
        a_norm = float(np.linalg.norm(a_centered))
        for j in range(i + 1, n_models):
            b = np.asarray(matrix[:, j], dtype=np.float64)
            b_centered = b - float(np.mean(b))
            b_norm = float(np.linalg.norm(b_centered))
            if a_norm <= 1e-12 or b_norm <= 1e-12:
                corr = 1.0 if np.allclose(a, b) else 0.0
            else:
                corr = float(np.clip(np.dot(a_centered, b_centered) / (a_norm * b_norm), -1.0, 1.0))
            pairs.append({
                "a": int(program_ids[i]),
                "b": int(program_ids[j]),
                "corr": round(corr, 5),
            })
    return pairs


def _fit_residual_convex_weights(residual_matrix: np.ndarray) -> np.ndarray:
    n_models = residual_matrix.shape[1]
    if n_models == 1:
        return np.array([1.0], dtype=np.float64)
    init = np.full(n_models, 1.0 / n_models, dtype=np.float64)
    n_rows = max(1, residual_matrix.shape[0])

    def loss_and_grad(weights: np.ndarray) -> tuple[float, np.ndarray]:
        blended = residual_matrix @ weights
        loss = float(np.mean(blended ** 2))
        grad = (2.0 / n_rows) * (residual_matrix.T @ blended)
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


def default_evaluate_ensemble(
    task: Task,
    data: object,
    candidates: list[dict],
    *,
    min_weight: float = 0.05,
    max_members: int = 5,
) -> EnsembleResult:
    """Safe fallback ensemble evaluator for tasks without a custom evaluate_ensemble hook."""
    if not candidates:
        raise ValueError("Ensemble evaluation requires at least one candidate")
    program_ids = [int(c["program_id"]) for c in candidates]
    oofs = [np.asarray(c["oof"], dtype=np.float64) for c in candidates]
    residuals = [np.asarray(task.compute_residuals(data, oof), dtype=np.float64) for oof in oofs]
    residual_matrix = np.column_stack(residuals)
    oof_matrix = np.column_stack(oofs)
    pairwise_corr = pairwise_correlations(program_ids, residual_matrix)

    # Use provided primary_metric when available; otherwise fall back to residual RMSE for minimize tasks.
    single_metrics: dict[int, float] = {}
    has_primary = all(c.get("primary_metric") is not None for c in candidates)
    for pid, cand, res in zip(program_ids, candidates, residuals, strict=True):
        if has_primary:
            single_metrics[pid] = float(cand["primary_metric"])
        else:
            single_metrics[pid] = float(np.sqrt(np.mean(res ** 2)))

    best_single_idx = 0
    for idx in range(1, len(program_ids)):
        if is_better(single_metrics[program_ids[idx]], single_metrics[program_ids[best_single_idx]], task.direction):
            best_single_idx = idx
    best_single_id = program_ids[best_single_idx]
    best_single_metric = single_metrics[best_single_id]

    # Never optimize residual MSE on maximize tasks without a task-native metric hook.
    if len(candidates) == 1 or task.direction is Direction.MAXIMIZE or has_primary:
        return EnsembleResult(
            weights={best_single_id: 1.0},
            ensemble_metric=best_single_metric,
            best_single_metric=best_single_metric,
            best_single_id=best_single_id,
            single_metrics=single_metrics,
            gain=0.0,
            loo_drops={best_single_id: 0.0},
            blended_oof=oofs[best_single_idx].copy(),
            pairwise_corr=pairwise_corr,
            extra={"fallback": True},
        )

    raw_weights = _fit_residual_convex_weights(residual_matrix)
    keep_idx = [i for i, w in enumerate(raw_weights) if w >= min_weight]
    if len(keep_idx) > max_members:
        keep_idx = sorted(keep_idx, key=lambda i: raw_weights[i], reverse=True)[:max_members]
    if not keep_idx:
        keep_idx = [best_single_idx]
    weights = _fit_residual_convex_weights(residual_matrix[:, keep_idx])
    blended_res = residual_matrix[:, keep_idx] @ weights
    ensemble_metric = float(np.sqrt(np.mean(blended_res ** 2)))
    if not is_better(ensemble_metric, best_single_metric, task.direction):
        return EnsembleResult(
            weights={best_single_id: 1.0},
            ensemble_metric=best_single_metric,
            best_single_metric=best_single_metric,
            best_single_id=best_single_id,
            single_metrics=single_metrics,
            gain=0.0,
            loo_drops={best_single_id: 0.0},
            blended_oof=oofs[best_single_idx].copy(),
            pairwise_corr=pairwise_corr,
            extra={"fallback": True},
        )

    loo_drops: dict[int, float] = {}
    for pos, idx in enumerate(keep_idx):
        pid = program_ids[idx]
        if len(keep_idx) == 1:
            loo_drops[pid] = 0.0
        else:
            rem = [k for p, k in enumerate(keep_idx) if p != pos]
            rem_w = _fit_residual_convex_weights(residual_matrix[:, rem])
            loo_metric = float(np.sqrt(np.mean((residual_matrix[:, rem] @ rem_w) ** 2)))
            loo_drops[pid] = max(0.0, loo_metric - ensemble_metric)

    return EnsembleResult(
        weights={program_ids[idx]: float(w) for idx, w in zip(keep_idx, weights, strict=True)},
        ensemble_metric=ensemble_metric,
        best_single_metric=best_single_metric,
        best_single_id=best_single_id,
        single_metrics=single_metrics,
        gain=max(0.0, best_single_metric - ensemble_metric),
        loo_drops=loo_drops,
        blended_oof=oof_matrix[:, keep_idx] @ weights,
        pairwise_corr=pairwise_corr,
        extra={"fallback": True},
    )


def evaluate_task_ensemble(
    task: Task,
    data: object,
    candidates: list[dict],
    *,
    min_weight: float = 0.05,
    max_members: int = 5,
) -> EnsembleResult:
    """Single authoritative ensemble evaluation entry point for Director, acceptance, and tests."""
    if task.evaluate_ensemble is not None:
        return task.evaluate_ensemble(data, candidates, min_weight=min_weight, max_members=max_members)
    return default_evaluate_ensemble(task, data, candidates, min_weight=min_weight, max_members=max_members)


def load_task(name: str, *, expected_hashes: dict[str, str] | None = None) -> Task:
    validate_task_name(name)
    directory = Path(tasks.__file__).resolve().parent / name
    if not directory.is_dir():
        raise FileNotFoundError(f"Unknown task {name!r}: {directory}")
    if directory.is_symlink():
        raise ValueError(f"Task directory cannot be a symbolic link: {directory}")
    if expected_hashes is None:
        hashes = task_hashes(directory)
    else:
        verify_task_hashes(directory, expected_hashes)
        hashes = expected_hashes
    for filename in ("__init__.py", "program.md", "baseline/solution.py"):
        if filename not in hashes:
            raise FileNotFoundError(f"Task {name!r} requires {directory / filename}")
    module = import_module(f"tasks.{name}")
    metric_name = module.metric_name
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError(f"Task {name!r} requires a non-empty metric_name")
    direction = Direction(module.direction)
    hooks = {}
    for hook in ("load_validation", "evaluate", "smoke_test", "compute_residuals", "final_test"):
        function = getattr(module, hook, None)
        if not callable(function):
            raise TypeError(f"Task {name!r} must define a callable {hook}")
        hooks[hook] = function
    mock_proposal = getattr(module, "mock_proposal", None)
    if mock_proposal is not None and not callable(mock_proposal):
        raise TypeError(f"Task {name!r} mock_proposal must be callable")
    final_test_ensemble = getattr(module, "final_test_ensemble", None)
    if final_test_ensemble is not None and not callable(final_test_ensemble):
        raise TypeError(f"Task {name!r} final_test_ensemble must be callable")
    evaluate_ensemble = getattr(module, "evaluate_ensemble", None)
    if evaluate_ensemble is not None and not callable(evaluate_ensemble):
        raise TypeError(f"Task {name!r} evaluate_ensemble must be callable")
    ensemble_diagnostics = getattr(module, "ensemble_diagnostics", None)
    if ensemble_diagnostics is not None and not callable(ensemble_diagnostics):
        raise TypeError(f"Task {name!r} ensemble_diagnostics must be callable")
    return Task(
        name, directory, hashes, metric_name, direction,
        mock_proposal=mock_proposal,
        final_test_ensemble=final_test_ensemble,
        evaluate_ensemble=evaluate_ensemble,
        ensemble_diagnostics=ensemble_diagnostics,
        **hooks,
    )
