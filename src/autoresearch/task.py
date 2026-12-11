from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

import tasks
from autoresearch.metrics import Direction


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
    return Task(name, directory, hashes, metric_name, direction, mock_proposal=mock_proposal,
                final_test_ensemble=final_test_ensemble, **hooks)
