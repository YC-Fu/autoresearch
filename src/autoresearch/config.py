from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import isfinite
import os
from pathlib import Path
from urllib.parse import urlparse

import yaml

from autoresearch.task import validate_task_name


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "configs" / "models"
TASKS_DIR = ROOT / "configs" / "tasks"


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key.isascii() or not key.isidentifier():
            raise ValueError(f"Invalid environment assignment in {path}: {key}")
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"Unterminated environment value in {path}: {key}")
            value = value[1:-1]
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    base_url_env: str
    api_key_env: str
    model_id: str
    reasoning_effort: str
    timeout_s: int
    max_tokens: int = 32768

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in {"timeout_s", "max_tokens"}:
                if type(value) is not int or value <= 0:
                    raise ValueError(f"model {field.name} must be a positive integer")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field.name} must be a non-empty string")
        for name in (self.base_url_env, self.api_key_env):
            if not name.isascii() or not name.isidentifier():
                raise ValueError(f"Invalid environment variable name: {name}")

    def resolve_runtime(self) -> dict:
        for name in (self.base_url_env, self.api_key_env):
            if not os.environ.get(name, "").strip():
                raise ValueError(f"Missing environment variable: {name}")
        base_url = os.environ[self.base_url_env].strip()
        url = urlparse(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
            raise ValueError(f"Invalid endpoint URL in {self.base_url_env}")
        return dict(base_url=base_url, api_key=os.environ[self.api_key_env],
                    model_id=self.model_id, reasoning_effort=self.reasoning_effort,
                    timeout_s=self.timeout_s, max_tokens=self.max_tokens)


@dataclass(frozen=True)
class TaskSpec:
    task: str
    prepared_dir: str
    sample_dir: str
    timeout_s: int
    stage1_margin: float
    sampling_temperature: float

    def __post_init__(self) -> None:
        validate_task_name(self.task)
        for name in ("prepared_dir", "sample_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("timeout_s must be a positive integer")
        if type(self.stage1_margin) not in {int, float} or not isfinite(self.stage1_margin) or self.stage1_margin < 0:
            raise ValueError("Invalid stage1_margin: expected finite non-negative number")
        if (type(self.sampling_temperature) not in {int, float}
                or not isfinite(self.sampling_temperature) or self.sampling_temperature <= 0):
            raise ValueError("Invalid sampling_temperature: expected positive finite number")


@dataclass(frozen=True)
class ModelsConfig:
    flash: ModelSpec
    pro: ModelSpec | None = None


@dataclass(frozen=True)
class SearchConfig:
    islands: int = 3
    max_evaluations: int = 20
    num_agents: int = 1
    num_evaluators: int = 1
    pro_coding: bool = False
    reset_every: int = 25
    stage1_margin: float = 0.20
    sampling_temperature: float = 0.015
    stagnation_threshold: int = 4
    island_top_k: int = 5
    acceptance_alpha: float = 0.25
    overfit_beta: float = 0.08
    overfit_margin: float = 0.025
    complementarity_gain: float = 0.002
    max_island_lead: int = 2
    crossover_cooldown: int = 2

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type == "bool":
                if type(value) is not bool:
                    raise ValueError(f"Invalid {field.name}: expected boolean")
            elif field.type == "int":
                minimum = 0 if field.name in {"reset_every", "max_island_lead", "crossover_cooldown"} else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"Invalid {field.name}: expected integer >= {minimum}")
            elif field.name == "sampling_temperature":
                if type(value) not in {int, float} or not isfinite(value) or value <= 0:
                    raise ValueError("Invalid sampling_temperature: expected positive finite number")
            elif type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field.name}: expected finite non-negative number")

    @property
    def max_pending_jobs(self) -> int:
        return 1 if self.islands == 1 else max(self.num_agents, self.num_evaluators) + 1

    @property
    def replan_cooldown(self) -> int:
        return max(8, self.max_evaluations // 5)

    @property
    def milestone_replan_every(self) -> int:
        return max(self.replan_cooldown, 3 * self.islands)

    @property
    def replan_tail_guard(self) -> int:
        return 4

    @property
    def reset_tail_guard(self) -> int:
        if self.reset_every <= 1:
            return 1
        return min(self.reset_every - 1, 2 * self.islands)


@dataclass(frozen=True)
class AblationConfig:
    enable_memory: bool = True
    enable_feedback: bool = True
    enable_planning: bool = True

    def __post_init__(self) -> None:
        for field in fields(self):
            if type(getattr(self, field.name)) is not bool:
                raise ValueError(f"{field.name} must be boolean")


@dataclass(frozen=True)
class ExecutionConfig:
    timeout_s: int = 600
    prepared_dir: str = "data/prepared"
    sample_dir: str = "data/sample"

    def __post_init__(self) -> None:
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("timeout_s must be a positive integer")
        for name in ("prepared_dir", "sample_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    @property
    def smoke_timeout_s(self) -> int:
        return min(120, max(30, self.timeout_s // 4))


@dataclass(frozen=True)
class Config:
    task: str
    models: ModelsConfig
    search: SearchConfig
    ablation: AblationConfig
    execution: ExecutionConfig

    def __post_init__(self) -> None:
        validate_task_name(self.task)
        if self.search.pro_coding and self.models.pro is None:
            raise ValueError("--pro-coding requires --pro-model")
        if self.models.pro is not None and not self.search.pro_coding and not self.ablation.enable_planning:
            raise ValueError("--pro-model has no active role when --no-planning is set without --pro-coding")

    @property
    def uses_pro_model(self) -> bool:
        return self.models.pro is not None and (self.ablation.enable_planning or self.search.pro_coding)

    @property
    def planner_tier(self) -> str:
        return "pro" if self.models.pro is not None else "flash"

    @property
    def planner_model(self) -> ModelSpec:
        return self.models.pro if self.models.pro is not None else self.models.flash


def read_yaml(path: Path) -> dict:
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return values


def list_model_profiles(models_dir: Path = MODELS_DIR) -> list[str]:
    if not models_dir.is_dir():
        return []
    return sorted(path.stem for path in models_dir.glob("*.yaml") if path.is_file())


def list_task_profiles(tasks_dir: Path = TASKS_DIR) -> list[str]:
    if not tasks_dir.is_dir():
        return []
    return sorted(path.stem for path in tasks_dir.glob("*.yaml") if path.is_file())


def load_model_spec(ref: str | Path | dict | ModelSpec, *, models_dir: Path = MODELS_DIR) -> ModelSpec:
    if isinstance(ref, ModelSpec):
        return ref
    if isinstance(ref, dict):
        return ModelSpec(**ref)
    if not isinstance(ref, (str, Path)):
        raise ValueError(f"Invalid model reference: {ref!r}")
    text = str(ref).strip()
    if not text:
        raise ValueError("Model reference must be a non-empty string")
    candidate = Path(text)
    if candidate.suffix in {".yaml", ".yml"} or "/" in text or "\\" in text:
        path = candidate if candidate.is_absolute() else (ROOT / candidate if not candidate.exists() else candidate)
    else:
        path = models_dir / f"{text}.yaml"
    if not path.is_file():
        available = ", ".join(list_model_profiles(models_dir)) or "(none)"
        raise FileNotFoundError(f"Unknown model profile {text!r}: expected {path} (available: {available})")
    return ModelSpec(**read_yaml(path))


def load_task_spec(task: str, *, tasks_dir: Path = TASKS_DIR) -> TaskSpec:
    validate_task_name(task)
    path = tasks_dir / f"{task}.yaml"
    if not path.is_file():
        available = ", ".join(list_task_profiles(tasks_dir)) or "(none)"
        raise FileNotFoundError(f"Unknown task config {task!r}: expected {path} (available: {available})")
    raw = read_yaml(path)
    expected = {"prepared_dir", "sample_dir", "timeout_s", "stage1_margin", "sampling_temperature"}
    if set(raw) != expected:
        raise ValueError(f"Task config {path} requires exactly {', '.join(sorted(expected))}")
    return TaskSpec(task=task, **raw)


def build_config(
    *,
    task: str,
    flash_model: str | Path | ModelSpec,
    islands: int,
    num_agents: int,
    num_evaluators: int,
    max_evaluations: int = 20,
    pro_model: str | Path | ModelSpec | None = None,
    pro_coding: bool = False,
    reset_every: int = 25,
    max_island_lead: int = 2,
    timeout_s: int | None = None,
    flash_effort: str | None = None,
    pro_effort: str | None = None,
    ablation: AblationConfig | None = None,
    prepared_dir: str | None = None,
    sample_dir: str | None = None,
    env_path: Path = ROOT / ".env",
    tasks_dir: Path = TASKS_DIR,
    models_dir: Path = MODELS_DIR,
) -> Config:
    load_env(env_path)
    task_spec = load_task_spec(task, tasks_dir=tasks_dir)
    flash = load_model_spec(flash_model, models_dir=models_dir)
    if flash_effort is not None:
        flash = replace(flash, reasoning_effort=flash_effort)
    pro = load_model_spec(pro_model, models_dir=models_dir) if pro_model is not None else None
    if pro_effort is not None:
        if pro is None:
            raise ValueError("--pro-effort requires --pro-model")
        pro = replace(pro, reasoning_effort=pro_effort)
    return Config(
        task=task_spec.task,
        models=ModelsConfig(flash=flash, pro=pro),
        search=SearchConfig(
            islands=islands,
            max_evaluations=max_evaluations,
            num_agents=num_agents,
            num_evaluators=num_evaluators,
            pro_coding=pro_coding,
            reset_every=reset_every,
            max_island_lead=max_island_lead,
            stage1_margin=task_spec.stage1_margin,
            sampling_temperature=task_spec.sampling_temperature,
        ),
        ablation=ablation if ablation is not None else AblationConfig(),
        execution=ExecutionConfig(
            timeout_s=task_spec.timeout_s if timeout_s is None else timeout_s,
            prepared_dir=task_spec.prepared_dir if prepared_dir is None else prepared_dir,
            sample_dir=task_spec.sample_dir if sample_dir is None else sample_dir,
        ),
    )
