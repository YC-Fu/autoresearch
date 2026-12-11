from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlparse

import yaml

from autoresearch.task import validate_task_name


ROOT = Path(__file__).resolve().parents[2]
ROUTING_MODES = ("standard", "fast_first", "fast_only")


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
class ModelsConfig:
    fast: ModelSpec
    strong: ModelSpec


@dataclass(frozen=True)
class SearchConfig:
    islands: int = 3
    max_evaluations: int = 8
    num_samplers: int = 1
    num_evaluators: int = 1
    max_pending_jobs: int = 1
    reset_every: int = 18
    stagnation_threshold: int = 3
    stage1_margin: float = 0.20
    acceptance_alpha: float = 0.25
    acceptance_epsilon: float = 0.0
    prune_every: int = 0
    island_top_k: int = 5
    sampling_temperature: float = 0.015
    complementarity_gain: float = 0.002
    island_charters: tuple[str, ...] = ()
    routing_mode: str = "standard"
    strong_cooldown: int = 4

    def __post_init__(self) -> None:
        from math import isfinite

        if isinstance(self.island_charters, list):
            object.__setattr__(self, "island_charters", tuple(self.island_charters))
        if not isinstance(self.island_charters, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in self.island_charters
        ):
            raise ValueError("Invalid island_charters: expected sequence of non-empty strings")
        if self.routing_mode not in ROUTING_MODES:
            raise ValueError(f"Invalid routing_mode: expected one of {', '.join(ROUTING_MODES)}")

        for field in fields(self):
            if field.name in {"island_charters", "routing_mode"}:
                continue
            value = getattr(self, field.name)
            if field.type == "int":
                minimum = 0 if field.name in {"reset_every", "prune_every", "strong_cooldown"} else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"Invalid {field.name}: expected integer >= {minimum}")
            elif field.name == "sampling_temperature":
                if type(value) not in {int, float} or not isfinite(value) or value <= 0:
                    raise ValueError("Invalid sampling_temperature: expected positive finite number")
            elif type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field.name}: expected finite non-negative number")

        if self.island_charters and len(self.island_charters) != self.islands:
            raise ValueError("Invalid island_charters: length must match islands when provided")


@dataclass(frozen=True)
class AblationConfig:
    enable_memory: bool = True
    enable_feedback: bool = True
    enable_planning: bool = True
    strong_model_escalation: bool = True
    enable_cascade: bool = True
    enable_complementarity: bool = True

    def __post_init__(self) -> None:
        for field in fields(self):
            if type(getattr(self, field.name)) is not bool:
                raise ValueError(f"{field.name} must be boolean")


@dataclass(frozen=True)
class ExecutionConfig:
    adapter: str = "mock"
    use_docker: bool = False
    docker_image: str = "autoresearch:local"
    timeout_s: int = 600
    smoke_timeout_s: int = 30
    prepared_dir: str = "data/prepared"
    sample_dir: str = "data/sample"
    runs_dir: str = "runs"

    def __post_init__(self) -> None:
        if self.adapter not in {"mock", "pi"} or type(self.use_docker) is not bool:
            raise ValueError("Expected adapter mock or pi and boolean use_docker")
        for name in ("timeout_s", "smoke_timeout_s"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("docker_image", "prepared_dir", "sample_dir", "runs_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class Config:
    task: str
    models: ModelsConfig
    search: SearchConfig
    ablation: AblationConfig
    execution: ExecutionConfig

    def __post_init__(self) -> None:
        validate_task_name(self.task)


def read_yaml(path: Path, stack: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in stack:
        raise ValueError(f"Cyclic YAML inheritance: {path}")
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    if "extends" not in values:
        return values
    parent = values.pop("extends")
    if not isinstance(parent, str) or not parent:
        raise ValueError(f"Expected extends path in {path}")
    base = read_yaml(path.parent / parent, (*stack, path))
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    return base


def load_config(path: Path, env_path: Path = ROOT / ".env") -> Config:
    load_env(env_path)
    raw = read_yaml(path)
    if set(raw) != {"task", "models", "search", "ablation", "execution"}:
        raise ValueError("Configuration requires task, models, search, ablation and execution")
    return Config(
        raw["task"],
        ModelsConfig(**{tier: ModelSpec(**spec) for tier, spec in raw["models"].items()}),
        SearchConfig(**raw["search"]), AblationConfig(**raw["ablation"]),
        ExecutionConfig(**raw["execution"]),
    )
