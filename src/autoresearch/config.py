from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import isfinite
import os
from pathlib import Path
import re
from urllib.parse import urlparse

import yaml


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "configs" / "models"
TASKS_DIR = ROOT / "configs" / "tasks"
WSL_CUDA_LIB = "/usr/lib/wsl/lib"

# Single-source defaults shared across SearchConfig, Store, Stacking, Advisor, and task hooks.
DEFAULT_ENSEMBLE_MAX_MEMBERS = 8
DEFAULT_ENSEMBLE_MAX_POOL = 16
DEFAULT_ENSEMBLE_MIN_WEIGHT = 0.05
DEFAULT_ENSEMBLE_CORR_THRESHOLD = 0.990
DEFAULT_ENSEMBLE_MAX_PER_BRANCH = 3
DEFAULT_STAGNATION_LIMIT = 3
DEFAULT_HIGH_CORR_THRESHOLD = 0.975


def validate_task_name(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Invalid task name: {name!r}")

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "LIGHTGBM_NUM_THREADS",
    "AUTORESEARCH_NUM_THREADS",
)


def default_evaluator_threads(num_evaluators: int, cpu_count: int | None = None) -> int:
    """Allocate CPU threads per evaluator while leaving 4 cores of system headroom."""
    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 8)
    return min(6, max(2, (cores - 4) // max(1, int(num_evaluators))))


def build_worker_env(
    num_threads: int,
    *,
    gpu_mem_fraction: float | None = None,
    extra: dict[str, str] | None = None,
    isolated: bool = True,
) -> dict[str, str]:
    """Build subprocess environment with bounded CPU threads and WSL/CUDA GPU passthrough."""
    threads = str(max(1, int(num_threads)))
    if isolated:
        env: dict[str, str] = {"PATH": os.defpath, "LANG": "C.UTF-8"}
    else:
        env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for var in THREAD_ENV_VARS:
        env[var] = threads

    # Preserve WSL CUDA driver passthrough and CUDA device visibility.
    ld_parts: list[str] = []
    if Path(WSL_CUDA_LIB).is_dir():
        ld_parts.append(WSL_CUDA_LIB)
    host_ld = os.environ.get("LD_LIBRARY_PATH", "")
    for item in host_ld.split(":"):
        if item and item not in ld_parts:
            ld_parts.append(item)
    if ld_parts:
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:256")
    if gpu_mem_fraction is not None:
        env["AUTORESEARCH_GPU_MEM_FRACTION"] = f"{max(0.1, min(0.95, float(gpu_mem_fraction))):.2f}"
    if extra:
        env.update(extra)
    return env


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
    service_tier: str | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in {"timeout_s", "max_tokens"}:
                if type(value) is not int or value <= 0:
                    raise ValueError(f"model {field.name} must be a positive integer")
            elif field.name == "service_tier":
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    raise ValueError("service_tier must be a non-empty string when set")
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
        return dict(
            base_url=base_url,
            api_key=os.environ[self.api_key_env],
            model_id=self.model_id,
            reasoning_effort=self.reasoning_effort,
            timeout_s=self.timeout_s,
            max_tokens=self.max_tokens,
            service_tier=self.service_tier.strip() if self.service_tier is not None else None,
        )


@dataclass(frozen=True)
class TaskSpec:
    task: str
    prepared_dir: str
    sample_dir: str
    timeout_s: int
    soft_runtime_s: int
    stage1_margin: float
    fold_std_weight: float
    overfit_weight: float
    overfit_margin: float
    ensemble_min_gain: float

    def __post_init__(self) -> None:
        validate_task_name(self.task)
        for name in ("prepared_dir", "sample_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("timeout_s", "soft_runtime_s"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("stage1_margin", "fold_std_weight", "overfit_weight", "overfit_margin", "ensemble_min_gain"):
            value = getattr(self, name)
            if type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}: expected finite non-negative number")


@dataclass(frozen=True)
class ModelsConfig:
    main: ModelSpec
    advisor: ModelSpec | None = None


@dataclass(frozen=True)
class SearchConfig:
    max_evaluations: int = 30
    num_agents: int = 2
    num_evaluators: int = 2
    stage1_margin: float = 0.20
    soft_runtime_s: int = 300
    fold_std_weight: float = 0.10
    overfit_weight: float = 0.05
    overfit_margin: float = 0.025
    ensemble_min_gain: float = 0.0003
    milestone_every: int | None = None
    max_active_branches: int = 4
    ensemble_max_members: int = DEFAULT_ENSEMBLE_MAX_MEMBERS
    ensemble_max_pool: int = DEFAULT_ENSEMBLE_MAX_POOL
    ensemble_min_weight: float = DEFAULT_ENSEMBLE_MIN_WEIGHT
    ensemble_corr_threshold: float = DEFAULT_ENSEMBLE_CORR_THRESHOLD
    stagnation_limit: int = DEFAULT_STAGNATION_LIMIT
    high_corr_threshold: float = DEFAULT_HIGH_CORR_THRESHOLD

    def __post_init__(self) -> None:
        positive_ints = {
            "max_evaluations",
            "num_agents",
            "num_evaluators",
            "soft_runtime_s",
            "max_active_branches",
            "ensemble_max_members",
            "ensemble_max_pool",
            "stagnation_limit",
        }
        unit_interval = {"ensemble_min_weight", "ensemble_corr_threshold", "high_corr_threshold"}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "milestone_every":
                if value is not None and (type(value) is not int or value < 1):
                    raise ValueError("Invalid milestone_every: expected positive integer or None")
            elif field.name in positive_ints:
                if type(value) is not int or value < 1:
                    raise ValueError(f"Invalid {field.name}: expected integer >= 1")
            elif field.name in unit_interval:
                if type(value) not in {int, float} or not isfinite(value) or not (0.0 <= value <= 1.0):
                    raise ValueError(f"Invalid {field.name}: expected finite number in [0, 1]")
            elif type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field.name}: expected finite non-negative number")

    @property
    def max_pending_jobs(self) -> int:
        return max(self.num_agents, self.num_evaluators)

    @property
    def resolved_milestone_every(self) -> int:
        return self.milestone_every if self.milestone_every is not None else max(5, self.max_evaluations // 5)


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
    evaluator_threads: int | None = None
    sandbox_threads: int = 2

    def __post_init__(self) -> None:
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("timeout_s must be a positive integer")
        if self.evaluator_threads is not None and (type(self.evaluator_threads) is not int or self.evaluator_threads < 1):
            raise ValueError("evaluator_threads must be a positive integer or None")
        if type(self.sandbox_threads) is not int or self.sandbox_threads < 1:
            raise ValueError("sandbox_threads must be a positive integer")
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
        if self.models.advisor is not None and not self.ablation.enable_planning:
            raise ValueError("--advisor-model has no active role when --no-planning is set")

    @property
    def uses_advisor_model(self) -> bool:
        return self.models.advisor is not None and self.ablation.enable_planning

    @property
    def advisor_tier(self) -> str:
        return "advisor" if self.models.advisor is not None else "main"

    @property
    def advisor_model(self) -> ModelSpec:
        return self.models.advisor if self.models.advisor is not None else self.models.main

    @property
    def research_model(self) -> ModelSpec:
        return self.models.main

    @property
    def resolved_evaluator_threads(self) -> int:
        if self.execution.evaluator_threads is not None:
            return self.execution.evaluator_threads
        return default_evaluator_threads(self.search.num_evaluators)

    @property
    def resolved_gpu_mem_fraction(self) -> float:
        return min(0.85, round(0.85 / max(1, self.search.num_evaluators), 2))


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
        return ModelSpec(**{"provider": "pi", **ref})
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
    return ModelSpec(**{"provider": "pi", **read_yaml(path)})


def load_task_spec(task: str, *, tasks_dir: Path = TASKS_DIR) -> TaskSpec:
    validate_task_name(task)
    path = tasks_dir / f"{task}.yaml"
    if not path.is_file():
        available = ", ".join(list_task_profiles(tasks_dir)) or "(none)"
        raise FileNotFoundError(f"Unknown task config {task!r}: expected {path} (available: {available})")
    raw = read_yaml(path)
    expected = {
        "prepared_dir", "sample_dir", "timeout_s", "soft_runtime_s",
        "stage1_margin", "fold_std_weight", "overfit_weight", "overfit_margin",
        "ensemble_min_gain",
    }
    if set(raw) != expected:
        raise ValueError(f"Task config {path} requires exactly {', '.join(sorted(expected))}")
    return TaskSpec(task=task, **raw)


SUPPORTED_PROVIDERS = frozenset({"pi", "codex"})


def build_config(
    *,
    task: str,
    model: str | Path | ModelSpec,
    num_agents: int,
    num_evaluators: int,
    max_evaluations: int = 30,
    advisor_model: str | Path | ModelSpec | None = None,
    timeout_s: int | None = None,
    effort: str | None = None,
    advisor_effort: str | None = None,
    service_tier: str | None = None,
    harness: str | None = None,
    milestone_every: int | None = None,
    max_active_branches: int | None = None,
    evaluator_threads: int | None = None,
    sandbox_threads: int = 2,
    ablation: AblationConfig | None = None,
    prepared_dir: str | None = None,
    sample_dir: str | None = None,
    env_path: Path = ROOT / ".env",
    tasks_dir: Path = TASKS_DIR,
    models_dir: Path = MODELS_DIR,
) -> Config:
    load_env(env_path)
    task_spec = load_task_spec(task, tasks_dir=tasks_dir)
    if harness is not None:
        harness = harness.strip().lower()
        if harness not in SUPPORTED_PROVIDERS:
            supported = ", ".join(sorted(SUPPORTED_PROVIDERS))
            raise ValueError(f"Unsupported harness {harness!r}: expected one of {supported}")
    main_spec = load_model_spec(model, models_dir=models_dir)
    if harness is not None:
        main_spec = replace(main_spec, provider=harness)
    if effort is not None:
        main_spec = replace(main_spec, reasoning_effort=effort)
    if service_tier is not None:
        main_spec = replace(main_spec, service_tier=service_tier)
    advisor_spec = load_model_spec(advisor_model, models_dir=models_dir) if advisor_model is not None else None
    if harness is not None and advisor_spec is not None:
        advisor_spec = replace(advisor_spec, provider=harness)
    if advisor_effort is not None:
        if advisor_spec is None:
            raise ValueError("--advisor-effort requires --advisor-model")
        advisor_spec = replace(advisor_spec, reasoning_effort=advisor_effort)
    if service_tier is not None and advisor_spec is not None:
        advisor_spec = replace(advisor_spec, service_tier=service_tier)
    return Config(
        task=task_spec.task,
        models=ModelsConfig(main=main_spec, advisor=advisor_spec),
        search=SearchConfig(
            max_evaluations=max_evaluations,
            num_agents=num_agents,
            num_evaluators=num_evaluators,
            stage1_margin=task_spec.stage1_margin,
            soft_runtime_s=task_spec.soft_runtime_s,
            fold_std_weight=task_spec.fold_std_weight,
            overfit_weight=task_spec.overfit_weight,
            overfit_margin=task_spec.overfit_margin,
            ensemble_min_gain=task_spec.ensemble_min_gain,
            milestone_every=milestone_every,
            max_active_branches=4 if max_active_branches is None else max_active_branches,
        ),
        ablation=ablation if ablation is not None else AblationConfig(),
        execution=ExecutionConfig(
            timeout_s=task_spec.timeout_s if timeout_s is None else timeout_s,
            prepared_dir=task_spec.prepared_dir if prepared_dir is None else prepared_dir,
            sample_dir=task_spec.sample_dir if sample_dir is None else sample_dir,
            evaluator_threads=evaluator_threads,
            sandbox_threads=sandbox_threads,
        ),
    )
