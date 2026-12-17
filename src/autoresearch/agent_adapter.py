from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from autoresearch.config import ModelSpec, build_worker_env


class ProviderQuotaError(RuntimeError):
    """Non-retryable upstream authentication or quota exhaustion error."""


_HARD_PROVIDER_ERROR = re.compile(
    r"insufficient_quota|invalid_api_key|authentication_error|account_deactivated|"
    r"billing_hard_limit|quota exceeded|unauthorized|\b(?:401|403)\b",
    re.IGNORECASE,
)

_RETRYABLE_PROVIDER_ERROR = re.compile(
    r"upstream stream closed|stream closed|premature close|socket hang up|"
    r"connection reset|connection closed|econnreset|econnrefused|etimedout|broken pipe|"
    r"fetch failed|network error|empty response|bad gateway|internal server error|"
    r"service unavailable|gateway timeout|overloaded|rate.?limit|reconnecting|"
    r"status 500|\b(?:429|502|503|504)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProposalResult:
    input_tokens: int
    output_tokens: int
    cost_usd: float
    simulated: bool


@dataclass(frozen=True)
class PlanCallResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    simulated: bool


class AgentAdapter(Protocol):
    def propose(
        self,
        sandbox: Path,
        model: ModelSpec,
        *,
        round_id: int,
        trace_dir: Path | None = None,
        sandbox_threads: int = 2,
        extra_env: dict[str, str] | None = None,
    ) -> ProposalResult: ...

    def plan(
        self,
        prompt: str,
        model: ModelSpec,
        *,
        system_prompt: str,
        trace_dir: Path | None = None,
    ) -> PlanCallResult: ...


class PiAgentAdapter:
    def __init__(self, *, max_retries: int = 4, retry_delay_s: float = 3.0):
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s

    def validate_endpoint(self, model: ModelSpec) -> None:
        model.resolve_runtime()

    def build_runtime_env(self, model: ModelSpec) -> dict[str, str]:
        config = model.resolve_runtime()
        return {
            "OPENAI_BASE_URL": config["base_url"],
            "OPENAI_API_KEY": config["api_key"],
            "PI_MODEL_ID": config["model_id"],
            "PI_REASONING_EFFORT": config["reasoning_effort"],
            "PI_TIMEOUT_S": str(config["timeout_s"]),
        }

    def propose(
        self,
        sandbox: Path,
        model: ModelSpec,
        *,
        round_id: int,
        trace_dir: Path | None = None,
        sandbox_threads: int = 2,
        extra_env: dict[str, str] | None = None,
    ) -> ProposalResult:
        config = model.resolve_runtime()
        brief = (sandbox / "round_brief.md").read_text(encoding="utf-8")
        solution_path = sandbox / "workspace" / "solution.py"
        initial_solution = solution_path.read_bytes() if solution_path.is_file() else None
        hypothesis_path = sandbox / "workspace" / "hypothesis.json"
        started = time.monotonic()
        attempts = 0
        with tempfile.TemporaryDirectory(prefix="pi-agent-") as work_dir:
            work_root = Path(work_dir)
            agent_dir = work_root / "agent"
            runtime_tmp = work_root / "tmp"
            runtime_cache = work_root / "cache"
            agent_dir.mkdir()
            runtime_tmp.mkdir()
            runtime_cache.mkdir()
            _write_models_cfg(agent_dir, config)
            cmd = [
                "pi",
                "-p",
                "--mode",
                "json",
                "--no-session",
                "--agent-dir",
                str(agent_dir),
                "--model",
                f"custom/{config['model_id']}",
                "--thinking",
                str(config["reasoning_effort"]),
                brief,
            ]
            merged_extra = {
                "TMPDIR": str(runtime_tmp),
                "TEMP": str(runtime_tmp),
                "TMP": str(runtime_tmp),
                "XDG_CACHE_HOME": str(runtime_cache),
                "MPLCONFIGDIR": str(runtime_cache / "matplotlib"),
                "TORCH_HOME": str(runtime_cache / "torch"),
                "JOBLIB_TEMP_FOLDER": str(runtime_tmp),
            }
            if extra_env:
                merged_extra.update(extra_env)
            env = build_worker_env(
                sandbox_threads,
                gpu_mem_fraction=0.40,
                extra=merged_extra,
                isolated=False,
            )
            stdout, stderr = "", ""
            for attempt in range(1, self.max_retries + 2):
                attempts = attempt
                if attempt > 1:
                    if initial_solution is not None:
                        solution_path.write_bytes(initial_solution)
                    if hypothesis_path.exists():
                        hypothesis_path.unlink()
                    if self.retry_delay_s > 0:
                        time.sleep(self.retry_delay_s * (attempt - 1))
                try:
                    stdout, stderr = _run_isolated(
                        cmd, cwd=sandbox, env=env, timeout=config["timeout_s"], trace_dir=trace_dir,
                    )
                except RuntimeError as exc:
                    if _is_hard_provider_error(str(exc)):
                        raise ProviderQuotaError(str(exc)) from exc
                    if attempt > self.max_retries or "exceeded " in str(exc):
                        raise
                    continue
                provider_error = _extract_pi_error(stdout)
                if provider_error is not None:
                    _write_failure_trace(trace_dir, stdout, stderr)
                    if _is_hard_provider_error(provider_error):
                        raise ProviderQuotaError(f"pi provider quota/auth error: {provider_error}")
                    if attempt <= self.max_retries and _is_retryable_pi_error(provider_error):
                        continue
                    raise RuntimeError(f"pi provider error: {provider_error}")
                break
        elapsed_s = round(time.monotonic() - started, 2)
        input_tokens, output_tokens, cost_usd = _parse_pi_usage(stdout)
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "agent_trace.jsonl").write_text(stdout, encoding="utf-8")
            if stderr:
                (trace_dir / "agent_stderr.log").write_text(stderr, encoding="utf-8")
            meta = {
                "round_id": round_id,
                "model_id": config["model_id"],
                "reasoning_effort": config["reasoning_effort"],
                "max_tokens": config["max_tokens"],
                "base_url": config["base_url"],
                "attempts": attempts,
                "elapsed_s": elapsed_s,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "used_check_solution": "check_solution.py" in stdout,
            }
            (trace_dir / "agent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ProposalResult(input_tokens, output_tokens, cost_usd, False)

    def plan(
        self,
        prompt: str,
        model: ModelSpec,
        *,
        system_prompt: str,
        trace_dir: Path | None = None,
    ) -> PlanCallResult:
        config = model.resolve_runtime()
        started = time.monotonic()
        attempts = 0
        with tempfile.TemporaryDirectory(prefix="pi-advisor-") as work_dir:
            agent_dir = Path(work_dir) / "agent"
            cwd = Path(work_dir) / "cwd"
            agent_dir.mkdir()
            cwd.mkdir()
            _write_models_cfg(agent_dir, config)
            cmd = [
                "pi",
                "-p",
                "--mode",
                "json",
                "--no-session",
                "--no-tools",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-prompt-templates",
                "--no-context-files",
                "--system-prompt",
                system_prompt,
                "--agent-dir",
                str(agent_dir),
                "--model",
                f"custom/{config['model_id']}",
                "--thinking",
                str(config["reasoning_effort"]),
                prompt,
            ]
            env = build_worker_env(2, isolated=False)
            stdout, stderr, text = "", "", ""
            for attempt in range(1, self.max_retries + 2):
                attempts = attempt
                if attempt > 1 and self.retry_delay_s > 0:
                    time.sleep(self.retry_delay_s * (attempt - 1))
                try:
                    stdout, stderr = _run_isolated(
                        cmd, cwd=cwd, env=env, timeout=config["timeout_s"],
                        trace_dir=trace_dir, trace_prefix="advisor",
                    )
                except RuntimeError as exc:
                    if _is_hard_provider_error(str(exc)):
                        raise ProviderQuotaError(str(exc)) from exc
                    if attempt > self.max_retries or "exceeded " in str(exc):
                        raise
                    continue
                provider_error = _extract_pi_error(stdout)
                if provider_error is not None:
                    _write_failure_trace(trace_dir, stdout, stderr, prefix="advisor")
                    if _is_hard_provider_error(provider_error):
                        raise ProviderQuotaError(f"pi advisor quota/auth error: {provider_error}")
                    if attempt <= self.max_retries and _is_retryable_pi_error(provider_error):
                        continue
                    raise RuntimeError(f"pi advisor provider error: {provider_error}")
                text = _extract_pi_text(stdout).strip()
                if not text:
                    _write_failure_trace(trace_dir, stdout, stderr, prefix="advisor")
                    if attempt <= self.max_retries:
                        continue
                    raise RuntimeError("pi advisor returned empty assistant response")
                break
        elapsed_s = round(time.monotonic() - started, 2)
        input_tokens, output_tokens, cost_usd = _parse_pi_usage(stdout)
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "advisor_prompt.md").write_text(prompt, encoding="utf-8")
            (trace_dir / "advisor_response.txt").write_text(text, encoding="utf-8")
            (trace_dir / "advisor_trace.jsonl").write_text(stdout, encoding="utf-8")
            if stderr:
                (trace_dir / "advisor_stderr.log").write_text(stderr, encoding="utf-8")
            meta = {
                "model_id": config["model_id"],
                "reasoning_effort": config["reasoning_effort"],
                "max_tokens": config["max_tokens"],
                "base_url": config["base_url"],
                "attempts": attempts,
                "elapsed_s": elapsed_s,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
            }
            (trace_dir / "advisor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return PlanCallResult(text, input_tokens, output_tokens, cost_usd, False)


class CodexAgentAdapter:
    def __init__(
        self,
        *,
        max_retries: int = 4,
        retry_delay_s: float = 3.0,
        codex_bin: str | None = None,
    ):
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self.codex_bin = codex_bin

    def validate_endpoint(self, model: ModelSpec) -> None:
        model.resolve_runtime()
        _resolve_codex_bin(self.codex_bin)

    def build_runtime_env(self, model: ModelSpec) -> dict[str, str]:
        config = model.resolve_runtime()
        return {
            "OPENAI_BASE_URL": config["base_url"],
            "OPENAI_API_KEY": config["api_key"],
            "CODEX_MODEL_ID": config["model_id"],
            "CODEX_REASONING_EFFORT": config["reasoning_effort"],
            "CODEX_TIMEOUT_S": str(config["timeout_s"]),
        }

    def build_propose_command(
        self,
        sandbox: Path,
        config: dict,
        *,
        codex_bin: str | None = None,
    ) -> list[str]:
        executable = codex_bin or _resolve_codex_bin(self.codex_bin)
        cmd = [
            executable,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
            "--dangerously-bypass-approvals-and-sandbox",
            "-C",
            str(sandbox),
            "-m",
            str(config["model_id"]),
            "-c",
            f"model_reasoning_effort={json.dumps(str(config['reasoning_effort']))}",
        ]
        if config.get("service_tier"):
            cmd.extend(["-c", f"service_tier={json.dumps(str(config['service_tier']))}"])
        cmd.append("-")
        return cmd

    def build_plan_command(
        self,
        cwd: Path,
        config: dict,
        *,
        codex_bin: str | None = None,
    ) -> list[str]:
        executable = codex_bin or _resolve_codex_bin(self.codex_bin)
        cmd = [
            executable,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
            "-s",
            "read-only",
            "-C",
            str(cwd),
            "-m",
            str(config["model_id"]),
            "-c",
            f"model_reasoning_effort={json.dumps(str(config['reasoning_effort']))}",
        ]
        if config.get("service_tier"):
            cmd.extend(["-c", f"service_tier={json.dumps(str(config['service_tier']))}"])
        cmd.append("-")
        return cmd

    def propose(
        self,
        sandbox: Path,
        model: ModelSpec,
        *,
        round_id: int,
        trace_dir: Path | None = None,
        sandbox_threads: int = 2,
        extra_env: dict[str, str] | None = None,
    ) -> ProposalResult:
        config = model.resolve_runtime()
        codex_bin = _resolve_codex_bin(self.codex_bin)
        catalog = _discover_codex_model_catalog()
        brief = (sandbox / "round_brief.md").read_text(encoding="utf-8")
        solution_path = sandbox / "workspace" / "solution.py"
        initial_solution = solution_path.read_bytes() if solution_path.is_file() else None
        hypothesis_path = sandbox / "workspace" / "hypothesis.json"
        started = time.monotonic()
        attempts = 0
        with _codex_work_dir("codex-agent-") as work_dir:
            work_root = Path(work_dir)
            codex_home = work_root / "codex_home"
            runtime_tmp = work_root / "tmp"
            runtime_cache = work_root / "cache"
            codex_home.mkdir()
            runtime_tmp.mkdir()
            runtime_cache.mkdir()
            _write_codex_config(codex_home, config, model_catalog=catalog)
            cmd = self.build_propose_command(sandbox, config, codex_bin=codex_bin)
            merged_extra: dict[str, str] = {
                "TMPDIR": str(runtime_tmp),
                "TEMP": str(runtime_tmp),
                "TMP": str(runtime_tmp),
                "XDG_CACHE_HOME": str(runtime_cache),
                "MPLCONFIGDIR": str(runtime_cache / "matplotlib"),
                "TORCH_HOME": str(runtime_cache / "torch"),
                "JOBLIB_TEMP_FOLDER": str(runtime_tmp),
            }
            if extra_env:
                merged_extra.update(extra_env)
            merged_extra["CODEX_HOME"] = str(codex_home)
            merged_extra["AUTORESEARCH_CODEX_API_KEY"] = str(config["api_key"])
            env = build_worker_env(
                sandbox_threads,
                gpu_mem_fraction=0.40,
                extra=merged_extra,
                isolated=False,
            )
            stdout, stderr = "", ""
            for attempt in range(1, self.max_retries + 2):
                attempts = attempt
                if attempt > 1:
                    if initial_solution is not None:
                        solution_path.write_bytes(initial_solution)
                    if hypothesis_path.exists():
                        hypothesis_path.unlink()
                    if self.retry_delay_s > 0:
                        time.sleep(self.retry_delay_s * (attempt - 1))
                try:
                    stdout, stderr = _run_isolated(
                        cmd,
                        cwd=sandbox,
                        env=env,
                        timeout=config["timeout_s"],
                        trace_dir=trace_dir,
                        harness="codex",
                        stdin_text=brief,
                    )
                except RuntimeError as exc:
                    kind = classify_provider_error(str(exc))
                    if kind == "quota":
                        raise ProviderQuotaError(str(exc)) from exc
                    if attempt > self.max_retries or "exceeded " in str(exc) or kind == "fatal":
                        raise
                    continue
                provider_error = _extract_codex_error(stdout)
                if provider_error is not None:
                    _write_failure_trace(trace_dir, stdout, stderr)
                    kind = classify_provider_error(provider_error)
                    if kind == "quota":
                        raise ProviderQuotaError(f"codex provider quota/auth error: {provider_error}")
                    if attempt <= self.max_retries and kind == "retryable":
                        continue
                    raise RuntimeError(f"codex provider error: {provider_error}")
                break
        elapsed_s = round(time.monotonic() - started, 2)
        input_tokens, output_tokens, cost_usd = _parse_codex_usage(stdout)
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "agent_trace.jsonl").write_text(stdout, encoding="utf-8")
            if stderr:
                (trace_dir / "agent_stderr.log").write_text(stderr, encoding="utf-8")
            meta = {
                "provider": "codex",
                "round_id": round_id,
                "model_id": config["model_id"],
                "reasoning_effort": config["reasoning_effort"],
                "max_tokens": config["max_tokens"],
                "service_tier": config.get("service_tier"),
                "base_url": config["base_url"],
                "attempts": attempts,
                "elapsed_s": elapsed_s,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "used_check_solution": "check_solution.py" in stdout,
            }
            (trace_dir / "agent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ProposalResult(input_tokens, output_tokens, cost_usd, False)

    def plan(
        self,
        prompt: str,
        model: ModelSpec,
        *,
        system_prompt: str,
        trace_dir: Path | None = None,
    ) -> PlanCallResult:
        config = model.resolve_runtime()
        codex_bin = _resolve_codex_bin(self.codex_bin)
        catalog = _discover_codex_model_catalog()
        started = time.monotonic()
        attempts = 0
        with _codex_work_dir("codex-advisor-") as work_dir:
            work_root = Path(work_dir)
            codex_home = work_root / "codex_home"
            cwd = work_root / "cwd"
            codex_home.mkdir()
            cwd.mkdir()
            instructions_file = codex_home / "instructions.md"
            instructions_file.write_text(system_prompt, encoding="utf-8")
            _write_codex_config(
                codex_home,
                config,
                model_catalog=catalog,
                instructions_file=instructions_file,
            )
            cmd = self.build_plan_command(cwd, config, codex_bin=codex_bin)
            env = build_worker_env(
                2,
                extra={
                    "CODEX_HOME": str(codex_home),
                    "AUTORESEARCH_CODEX_API_KEY": str(config["api_key"]),
                },
                isolated=False,
            )
            stdout, stderr, text = "", "", ""
            for attempt in range(1, self.max_retries + 2):
                attempts = attempt
                if attempt > 1 and self.retry_delay_s > 0:
                    time.sleep(self.retry_delay_s * (attempt - 1))
                try:
                    stdout, stderr = _run_isolated(
                        cmd,
                        cwd=cwd,
                        env=env,
                        timeout=config["timeout_s"],
                        trace_dir=trace_dir,
                        trace_prefix="advisor",
                        harness="codex",
                        stdin_text=prompt,
                    )
                except RuntimeError as exc:
                    kind = classify_provider_error(str(exc))
                    if kind == "quota":
                        raise ProviderQuotaError(str(exc)) from exc
                    if attempt > self.max_retries or "exceeded " in str(exc) or kind == "fatal":
                        raise
                    continue
                provider_error = _extract_codex_error(stdout)
                if provider_error is not None:
                    _write_failure_trace(trace_dir, stdout, stderr, prefix="advisor")
                    kind = classify_provider_error(provider_error)
                    if kind == "quota":
                        raise ProviderQuotaError(f"codex advisor quota/auth error: {provider_error}")
                    if attempt <= self.max_retries and kind == "retryable":
                        continue
                    raise RuntimeError(f"codex advisor provider error: {provider_error}")
                text = _extract_codex_text(stdout).strip()
                if not text:
                    _write_failure_trace(trace_dir, stdout, stderr, prefix="advisor")
                    if attempt <= self.max_retries:
                        continue
                    raise RuntimeError("codex advisor returned empty assistant response")
                break
        elapsed_s = round(time.monotonic() - started, 2)
        input_tokens, output_tokens, cost_usd = _parse_codex_usage(stdout)
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "advisor_prompt.md").write_text(prompt, encoding="utf-8")
            (trace_dir / "advisor_response.txt").write_text(text, encoding="utf-8")
            (trace_dir / "advisor_trace.jsonl").write_text(stdout, encoding="utf-8")
            if stderr:
                (trace_dir / "advisor_stderr.log").write_text(stderr, encoding="utf-8")
            meta = {
                "provider": "codex",
                "model_id": config["model_id"],
                "reasoning_effort": config["reasoning_effort"],
                "max_tokens": config["max_tokens"],
                "service_tier": config.get("service_tier"),
                "base_url": config["base_url"],
                "attempts": attempts,
                "elapsed_s": elapsed_s,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
            }
            (trace_dir / "advisor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return PlanCallResult(text, input_tokens, output_tokens, cost_usd, False)


class RoutingAgentAdapter:
    """Dispatches propose/plan/validate_endpoint by each ModelSpec's provider."""

    def __init__(self, *, max_retries: int = 4, retry_delay_s: float = 3.0):
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self._adapters: dict[str, PiAgentAdapter | CodexAgentAdapter] = {}

    def _for(self, model: ModelSpec) -> PiAgentAdapter | CodexAgentAdapter:
        key = model.provider.strip().lower()
        adapter = self._adapters.get(key)
        if adapter is None:
            adapter = create_agent_adapter(
                key,
                max_retries=self.max_retries,
                retry_delay_s=self.retry_delay_s,
            )
            self._adapters[key] = adapter
        return adapter

    def validate_endpoint(self, model: ModelSpec) -> None:
        self._for(model).validate_endpoint(model)

    def propose(
        self,
        sandbox: Path,
        model: ModelSpec,
        *,
        round_id: int,
        trace_dir: Path | None = None,
        sandbox_threads: int = 2,
        extra_env: dict[str, str] | None = None,
    ) -> ProposalResult:
        return self._for(model).propose(
            sandbox,
            model,
            round_id=round_id,
            trace_dir=trace_dir,
            sandbox_threads=sandbox_threads,
            extra_env=extra_env,
        )

    def plan(
        self,
        prompt: str,
        model: ModelSpec,
        *,
        system_prompt: str,
        trace_dir: Path | None = None,
    ) -> PlanCallResult:
        return self._for(model).plan(
            prompt,
            model,
            system_prompt=system_prompt,
            trace_dir=trace_dir,
        )


def create_agent_adapter(
    model_or_provider: ModelSpec | str,
    *,
    max_retries: int = 4,
    retry_delay_s: float = 3.0,
    codex_bin: str | None = None,
) -> PiAgentAdapter | CodexAgentAdapter:
    provider = model_or_provider.provider if isinstance(model_or_provider, ModelSpec) else str(model_or_provider)
    normalized = provider.strip().lower()
    if normalized == "pi":
        return PiAgentAdapter(max_retries=max_retries, retry_delay_s=retry_delay_s)
    if normalized == "codex":
        return CodexAgentAdapter(
            max_retries=max_retries,
            retry_delay_s=retry_delay_s,
            codex_bin=codex_bin,
        )
    raise ValueError(f"Unsupported agent provider/harness: {provider!r} (expected 'pi' or 'codex')")


def _resolve_codex_bin(codex_bin: str | None = None) -> str:
    candidate = (codex_bin or os.environ.get("AUTORESEARCH_CODEX_BIN") or "codex").strip() or "codex"
    resolved = shutil.which(candidate)
    if resolved is None:
        raise FileNotFoundError(
            f"Codex CLI executable not found: {candidate!r} "
            "(install codex on PATH or set AUTORESEARCH_CODEX_BIN)"
        )
    return resolved


def _discover_codex_model_catalog() -> Path | None:
    env_catalog = os.environ.get("AUTORESEARCH_CODEX_MODEL_CATALOG", "").strip()
    if env_catalog:
        path = Path(env_catalog).expanduser()
        return path if path.is_file() else None
    base_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")).expanduser()
    candidate = base_home / "codex-models.json"
    return candidate if candidate.is_file() else None


def _codex_work_dir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create a temporary directory outside /tmp when possible so codex helper binaries work cleanly."""
    cache_base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")).expanduser()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    candidate = cache_base / "autoresearch-codex"
    try:
        if not candidate.resolve().is_relative_to(tmp_root):
            candidate.mkdir(parents=True, exist_ok=True)
            return tempfile.TemporaryDirectory(prefix=prefix, dir=candidate)
    except OSError:
        pass
    return tempfile.TemporaryDirectory(prefix=prefix)


def _write_codex_config(
    codex_home: Path,
    config: dict,
    *,
    model_catalog: Path | None = None,
    instructions_file: Path | None = None,
) -> Path:
    lines = [
        'model_provider = "custom"',
        f'model = {json.dumps(str(config["model_id"]))}',
        f'model_reasoning_effort = {json.dumps(str(config["reasoning_effort"]))}',
        'approval_policy = "never"',
    ]
    if config.get("service_tier"):
        lines.append(f'service_tier = {json.dumps(str(config["service_tier"]))}')
    if model_catalog is not None:
        lines.append(f"model_catalog_json = {json.dumps(str(model_catalog))}")
    if instructions_file is not None:
        lines.append(f"model_instructions_file = {json.dumps(str(instructions_file))}")
    lines.extend([
        "",
        "[model_providers.custom]",
        'name = "custom"',
        f'base_url = {json.dumps(str(config["base_url"]))}',
        'env_key = "AUTORESEARCH_CODEX_API_KEY"',
        'wire_api = "responses"',
        "requires_openai_auth = false",
        "",
    ])
    cfg_path = codex_home / "config.toml"
    cfg_path.write_text("\n".join(lines), encoding="utf-8")
    return cfg_path


def _write_models_cfg(agent_dir: Path, config: dict) -> None:
    model_entry: dict[str, object] = {
        "id": config["model_id"],
        "maxTokens": config["max_tokens"],
    }
    if config.get("service_tier"):
        model_entry["samplingParams"] = {"service_tier": config["service_tier"]}
    models_cfg = {
        "providers": {
            "custom": {
                "baseUrl": config["base_url"],
                "apiKey": config["api_key"],
                "api": "openai-completions",
                "models": [model_entry],
            }
        }
    }
    (agent_dir / "models.json").write_text(json.dumps(models_cfg, indent=2))


def _run_isolated(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    trace_dir: Path | None = None,
    trace_prefix: str = "agent",
    harness: str = "pi",
    stdin_text: str | None = None,
) -> tuple[str, str]:
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_group(proc.pid)
            tail_out, tail_err = proc.communicate()
            _write_failure_trace(trace_dir, tail_out or exc.stdout, tail_err or exc.stderr, prefix=trace_prefix)
            detail = _format_tail(tail_out or exc.stdout, tail_err or exc.stderr)
            raise RuntimeError(f"{harness} {trace_prefix} exceeded {timeout}s{detail}") from exc
        except BaseException:
            _kill_group(proc.pid)
            proc.wait()
            raise
        if proc.returncode:
            _write_failure_trace(trace_dir, stdout, stderr, prefix=trace_prefix)
            detail = _format_exit_detail(stdout, stderr)
            raise RuntimeError(f"{harness} {trace_prefix} failed with exit code {proc.returncode}: {detail}")
        return stdout, stderr


def _format_exit_detail(stdout: str | None, stderr: str | None) -> str:
    err_clean = (stderr or "").strip()
    out_clean = (stdout or "").strip()
    if err_clean and out_clean:
        return f"{err_clean[-1000:]}\n{out_clean[-1000:]}"
    return (err_clean or out_clean)[-2000:]


def _write_failure_trace(
    trace_dir: Path | None,
    stdout: str | bytes | None,
    stderr: str | bytes | None,
    *,
    prefix: str = "agent",
) -> None:
    if trace_dir is None:
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    for name, value in ((f"{prefix}_trace.jsonl", stdout), (f"{prefix}_stderr.log", stderr)):
        if value:
            text = value.decode("utf-8", "replace") if isinstance(value, bytes) else value
            (trace_dir / name).write_text(text, encoding="utf-8")


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _format_tail(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    detail = ""
    for name, value in (("stdout", stdout), ("stderr", stderr)):
        if value:
            if isinstance(value, bytes):
                value = value.decode("utf-8", "replace")
            detail += f"\n{name}:\n{value[-2000:]}"
    return detail


def _iter_pi_events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _last_assistant_message(events: list[dict]) -> dict | None:
    last: dict | None = None
    for event in events:
        msg = event.get("message")
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            last = msg
        elif event.get("type") == "agent_end" and isinstance(event.get("messages"), list):
            for item in reversed(event["messages"]):
                if isinstance(item, dict) and item.get("role") == "assistant":
                    last = item
                    break
    return last


def _extract_pi_error(stdout: str) -> str | None:
    last = _last_assistant_message(_iter_pi_events(stdout))
    if last is not None and last.get("stopReason") == "error":
        return str(last.get("errorMessage") or "unknown provider error")
    return None


def _is_hard_provider_error(message: str) -> bool:
    return bool(_HARD_PROVIDER_ERROR.search(message))


def _is_retryable_provider_error(message: str) -> bool:
    if _is_hard_provider_error(message):
        return False
    return bool(_RETRYABLE_PROVIDER_ERROR.search(message))


def _is_retryable_pi_error(message: str) -> bool:
    return _is_retryable_provider_error(message)


def classify_provider_error(message: str) -> Literal["quota", "retryable", "fatal"]:
    if _is_hard_provider_error(message):
        return "quota"
    if _is_retryable_provider_error(message):
        return "retryable"
    return "fatal"


def _extract_codex_error(stdout: str) -> str | None:
    events = _iter_pi_events(stdout)
    last_completed_idx = -1
    last_failed_idx = -1
    last_failed_msg: str | None = None
    last_error_idx = -1
    last_error_msg: str | None = None
    for idx, event in enumerate(events):
        etype = event.get("type")
        if etype == "turn.completed":
            last_completed_idx = idx
        elif etype == "turn.failed":
            last_failed_idx = idx
            err = event.get("error")
            if isinstance(err, dict) and err.get("message"):
                last_failed_msg = str(err["message"])
            elif event.get("message"):
                last_failed_msg = str(event["message"])
            else:
                last_failed_msg = "codex turn failed"
        elif etype == "error":
            msg = event.get("message")
            if msg:
                last_error_idx = idx
                last_error_msg = str(msg)
        elif etype == "item.completed":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "error":
                severity = str(item.get("severity") or "").lower()
                if severity != "warning" and item.get("message"):
                    last_error_idx = idx
                    last_error_msg = str(item["message"])
    if last_failed_idx > last_completed_idx and last_failed_msg is not None:
        return last_failed_msg
    if last_completed_idx == -1 and last_error_idx >= 0 and last_error_msg is not None:
        return last_error_msg
    return None


def _extract_codex_text(stdout: str) -> str:
    events = _iter_pi_events(stdout)
    last_text = ""
    for event in events:
        if event.get("type") != "item.completed":
            continue
        item = event.get("item")
        if not isinstance(item, dict):
            continue
        if item.get("type") not in {"agent_message", "assistant_message", "message"}:
            continue
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            last_text = text
            continue
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            last_text = content
        elif isinstance(content, list):
            parts = [
                str(block["text"])
                for block in content
                if isinstance(block, dict)
                and block.get("type") in {"text", "output_text"}
                and block.get("text")
            ]
            if parts:
                last_text = "\n".join(parts)
    return last_text


def _codex_usage_tuple(usage: dict) -> tuple[int, int, float]:
    inp = int(usage.get("input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    cost = 0.0
    if "cost_usd" in usage and usage["cost_usd"] is not None:
        cost = float(usage["cost_usd"])
    return inp, out, cost


def _parse_codex_usage(stdout: str) -> tuple[int, int, float]:
    events = _iter_pi_events(stdout)
    turn_usages = [
        _codex_usage_tuple(event["usage"])
        for event in events
        if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict)
    ]
    if turn_usages:
        return (
            sum(u[0] for u in turn_usages),
            sum(u[1] for u in turn_usages),
            sum(u[2] for u in turn_usages),
        )
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    for event in events:
        usage = event.get("usage")
        if isinstance(usage, dict):
            inp, out, cost = _codex_usage_tuple(usage)
            input_tokens = max(input_tokens, inp)
            output_tokens = max(output_tokens, out)
            cost_usd = max(cost_usd, cost)
    return input_tokens, output_tokens, cost_usd


def _extract_pi_text(stdout: str) -> str:
    events = _iter_pi_events(stdout)
    last = _last_assistant_message(events)
    if last is not None:
        content = last.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(block["text"])
                for block in content
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
            ]
            if parts:
                return "\n".join(parts)
    for event in reversed(events):
        if isinstance(event.get("text"), str) and event["text"].strip():
            return event["text"]
    return ""


def _usage_tuple(usage: dict) -> tuple[int, int, float]:
    inp = int(usage.get("input_tokens") or usage.get("input") or 0)
    inp += int(usage.get("cacheRead") or 0) + int(usage.get("cacheWrite") or 0)
    out = int(usage.get("output_tokens") or usage.get("output") or 0)
    cost = 0.0
    if "cost_usd" in usage:
        cost = float(usage["cost_usd"])
    elif isinstance(usage.get("cost"), dict) and "total" in usage["cost"]:
        cost = float(usage["cost"]["total"])
    return inp, out, cost


def _parse_pi_usage(stdout: str) -> tuple[int, int, float]:
    events = _iter_pi_events(stdout)
    turn_usages = [
        _usage_tuple(event["message"]["usage"])
        for event in events
        if event.get("type") == "turn_end"
        and isinstance(event.get("message"), dict)
        and isinstance(event["message"].get("usage"), dict)
    ]
    if turn_usages:
        return (
            sum(u[0] for u in turn_usages),
            sum(u[1] for u in turn_usages),
            sum(u[2] for u in turn_usages),
        )
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    for event in events:
        usage = event.get("usage")
        if not isinstance(usage, dict) and isinstance(event.get("message"), dict):
            usage = event["message"].get("usage")
        if isinstance(usage, dict):
            inp, out, cost = _usage_tuple(usage)
            input_tokens = max(input_tokens, inp)
            output_tokens = max(output_tokens, out)
            cost_usd = max(cost_usd, cost)
    return input_tokens, output_tokens, cost_usd


class MockAgentAdapter:
    def __init__(
        self,
        mock_proposal: Callable[[str, str, int], tuple[str, dict]],
        crash_rounds: tuple[int, ...] = (),
        mock_plan: Callable[[str, str], str] | None = None,
    ):
        self.mock_proposal = mock_proposal
        self.crash_rounds = crash_rounds
        self.mock_plan = mock_plan
        self.plan_calls: list[dict] = []

    def propose(
        self,
        sandbox: Path,
        model: ModelSpec,
        *,
        round_id: int,
        trace_dir: Path | None = None,
        sandbox_threads: int = 2,
        extra_env: dict[str, str] | None = None,
    ) -> ProposalResult:
        brief = (sandbox / "round_brief.md").read_text(encoding="utf-8")
        solution = sandbox / "workspace" / "solution.py"
        code = solution.read_text(encoding="utf-8")
        modified, hypothesis = self.mock_proposal(code, brief, round_id)
        if "changes" not in hypothesis:
            hypothesis = {**hypothesis, "changes": [hypothesis["hypothesis"]]}
        if round_id in self.crash_rounds:
            modified += '\nraise RuntimeError("Scripted mock candidate crash")\n'
        solution.write_text(modified, encoding="utf-8")
        (sandbox / "workspace" / "hypothesis.json").write_text(json.dumps(hypothesis, indent=2), encoding="utf-8")
        input_tokens = max(1, (len(brief.encode()) + len(code.encode())) // 4)
        output_tokens = 90 + round_id % 17
        input_price, output_price = (0.50, 3.0) if model.reasoning_effort == "high" else (0.12, 0.60)
        cost_usd = round((input_tokens * input_price + output_tokens * output_price) / 1e6, 8)
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                "round_id": round_id,
                "model_id": model.model_id,
                "reasoning_effort": model.reasoning_effort,
                "sandbox_threads": sandbox_threads,
                "no_feedback_env": bool(extra_env and extra_env.get("AUTORESEARCH_NO_FEEDBACK") == "1"),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "simulated": True,
            }
            (trace_dir / "agent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ProposalResult(input_tokens, output_tokens, cost_usd, True)

    def plan(
        self,
        prompt: str,
        model: ModelSpec,
        *,
        system_prompt: str,
        trace_dir: Path | None = None,
    ) -> PlanCallResult:
        trigger_match = re.search(r"# Milestone Research Advisor \(([^)]+)\)", prompt)
        trigger = trigger_match.group(1) if trigger_match else "milestone"
        self.plan_calls.append({"model_id": model.model_id, "trigger": trigger, "prompt": prompt})
        if self.mock_plan is not None:
            text = self.mock_plan(prompt, system_prompt)
        else:
            branch_matches = re.findall(
                r"### Branch `([^`]+)` \(active, family=`([^`]+)`[^)]*best=P(\d+|None)",
                prompt,
            )
            win_match = re.search(r"Global Winner: `P(\d+)`", prompt)
            winner_id = int(win_match.group(1)) if win_match else None

            if trigger == "opening":
                branches = [
                    {
                        "name": "lgbm-core",
                        "family": "lightgbm",
                        "priority": 3,
                        "strategy": "LightGBM tabular boosting with domain feature engineering.",
                        "next_action": None,
                        "next_parent_id": None,
                        "next_partner_id": None,
                        "next_directive": None,
                    },
                    {
                        "name": "xgb-core",
                        "family": "xgboost",
                        "priority": 2,
                        "strategy": "XGBoost regularized trees with complementary depth/loss settings.",
                        "next_action": None,
                        "next_parent_id": None,
                        "next_partner_id": None,
                        "next_directive": None,
                    },
                    {
                        "name": "catboost-core",
                        "family": "catboost",
                        "priority": 2,
                        "strategy": "CatBoost symmetric trees with native categorical statistics.",
                        "next_action": None,
                        "next_parent_id": None,
                        "next_partner_id": None,
                        "next_directive": None,
                    },
                ]
            elif trigger == "confluence":
                branches = []
                for bname, fam, best_s in branch_matches:
                    bpid = int(best_s) if best_s.isdigit() else None
                    partner_id = winner_id if (winner_id is not None and winner_id != bpid) else None
                    branches.append({
                        "name": bname,
                        "family": fam,
                        "priority": 3,
                        "strategy": f"Final feature confluence on {fam} keeping model family distinct.",
                        "next_action": "confluence",
                        "next_parent_id": bpid,
                        "next_partner_id": partner_id,
                        "next_directive": "Integrate validated top-performing features from peer branches and retrain.",
                    })
            else:
                branches = [
                    {
                        "name": bname,
                        "family": fam,
                        "priority": 2,
                        "strategy": f"Continue iterative feature and regularization upgrades on {fam}.",
                        "next_action": None,
                        "next_parent_id": None,
                        "next_partner_id": None,
                        "next_directive": None,
                    }
                    for bname, fam, _ in branch_matches
                ]
            payload = {
                "assessment": f"Mock Advisor ({trigger}) reviewing {len(branches)} active branches.",
                "global_lessons": [
                    "Combine complementary model families with validated leak-free domain features.",
                ],
                "retire_branches": [],
                "branches": branches,
            }
            text = json.dumps(payload, indent=2)

        input_tokens = max(1, (len(prompt.encode()) + len(system_prompt.encode())) // 4)
        output_tokens = max(1, len(text.encode()) // 4)
        input_price, output_price = (0.50, 3.0) if model.reasoning_effort in {"high", "medium"} else (0.12, 0.60)
        cost_usd = round((input_tokens * input_price + output_tokens * output_price) / 1e6, 8)
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / "advisor_prompt.md").write_text(prompt, encoding="utf-8")
            (trace_dir / "advisor_response.txt").write_text(text, encoding="utf-8")
            meta = {
                "model_id": model.model_id,
                "reasoning_effort": model.reasoning_effort,
                "trigger": trigger,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "simulated": True,
            }
            (trace_dir / "advisor_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return PlanCallResult(text, input_tokens, output_tokens, cost_usd, True)
