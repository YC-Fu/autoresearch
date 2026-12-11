from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from autoresearch.config import ModelSpec


@dataclass(frozen=True)
class ProposalResult:
    input_tokens: int
    output_tokens: int
    cost_usd: float
    simulated: bool


class AgentAdapter(Protocol):
    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int,
                trace_dir: Path | None = None) -> ProposalResult: ...


class PiAgentAdapter:
    def __init__(self, *, max_retries: int = 2, retry_delay_s: float = 2.0):
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s

    def validate_endpoint(self, model: ModelSpec) -> None:
        model.resolve_runtime()

    def build_runtime_env(self, model: ModelSpec) -> dict[str, str]:
        config = model.resolve_runtime()
        return {"OPENAI_BASE_URL": config["base_url"], "OPENAI_API_KEY": config["api_key"],
                "PI_MODEL_ID": config["model_id"], "PI_REASONING_EFFORT": config["reasoning_effort"],
                "PI_TIMEOUT_S": str(config["timeout_s"])}

    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int,
                trace_dir: Path | None = None) -> ProposalResult:
        config = model.resolve_runtime()
        brief = (sandbox / "round_brief.md").read_text()
        solution_path = sandbox / "workspace" / "solution.py"
        initial_solution = solution_path.read_bytes() if solution_path.is_file() else None
        hypothesis_path = sandbox / "workspace" / "hypothesis.json"
        started = time.monotonic()
        attempts = 0
        with tempfile.TemporaryDirectory(prefix="pi-agent-") as agent_dir:
            models_cfg = {
                "providers": {
                    "custom": {
                        "baseUrl": config["base_url"],
                        "apiKey": config["api_key"],
                        "api": "openai-completions",
                        "models": [{"id": config["model_id"], "maxTokens": config["max_tokens"]}],
                    }
                }
            }
            (Path(agent_dir) / "models.json").write_text(json.dumps(models_cfg, indent=2))
            cmd = [
                "pi",
                "-p",
                "--mode",
                "json",
                "--no-session",
                "--agent-dir",
                agent_dir,
                "--model",
                f"custom/{config['model_id']}",
                "--thinking",
                str(config["reasoning_effort"]),
                brief,
            ]
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[var] = "1"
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
                    stdout, stderr = _run_isolated(cmd, cwd=sandbox, env=env, timeout=config["timeout_s"],
                                                   trace_dir=trace_dir)
                    break
                except RuntimeError as exc:
                    if attempt > self.max_retries or "exceeded " in str(exc):
                        raise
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


def _run_isolated(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout: int,
                  trace_dir: Path | None = None) -> tuple[str, str]:
    with subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill_group(proc.pid)
            tail_out, tail_err = proc.communicate()
            _write_failure_trace(trace_dir, tail_out or exc.stdout, tail_err or exc.stderr)
            detail = _format_tail(tail_out or exc.stdout, tail_err or exc.stderr)
            raise RuntimeError(f"pi proposal exceeded {timeout}s{detail}") from exc
        except BaseException:
            _kill_group(proc.pid)
            proc.wait()
            raise
        if proc.returncode:
            _write_failure_trace(trace_dir, stdout, stderr)
            detail = (stderr or stdout or "").strip()[-2000:]
            raise RuntimeError(f"pi proposal failed with exit code {proc.returncode}: {detail}")
        return stdout, stderr


def _write_failure_trace(trace_dir: Path | None, stdout: str | bytes | None,
                         stderr: str | bytes | None) -> None:
    if trace_dir is None:
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("agent_trace.jsonl", stdout), ("agent_stderr.log", stderr)):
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


def _parse_pi_usage(stdout: str) -> tuple[int, int, float]:
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        usage = event.get("usage")
        if isinstance(usage, dict):
            input_tokens = max(input_tokens, int(usage.get("input_tokens") or usage.get("input") or 0))
            output_tokens = max(output_tokens, int(usage.get("output_tokens") or usage.get("output") or 0))
            if "cost_usd" in usage:
                cost_usd = float(usage["cost_usd"])
            elif isinstance(usage.get("cost"), dict) and "total" in usage["cost"]:
                cost_usd = float(usage["cost"]["total"])
    return input_tokens, output_tokens, cost_usd


class MockAgentAdapter:
    def __init__(self, mock_proposal: Callable[[str, str, int], tuple[str, dict]],
                 crash_rounds: tuple[int, ...] = ()):
        self.mock_proposal = mock_proposal
        self.crash_rounds = crash_rounds

    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int,
                trace_dir: Path | None = None) -> ProposalResult:
        brief = (sandbox / "round_brief.md").read_text()
        solution = sandbox / "workspace" / "solution.py"
        code = solution.read_text()
        modified, hypothesis = self.mock_proposal(code, brief, round_id)
        if round_id in self.crash_rounds:
            modified += '\nraise RuntimeError("Scripted mock candidate crash")\n'
        solution.write_text(modified)
        (sandbox / "workspace" / "hypothesis.json").write_text(json.dumps(hypothesis, indent=2))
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
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "simulated": True,
            }
            (trace_dir / "agent_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ProposalResult(input_tokens, output_tokens, cost_usd, True)
