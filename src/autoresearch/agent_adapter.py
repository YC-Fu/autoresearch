from __future__ import annotations

import json
import re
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
    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int) -> ProposalResult: ...


class PiAgentAdapter:
    def validate_endpoint(self, model: ModelSpec) -> None:
        model.resolve_runtime()

    def build_runtime_env(self, model: ModelSpec) -> dict[str, str]:
        config = model.resolve_runtime()
        return {"OPENAI_BASE_URL": config["base_url"], "OPENAI_API_KEY": config["api_key"],
                "PI_MODEL_ID": config["model_id"], "PI_REASONING_EFFORT": config["reasoning_effort"],
                "PI_TIMEOUT_S": str(config["timeout_s"])}

    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int) -> ProposalResult:
        self.build_runtime_env(model)
        raise NotImplementedError("Real pi proposal execution is not implemented")


class MockAgentAdapter:
    def __init__(self, crash_rounds: tuple[int, ...] = ()):
        self.crash_rounds = crash_rounds

    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int) -> ProposalResult:
        brief = (sandbox / "round_brief.md").read_text()
        solution = sandbox / "workspace" / "solution.py"
        code = solution.read_text()
        changes = (0.18, -0.70, 1.25, 0.10, 0.20, -0.20, -0.65, 0.30)
        change = changes[(round_id - 1) % len(changes)]
        match = re.search(r"^PREDICTION_SCALE = ([0-9.]+)$", code, re.MULTILINE)
        if not match:
            raise ValueError("Mock adapter requires the baseline PREDICTION_SCALE assignment")
        scale = max(0.35, round(float(match[1]) + change, 4))
        edit = f"PREDICTION_SCALE = {scale}"
        modified = code[:match.start()] + edit + code[match.end():]
        if round_id in self.crash_rounds:
            modified += '\nraise RuntimeError("Scripted mock candidate crash")\n'
        solution.write_text(modified)
        previous = next(line for line in brief.splitlines() if line.startswith("Parent program "))
        hypothesis = {
            "hypothesis": f"Multiplying unconstrained trip times by {scale} changes RMSLE.",
            "last_round_diagnosis": f"{previous} used prediction scale {match[1]}.",
            "axis": "prediction_scale",
            "expected_slice_impact": ("Short-prefix trips receive lower estimates." if change < 0
                                      else "Long trips receive higher estimates before applying the physical bound."),
        }
        (sandbox / "workspace" / "hypothesis.json").write_text(json.dumps(hypothesis, indent=2))
        input_tokens = max(1, (len(brief.encode()) + len(code.encode())) // 4)
        output_tokens = 90 + round_id % 17
        input_price, output_price = (0.50, 3.0) if model.reasoning_effort == "high" else (0.12, 0.60)
        return ProposalResult(input_tokens, output_tokens,
                              round((input_tokens * input_price + output_tokens * output_price) / 1e6, 8), True)
