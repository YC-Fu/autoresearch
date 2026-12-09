from __future__ import annotations

import json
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
        raise NotImplementedError("Real pi proposal execution is not implemented")


class MockAgentAdapter:
    def __init__(self, mock_proposal: Callable[[str, str, int], tuple[str, dict]],
                 crash_rounds: tuple[int, ...] = ()):
        self.mock_proposal = mock_proposal
        self.crash_rounds = crash_rounds

    def propose(self, sandbox: Path, model: ModelSpec, *, round_id: int) -> ProposalResult:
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
        return ProposalResult(input_tokens, output_tokens,
                              round((input_tokens * input_price + output_tokens * output_price) / 1e6, 8), True)
