"""Deterministic proposals for offline Amazon Employee Access task checks."""

import re


def mock_proposal(code: str, brief: str, round_id: int) -> tuple[str, dict]:
    multipliers = (1.5, 0.25, 2.0, 0.7, 3.0, 0.5, 0.1, 1.2)
    factor = multipliers[(round_id - 1) % len(multipliers)]
    match = re.search(r"^REG_C = ([0-9.]+)$", code, re.MULTILINE)
    if not match:
        raise ValueError("Mock adapter requires the baseline REG_C assignment")
    new_c = max(0.05, min(20.0, round(float(match[1]) * factor, 4)))
    edit = f"REG_C = {new_c}"
    modified = code[: match.start()] + edit + code[match.end() :]
    previous = next(
        (line for line in brief.splitlines() if "Parent: `P" in line or line.startswith("Parent program ")),
        f"Round {round_id}",
    )
    hypothesis = {
        "hypothesis": f"Adjusting L2 regularization REG_C to {new_c} changes shrinkage on rare high-cardinality categories.",
        "rationale": f"{previous} used REG_C={match[1]}.",
        "axis": "regularization",
        "expected_slice_impact": (
            "Stronger regularization stabilizes rare RESOURCE/MGR_ID slices."
            if factor < 1.0
            else "Weaker regularization sharpens frequent category pair discrimination."
        ),
        "changes": [f"Adjusted REG_C from {match[1]} to {new_c}"],
    }
    return modified, hypothesis
