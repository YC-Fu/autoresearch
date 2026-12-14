"""Deterministic proposals for offline taxi task checks."""

import re


def mock_proposal(code: str, brief: str, round_id: int) -> tuple[str, dict]:
    changes = (0.18, -0.70, 1.25, 0.10, 0.20, -0.20, -0.65, 0.30)
    change = changes[(round_id - 1) % len(changes)]
    match = re.search(r"^PREDICTION_SCALE = ([0-9.]+)$", code, re.MULTILINE)
    if not match:
        raise ValueError("Mock adapter requires the baseline PREDICTION_SCALE assignment")
    scale = max(0.35, round(float(match[1]) + change, 4))
    edit = f"PREDICTION_SCALE = {scale}"
    modified = code[:match.start()] + edit + code[match.end():]
    previous = next(
        (line for line in brief.splitlines() if "Parent: `P" in line or line.startswith("Parent program ")),
        f"Round {round_id}",
    )
    hypothesis = {
        "hypothesis": f"Multiplying unconstrained trip times by {scale} changes RMSLE.",
        "rationale": f"{previous} used prediction scale {match[1]}.",
        "axis": "prediction_scale",
        "expected_slice_impact": (
            "Short-prefix trips receive lower estimates."
            if change < 0
            else "Long trips receive higher estimates before applying the physical bound."
        ),
        "changes": [f"Adjusted PREDICTION_SCALE from {match[1]} to {scale}"],
    }
    return modified, hypothesis
