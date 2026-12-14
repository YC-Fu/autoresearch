"""Deterministic proposals for offline Prudential Life task checks."""

import re


def mock_proposal(code: str, brief: str, round_id: int) -> tuple[str, dict]:
    changes = (0.04, -0.55, 0.02, -0.04, 0.35, -0.02, -0.50, 0.03)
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
        "hypothesis": f"Scaling raw risk predictions by {scale} shifts ordinal class boundaries for QWK.",
        "rationale": f"{previous} used prediction scale {match[1]}.",
        "axis": "prediction_scale",
        "expected_slice_impact": (
            "Lower risk classes receive more predictions when scale decreases."
            if change < 0
            else "Higher risk classes (6-8) expand when scale increases."
        ),
        "changes": [f"Adjusted PREDICTION_SCALE from {match[1]} to {scale}"],
    }
    return modified, hypothesis
