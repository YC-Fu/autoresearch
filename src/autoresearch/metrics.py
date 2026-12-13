from __future__ import annotations

from enum import StrEnum


class Direction(StrEnum):
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"

    @property
    def sign(self) -> int:
        return 1 if self is Direction.MINIMIZE else -1

    @property
    def sql_order(self) -> str:
        return "ASC" if self is Direction.MINIMIZE else "DESC"


def is_better(candidate: float, reference: float, direction: Direction | str) -> bool:
    d = Direction(direction)
    return candidate < reference if d is Direction.MINIMIZE else candidate > reference


def signed_improvement(candidate: float, reference: float, direction: Direction | str) -> float:
    """Positive when candidate improves over reference in the task's direction."""
    d = Direction(direction)
    return (reference - candidate) if d is Direction.MINIMIZE else (candidate - reference)


def objective(scores: dict, search: object, direction: Direction | str) -> float:
    """Risk-adjusted standalone objective aligned directly to primary_metric."""
    d = Direction(direction)
    base = scores["primary_metric"] if "primary_metric" in scores and scores["primary_metric"] is not None else scores["mean_metric"]
    fold_std = float(scores.get("fold_std") or 0.0)
    overfit_gap = float(scores.get("overfit_gap") or 0.0)
    overfit_excess = max(0.0, overfit_gap - float(search.overfit_margin))
    penalty = float(search.fold_std_weight) * fold_std + float(search.overfit_weight) * overfit_excess
    return float(base) + d.sign * penalty
