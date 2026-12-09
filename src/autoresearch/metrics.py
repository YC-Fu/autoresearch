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
