"""Descriptive-statistics skill (finance/admin only).

Previously this skill only forwarded an arithmetic expression to the
calculator tool, which made the name misleading. It now computes
real descriptive statistics over a numeric series — count, sum,
mean, median, min/max, (population/sample) standard deviation and
period-over-period growth — which is the shape of question finance
users actually ask ("这几个月报销金额的均值和波动"). Single
arithmetic expressions still belong to the ``calculate`` tool.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from app.skills.base import Skill


class DataAnalysisSkill(Skill):
    name = "data_analysis"
    permission = "data_analysis"
    description = (
        "Compute descriptive statistics (count, sum, mean, median, "
        "min, max, standard deviation, growth rate) over a list of numbers"
    )

    parameters = {
        "type": "object",
        "properties": {
            "numbers": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Numeric series to analyse, e.g. monthly amounts",
            },
            "operation": {
                "type": "string",
                "enum": [
                    "summary",
                    "mean",
                    "median",
                    "stdev",
                    "min",
                    "max",
                    "sum",
                    "growth_rate",
                ],
                "description": "Statistic to compute (default: summary)",
            },
        },
        "required": ["numbers"],
    }

    def __init__(self, tool_registry=None):
        # Kept for constructor compatibility with main.py wiring;
        # statistics are computed locally, no tool delegation.
        self.tool_registry = tool_registry

    def run(self, arguments: dict[str, Any]) -> Any:
        numbers = arguments.get("numbers")
        operation = arguments.get("operation") or "summary"

        values = self._validate(numbers)
        if isinstance(values, str):
            return values

        if operation == "growth_rate":
            return self._growth_rate(values)
        if operation == "summary":
            return self._summary(values)

        single = {
            "mean": lambda: statistics.fmean(values),
            "median": lambda: statistics.median(values),
            "stdev": lambda: (
                statistics.stdev(values) if len(values) > 1 else 0.0
            ),
            "min": lambda: min(values),
            "max": lambda: max(values),
            "sum": lambda: math.fsum(values),
        }
        if operation not in single:
            return f"Error: unsupported operation {operation!r}"
        return {operation: round(single[operation](), 6), "count": len(values)}

    @staticmethod
    def _validate(numbers: Any) -> list[float] | str:
        if not isinstance(numbers, (list, tuple)) or not numbers:
            return "Error: numbers must be a non-empty array of numbers"
        values: list[float] = []
        for item in numbers:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return "Error: numbers must contain only numbers"
            if not math.isfinite(item):
                return "Error: numbers must be finite"
            values.append(float(item))
        return values

    @staticmethod
    def _summary(values: list[float]) -> dict[str, Any]:
        return {
            "count": len(values),
            "sum": round(math.fsum(values), 6),
            "mean": round(statistics.fmean(values), 6),
            "median": round(statistics.median(values), 6),
            "min": min(values),
            "max": max(values),
            "stdev": round(
                statistics.stdev(values) if len(values) > 1 else 0.0, 6
            ),
        }

    @staticmethod
    def _growth_rate(values: list[float]) -> Any:
        if len(values) < 2:
            return "Error: growth_rate needs at least two numbers"
        first, last = values[0], values[-1]
        if first == 0:
            return "Error: growth_rate is undefined when the first value is 0"
        return {
            "growth_rate": round((last - first) / abs(first), 6),
            "first": first,
            "last": last,
            "count": len(values),
        }
