"""scalar temperature scaling calibrator for probability outputs."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def _clamp_prob(p: float) -> float:
    return min(max(p, 1e-6), 1.0 - 1e-6)


def _logit(p: float) -> float:
    cp = _clamp_prob(p)
    return math.log(cp / (1.0 - cp))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class TemperatureCalibrator:
    """fits a positive scalar temperature T minimizing binary log-loss on validation scores."""

    name = "temperature"

    def __init__(self, temperature: float = 1.0) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)

    def fit(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
    ) -> float:
        if len(scores) != len(gold_labels):
            raise ValueError("scores and gold_labels must have equal length")
        pairs: list[tuple[float, float]] = []
        for row_scores, gold in zip(scores, gold_labels):
            gold_set = set(gold)
            for label, prob in row_scores.items():
                pairs.append((_logit(prob), 1.0 if label in gold_set else 0.0))
        if not pairs:
            return self.temperature

        def nll(temp: float) -> float:
            total = 0.0
            for z, y in pairs:
                p = _clamp_prob(_sigmoid(z / temp))
                total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            return total / len(pairs)

        best_t = 1.0
        best_loss = nll(best_t)
        for step in range(5, 401, 5):
            candidate = step / 100.0
            loss = nll(candidate)
            if loss < best_loss:
                best_loss = loss
                best_t = candidate
        self.temperature = best_t
        return self.temperature

    def transform_row(self, row_scores: dict[str, float]) -> dict[str, float]:
        t = self.temperature
        return {label: _sigmoid(_logit(prob) / t) for label, prob in row_scores.items()}

    def transform(self, scores: Sequence[dict[str, float]]) -> list[dict[str, float]]:
        return [self.transform_row(row) for row in scores]

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.name, "temperature": round(float(self.temperature), 6)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TemperatureCalibrator":
        return cls(temperature=float(raw.get("temperature", 1.0)))
