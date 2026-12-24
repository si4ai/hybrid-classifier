"""Deterministic pure-Python one-vs-rest linear logistic head."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


class LinearLogisticHead:
    """One-vs-rest L2-regularized logistic regression with balanced class weights."""

    name: str = "linear_logistic"

    def __init__(
        self,
        *,
        learning_rate: float = 0.2,
        epochs: int = 80,
        l2: float = 0.01,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.labels: tuple[str, ...] = ()
        self._dims: int = 0
        self._weights: dict[str, list[float]] = {}
        self._biases: dict[str, float] = {}

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> None:
        if len(features) != len(label_sets):
            raise ValueError("features and label_sets must have equal length")
        if not features:
            raise ValueError("features must be non-empty")
        if not labels:
            raise ValueError("labels must be non-empty")

        dims = len(features[0])
        if dims == 0:
            raise ValueError("feature vectors must be non-empty")
        for row in features:
            if len(row) != dims:
                raise ValueError("all feature vectors must share the same dimension")

        self.labels = tuple(labels)
        self._dims = dims
        self._weights = {}
        self._biases = {}
        n = len(features)
        label_sets_as_sets = [set(ls) for ls in label_sets]

        for label in self.labels:
            targets = [1.0 if label in s else 0.0 for s in label_sets_as_sets]
            pos = sum(1 for y in targets if y > 0.5)
            neg = n - pos
            w_pos = (n / (2.0 * pos)) if pos > 0 else 1.0
            w_neg = (n / (2.0 * neg)) if neg > 0 else 1.0

            w = [0.0] * dims
            b = 0.0
            for _ in range(self.epochs):
                grad_w = [0.0] * dims
                grad_b = 0.0
                for x, y in zip(features, targets):
                    z = b + sum(wi * xi for wi, xi in zip(w, x))
                    p = _sigmoid(z)
                    sample_w = w_pos if y > 0.5 else w_neg
                    err = (p - y) * sample_w
                    grad_b += err
                    for j in range(dims):
                        grad_w[j] += err * x[j]
                inv_n = 1.0 / n
                b -= self.learning_rate * grad_b * inv_n
                for j in range(dims):
                    w[j] -= self.learning_rate * (grad_w[j] * inv_n + self.l2 * w[j])

            self._weights[label] = w
            self._biases[label] = b

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.labels:
            raise RuntimeError("LinearLogisticHead must be fitted or loaded before predict_scores")
        out: list[dict[str, float]] = []
        for x in features:
            if len(x) != self._dims:
                raise ValueError(f"Expected feature dim {self._dims}, got {len(x)}")
            row_scores: dict[str, float] = {}
            for label in self.labels:
                w = self._weights[label]
                b = self._biases[label]
                z = b + sum(wi * xi for wi, xi in zip(w, x))
                row_scores[label] = _sigmoid(z)
            out.append(row_scores)
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.name,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "dims": self._dims,
            "labels": list(self.labels),
            "weights": self._weights,
            "biases": self._biases,
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "LinearLogisticHead":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        head = cls(
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
            l2=float(payload["l2"]),
        )
        head.labels = tuple(payload["labels"])
        head._dims = int(payload["dims"])
        head._weights = {k: [float(v) for v in vec] for k, vec in payload["weights"].items()}
        head._biases = {k: float(v) for k, v in payload["biases"].items()}
        return head
