"""Per-label centroid prototype head (lightweight, dependency-free)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence


def _normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


class PrototypeHead:
    """Per-label centroid prototype head; score = sigmoid(scale * (cos(x, p+) - cos(x, p-)))."""

    name: str = "prototype"

    def __init__(self, *, scale: float = 4.0) -> None:
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        self.scale = scale
        self.labels: tuple[str, ...] = ()
        self._dims = 0
        self._pos: dict[str, list[float]] = {}
        self._neg: dict[str, list[float]] = {}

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
        self._dims = len(features[0])
        self.labels = tuple(labels)
        for label in self.labels:
            pos = [f for f, ls in zip(features, label_sets) if label in ls]
            neg = [f for f, ls in zip(features, label_sets) if label not in ls]
            self._pos[label] = _centroid(pos, self._dims)
            self._neg[label] = _centroid(neg, self._dims)

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.labels:
            raise RuntimeError("PrototypeHead must be fitted or loaded before predict_scores")
        out: list[dict[str, float]] = []
        for x in features:
            if len(x) != self._dims:
                raise ValueError(f"Expected feature dim {self._dims}, got {len(x)}")
            xn = _normalize(x)
            row: dict[str, float] = {}
            for label in self.labels:
                sim_pos = sum(a * b for a, b in zip(xn, self._pos[label]))
                sim_neg = sum(a * b for a, b in zip(xn, self._neg[label]))
                z = self.scale * (sim_pos - sim_neg)
                z = max(-60.0, min(60.0, z))
                row[label] = 1.0 / (1.0 + math.exp(-z))
            out.append(row)
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "type": self.name,
            "scale": self.scale,
            "dims": self._dims,
            "labels": list(self.labels),
            "positive": self._pos,
            "negative": self._neg,
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "PrototypeHead":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        head = cls(scale=float(payload.get("scale", 4.0)))
        head.labels = tuple(payload["labels"])
        head._dims = int(payload["dims"])
        head._pos = {k: [float(v) for v in vec] for k, vec in payload["positive"].items()}
        head._neg = {k: [float(v) for v in vec] for k, vec in payload["negative"].items()}
        return head


def _centroid(vectors: Sequence[Sequence[float]], dims: int) -> list[float]:
    if not vectors:
        return [0.0] * dims
    total = [0.0] * dims
    for vec in vectors:
        for i, v in enumerate(vec):
            total[i] += v
    return _normalize([t / len(vectors) for t in total])
