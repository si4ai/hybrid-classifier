"""pairwise similarity scoring head over cosine and interaction features."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

PAIRWISE_HEAD_TYPE = "pairwise_similarity"


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


class PairwiseSimilarityHead:
    """regularized logistic head over symmetric pair interaction features.

    implements HeadStrategy so ArtifactStore, PromotionStore, and BandCalibrator
    work identically to other classifier heads. the positive label (for example
    'similar' or 'duplicate') receives a calibrated probability in [0, 1].
    """

    name = PAIRWISE_HEAD_TYPE

    def __init__(
        self,
        *,
        learning_rate: float = 0.25,
        epochs: int = 120,
        l2: float = 0.01,
        signal_keys: Sequence[str] = (),
    ) -> None:
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.signal_keys: tuple[str, ...] = tuple(str(k) for k in signal_keys)
        self.labels: tuple[str, ...] = ()
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.dims: int = 0

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> None:
        if not features:
            raise ValueError("cannot fit pairwise head on empty features")
        if len(labels) != 1:
            raise ValueError(
                f"pairwise head requires exactly one positive label, got {list(labels)!r}"
            )
        positive = str(labels[0])
        self.labels = (positive,)
        dims = len(features[0])
        self.dims = dims
        targets = [1.0 if positive in set(ls) else 0.0 for ls in label_sets]
        n = float(len(features))

        # initialize cosine weight (index 0) positively so small datasets converge cleanly.
        w = [0.0] * dims
        if dims > 0:
            w[0] = 1.0
        b = 0.0
        lr = self.learning_rate
        l2 = self.l2

        for _ in range(self.epochs):
            grad_w = [0.0] * dims
            grad_b = 0.0
            for x, y in zip(features, targets):
                z = b + sum(wi * xi for wi, xi in zip(w, x))
                err = _sigmoid(z) - y
                grad_b += err
                for j in range(dims):
                    grad_w[j] += err * x[j]
            b -= lr * (grad_b / n)
            for j in range(dims):
                w[j] -= lr * ((grad_w[j] / n) + l2 * w[j])

        self.weights = w
        self.bias = b

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.labels:
            raise RuntimeError("pairwise head has not been fitted")
        positive = self.labels[0]
        out: list[dict[str, float]] = []
        for x in features:
            z = self.bias + sum(wi * xi for wi, xi in zip(self.weights, x))
            out.append({positive: _sigmoid(z)})
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.name,
            "labels": list(self.labels),
            "dims": self.dims,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "signal_keys": list(self.signal_keys),
            "weights": self.weights,
            "bias": self.bias,
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "PairwiseSimilarityHead":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        head = cls(
            learning_rate=float(payload.get("learning_rate", 0.25)),
            epochs=int(payload.get("epochs", 120)),
            l2=float(payload.get("l2", 0.01)),
            signal_keys=tuple(payload.get("signal_keys", ())),
        )
        head.labels = tuple(str(x) for x in payload["labels"])
        head.dims = int(payload["dims"])
        head.weights = [float(x) for x in payload["weights"]]
        head.bias = float(payload["bias"])
        return head
