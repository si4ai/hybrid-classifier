"""Stage 2: train a candidate head on the train split only (Strategy: Trainer).

Trainers are pluggable behind the Trainer protocol. Two lightweight, dependency-free
defaults ship: LinearLogisticTrainer (one-vs-rest logistic regression) and
PrototypeTrainer (per-label centroid prototype, cosine similarity mapped to [0, 1]).
The stage only ever receives CuratedSplit.train, never held-out rows.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.protocols import HeadStrategy


@runtime_checkable
class Trainer(Protocol):
    """Strategy that fits a HeadStrategy from training features and labels."""

    name: str

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> HeadStrategy: ...


class LinearLogisticTrainer:
    """Default trainer: the existing pure-Python one-vs-rest logistic head."""

    name = "linear_logistic"

    def __init__(
        self, *, learning_rate: float = 0.2, epochs: int = 80, l2: float = 0.01
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> HeadStrategy:
        head = LinearLogisticHead(
            learning_rate=self.learning_rate, epochs=self.epochs, l2=self.l2
        )
        head.fit(features, label_sets, labels)
        return head


from hybrid_classifier.heads.prototype import PrototypeHead


class PrototypeTrainer:
    """Lightweight alternative trainer: class-centroid prototypes."""

    name = "prototype"

    def __init__(self, *, scale: float = 4.0) -> None:
        self.scale = scale

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> HeadStrategy:
        head = PrototypeHead(scale=self.scale)
        head.fit(features, label_sets, labels)
        return head


TRAINERS: dict[str, type] = {
    "linear_logistic": LinearLogisticTrainer,
    "prototype": PrototypeTrainer,
}


def make_trainer(name: str, **kwargs: Any) -> Trainer:
    if name not in TRAINERS:
        raise ValueError(f"Unknown trainer {name!r}; choose one of {sorted(TRAINERS)}")
    return TRAINERS[name](**kwargs)


