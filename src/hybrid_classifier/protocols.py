"""explicit Protocol interfaces for pluggable hybrid-classifier components."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Protocol, Sequence, runtime_checkable

from hybrid_classifier.actions.protocol import ActionAdapter
from hybrid_classifier.features.adapter import FeatureAdapter, SignalProvider
from hybrid_classifier.judge.ledger import BudgetLedger
from hybrid_classifier.models import (
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    ResourceSnapshot,
    ThresholdBand,
)


@runtime_checkable
class EncoderAdapter(Protocol):
    """strategy/adapter producing dense embeddings for input items."""

    encoder_id: str
    revision: str
    device: str
    dtype: str

    @property
    def dims(self) -> int: ...

    def preload(self) -> None: ...

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """extracts a named feature vector for each item."""

    name: str

    @property
    def dims(self) -> int: ...

    def extract(self, items: Sequence[Item]) -> list[list[float]]: ...


@runtime_checkable
class HeadStrategy(Protocol):
    """multi-label scoring head mapping feature vectors to per-label probabilities."""

    name: str
    labels: tuple[str, ...]

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> None: ...

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]: ...

    def save(self, directory: Path) -> None: ...

    @classmethod
    def load(cls, directory: Path) -> "HeadStrategy": ...


@runtime_checkable
class ThresholdCalibrator(Protocol):
    """calibrates raw scores or tunes operating-profile threshold bands."""

    def calibrate_band(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
        profile: OperatingProfile,
    ) -> ThresholdBand: ...


@runtime_checkable
class MinerAdapter(Protocol):
    """domain-specific miner yielding candidate items for labeling and retraining."""

    name: str

    def mine(self, limit: int) -> Iterable[Item]: ...


@runtime_checkable
class JudgeAdapter(Protocol):
    """outbound judge adapter resolving gray-zone items."""

    judge_id: str

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]: ...


@runtime_checkable
class ResourceMonitor(Protocol):
    """samples system resources and identifies the active bottleneck."""

    def snapshot(self, stage: str, classifier: str | None = None) -> ResourceSnapshot: ...


__all__ = [
    "ActionAdapter",
    "BudgetLedger",
    "EncoderAdapter",
    "FeatureAdapter",
    "FeatureExtractor",
    "HeadStrategy",
    "JudgeAdapter",
    "MinerAdapter",
    "ResourceMonitor",
    "SignalProvider",
    "ThresholdCalibrator",
]
