"""uncertainty gray-zone policy and presets for estimator mode.

A continuous prediction is "gray" (uncertain) when its prediction interval is wide
relative to the training target spread, or when it falls outside the training
target range (extrapolation). Gray items are escalated to the Judge when the
Judge is enabled; otherwise the local estimate is kept and flagged.

Escalation tradeoff (documented per preset):
- false escalation: an item whose local estimate was reliable is sent to the
  Judge anyway. Cost: extra Judge calls, tokens, and latency.
- missed escalation: an item whose local estimate was unreliable is kept local.
  Cost: a wrong continuous value is returned without review.
The recall preset escalates more (narrow width limit), preferring false
escalations over missed escalations. The precision preset escalates less (wide
width limit), preferring missed escalations over false escalations. balanced
sits between them. The relative width is the predictive spread (sqrt of ensemble
disagreement variance plus residual variance) divided by the training target
std. Width limits are fractions of the training target std and can be
overridden per profile in TOML.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Any, Mapping

ESTIMATOR_PRESETS = ("recall", "balanced", "precision")


@dataclass(frozen=True)
class EstimatorPreset:
    name: str
    max_relative_width: float
    preferred_error: str
    rationale: str


BUILTIN_ESTIMATOR_PRESETS: dict[str, EstimatorPreset] = {
    "recall": EstimatorPreset(
        name="recall",
        max_relative_width=0.25,
        preferred_error="false_escalation",
        rationale=(
            "Recall-biased escalation for estimates that feed discovery or review: a missed "
            "escalation returns an unreliable value unreviewed, while a false escalation only "
            "spends one extra Judge call, so the interval-width limit is narrow and more items "
            "are escalated."
        ),
    ),
    "balanced": EstimatorPreset(
        name="balanced",
        max_relative_width=0.40,
        preferred_error="equal",
        rationale=(
            "Balanced escalation weighing false escalations (extra Judge cost) and missed "
            "escalations (unreviewed unreliable estimates) equally."
        ),
    ),
    "precision": EstimatorPreset(
        name="precision",
        max_relative_width=0.70,
        preferred_error="missed_escalation",
        rationale=(
            "Precision-biased escalation for cost-sensitive or high-volume estimation: false "
            "escalations waste Judge calls and tokens, so the interval-width limit is wide and "
            "only clearly unreliable estimates are escalated."
        ),
    ),
}


@dataclass(frozen=True)
class EstimatorProfile:
    """named estimator operating profile: interval coverage and gray-zone width limit."""

    name: str
    preset: str
    max_relative_width: float
    interval_z: float = 1.96
    preferred_error: str = "equal"
    rationale: str = ""
    source: str = "preset"

    def __post_init__(self) -> None:
        if self.max_relative_width <= 0.0:
            raise ValueError(f"profile {self.name!r} max_relative_width must be positive")
        if self.interval_z <= 0.0:
            raise ValueError(f"profile {self.name!r} interval_z must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "preset": self.preset,
            "max_relative_width": self.max_relative_width,
            "interval_z": self.interval_z,
            "preferred_error": self.preferred_error,
            "rationale": self.rationale,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EstimatorProfile":
        return cls(
            name=str(raw["name"]),
            preset=str(raw.get("preset", "balanced")),
            max_relative_width=float(raw["max_relative_width"]),
            interval_z=float(raw.get("interval_z", 1.96)),
            preferred_error=str(raw.get("preferred_error", "equal")),
            rationale=str(raw.get("rationale", "")),
            source=str(raw.get("source", "artifact")),
        )


@dataclass(frozen=True)
class BucketSpec:
    """optional ordinal buckets over the continuous estimate (edges ascending)."""

    edges: tuple[float, ...]
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.edges:
            raise ValueError("buckets.edges must be non-empty")
        if list(self.edges) != sorted(self.edges) or len(set(self.edges)) != len(self.edges):
            raise ValueError("buckets.edges must be strictly ascending")
        if len(self.labels) != len(self.edges) + 1:
            raise ValueError("buckets.labels must have exactly len(edges) + 1 entries")

    def bucket_for(self, value: float) -> str:
        return self.labels[bisect_right(self.edges, value)]

    def to_dict(self) -> dict[str, Any]:
        return {"edges": list(self.edges), "labels": list(self.labels)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "BucketSpec | None":
        if not raw:
            return None
        return cls(
            edges=tuple(float(x) for x in raw["edges"]),
            labels=tuple(str(x) for x in raw["labels"]),
        )


@dataclass(frozen=True)
class UncertaintyAssessment:
    interval_low: float
    interval_high: float
    interval_width: float
    relative_width: float
    out_of_range: bool
    gray: bool
    reasons: tuple[str, ...]


def assess_uncertainty(
    *,
    value: float,
    disagreement: float,
    residual_std: float,
    target_std: float,
    target_min: float,
    target_max: float,
    profile: EstimatorProfile,
) -> UncertaintyAssessment:
    """combine ensemble disagreement and residual spread into an interval and gray flag."""

    spread = math.sqrt(disagreement * disagreement + residual_std * residual_std)
    half = profile.interval_z * spread
    low = value - half
    high = value + half
    width = 2.0 * half
    scale = target_std if target_std > 1e-12 else 1.0
    relative = spread / scale
    out_of_range = value < target_min or value > target_max
    reasons: list[str] = []
    if relative > profile.max_relative_width:
        reasons.append("wide_interval")
    if out_of_range:
        reasons.append("out_of_range")
    return UncertaintyAssessment(
        interval_low=low,
        interval_high=high,
        interval_width=width,
        relative_width=relative,
        out_of_range=out_of_range,
        gray=bool(reasons),
        reasons=tuple(reasons),
    )


def serialize_estimator_policy(
    profiles: Mapping[str, EstimatorProfile],
    *,
    default_profile: str,
    buckets: BucketSpec | None,
) -> dict[str, Any]:
    return {
        "task": "estimator",
        "default_profile": default_profile,
        "profiles": {name: prof.to_dict() for name, prof in profiles.items()},
        "buckets": buckets.to_dict() if buckets is not None else None,
    }


def deserialize_estimator_policy(
    raw: Mapping[str, Any],
) -> tuple[dict[str, EstimatorProfile], str, BucketSpec | None]:
    if raw.get("task") != "estimator":
        raise ValueError("profiles.json is not an estimator policy")
    profiles = {
        str(name): EstimatorProfile.from_dict(item) for name, item in raw.get("profiles", {}).items()
    }
    default_profile = str(raw.get("default_profile", "balanced"))
    return profiles, default_profile, BucketSpec.from_dict(raw.get("buckets"))
