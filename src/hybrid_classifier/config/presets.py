"""Built-in operating presets with explicit precision-vs-recall tradeoff metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from hybrid_classifier.models import GrayFallback, PresetKind, ThresholdBand


@dataclass(frozen=True)
class PresetDefinition:
    """Default operating parameters and documented FP/FN rationale for a preset."""

    name: PresetKind
    objective: str
    default_band: ThresholdBand
    gray_fallback: GrayFallback
    preferred_error: Literal["false_positive", "false_negative", "equal"]
    precision_floor: float | None
    recall_floor: float | None
    rationale: str
    # None keeps one global band per profile (historical behavior).
    min_support_for_band: int | None = None
    max_gray_rate: float | None = None


BUILTIN_PRESETS: dict[PresetKind, PresetDefinition] = {
    "recall": PresetDefinition(
        name="recall",
        objective="max_recall_at_precision_floor",
        default_band=ThresholdBand(low=0.30, high=0.55, source="preset:recall"),
        gray_fallback="accept",
        preferred_error="false_positive",
        precision_floor=0.45,
        recall_floor=None,
        rationale=(
            "Recall-biased preset for discovery and agent context tools: false negatives hide "
            "relevant items, while false positives only add extra candidates within a precision floor."
        ),
    ),
    "balanced": PresetDefinition(
        name="balanced",
        objective="max_f1",
        default_band=ThresholdBand(low=0.40, high=0.65, source="preset:balanced"),
        gray_fallback="undecided",
        preferred_error="equal",
        precision_floor=None,
        recall_floor=None,
        rationale=(
            "Balanced preset weighting false positives and false negatives equally via F1; "
            "uncertain items without a Judge are returned as undecided."
        ),
    ),
    "precision": PresetDefinition(
        name="precision",
        objective="max_precision_at_recall_floor",
        default_band=ThresholdBand(low=0.55, high=0.80, source="preset:precision"),
        gray_fallback="reject",
        preferred_error="false_negative",
        precision_floor=None,
        recall_floor=0.60,
        rationale=(
            "Precision-biased preset for trigger, wake, and CI blocker tools: false positives "
            "cause wasted actions or tokens, so uncertain items are rejected within a recall floor."
        ),
    ),
}
