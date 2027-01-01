"""core domain models and value objects for hybrid-classifier."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Literal

DecisionKind = Literal["accept", "gray", "reject", "undecided"]
PresetKind = Literal["recall", "balanced", "precision"]
GrayFallback = Literal["accept", "reject", "undecided"]
EscalationMode = Literal["sync", "async", "off"]
EscalationStatus = Literal[
    "judged",
    "unescalated:budget",
    "unescalated:judge_off",
    "unescalated:no_verdict",
    "unescalated:error",
]


@dataclass(frozen=True)
class Item:
    """immutable input item to classify."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    content_sha: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Item.id must be non-empty")
        if not self.content_sha:
            digest = hashlib.sha256(self.text.encode("utf-8")).hexdigest()
            object.__setattr__(self, "content_sha", digest)


@dataclass(frozen=True)
class ThresholdBand:
    """dual-band decision interval: < low reject, [low, high] gray, > high accept."""

    low: float
    high: float
    source: str = "preset"

    def __post_init__(self) -> None:
        if not (0.0 <= self.low <= self.high <= 1.0):
            raise ValueError(
                f"Invalid ThresholdBand: require 0.0 <= low ({self.low}) <= high ({self.high}) <= 1.0"
            )

    def classify_score(self, score: float) -> Literal["accept", "gray", "reject"]:
        if score > self.high:
            return "accept"
        if score < self.low:
            return "reject"
        return "gray"


@dataclass(frozen=True)
class OperatingProfile:
    """named operating profile controlling precision/recall bias and gray-zone handling."""

    name: str
    preset: PresetKind
    default_band: ThresholdBand
    class_bands: dict[str, ThresholdBand] = field(default_factory=dict)
    gray_fallback: GrayFallback = "undecided"
    preferred_error: Literal["false_positive", "false_negative", "equal"] = "equal"
    rationale: str = ""
    # Optional per-profile calibration controls. None keeps the historical single
    # global band. See calibration/bands.py for the precision-vs-recall tradeoff.
    min_support_for_band: int | None = None
    max_gray_rate: float | None = None
    # Optional per-source threshold overrides and tail-block operating-point lock.
    # See calibration/source_thresholds.py for precision-vs-recall rationale and
    # grouped-OOF percentile fallback when a source has < min_positives val positives.
    source_field: str | None = None
    source_bands: dict[str, ThresholdBand] = field(default_factory=dict)
    source_oof_fallback_min_positives: int = 10
    source_oof_percentile: float | None = None
    tail_block_max_score: float | None = None

    def band_for(self, label: str, *, source: str | None = None) -> ThresholdBand:
        if source is not None and source in self.source_bands:
            return self.source_bands[source]
        return self.class_bands.get(label, self.default_band)

    def classify_score_for(
        self,
        label: str,
        score: float,
        *,
        source: str | None = None,
    ) -> Literal["accept", "gray", "reject"]:
        if self.tail_block_max_score is not None and score <= self.tail_block_max_score:
            return "reject"
        return self.band_for(label, source=source).classify_score(score)


@dataclass(frozen=True)
class JudgeRequest:
    """outbound escalation request for an item placed in the gray zone."""

    classifier: str
    item_id: str
    text: str
    candidate_labels: tuple[str, ...]
    scores: dict[str, float]
    profiles: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeVerdict:
    """verdict returned by a JudgeAdapter."""

    item_id: str
    accepted_labels: tuple[str, ...]
    rejected_labels: tuple[str, ...]
    judge_id: str
    confidence: float = 1.0
    notes: str = ""


@dataclass(frozen=True)
class EscalationRecord:
    """audit record written when an item enters the gray zone."""

    classifier: str
    item_id: str
    profiles: tuple[str, ...]
    gray_labels: tuple[str, ...]
    scores: dict[str, float]
    judge_called: bool
    verdict: JudgeVerdict | None = None
    fallback_applied: bool = False
    escalation_status: EscalationStatus = "unescalated:no_verdict"


@dataclass(frozen=True)
class ProfileDecision:
    """classification result for a single operating profile on one item."""

    profile: str
    preset: PresetKind
    accepted_labels: tuple[str, ...]
    decisions: dict[str, DecisionKind]
    gray_labels: tuple[str, ...]
    escalated: bool
    verdict: JudgeVerdict | None = None


@dataclass(frozen=True)
class Prediction:
    """single-pass prediction holding shared scores and per-profile decisions."""

    classifier: str
    item_id: str
    scores: dict[str, float]
    by_profile: dict[str, ProfileDecision]
    artifact_version: str = "unversioned"
    escalations: tuple[EscalationRecord, ...] = ()
    # set when the classifier configures a deterministic precheck stage
    precheck: dict | None = None

    def for_profile(self, profile: str) -> ProfileDecision:
        if profile not in self.by_profile:
            raise KeyError(f"Profile {profile!r} not present in prediction for {self.classifier!r}")
        return self.by_profile[profile]


@dataclass(frozen=True)
class EvalMetrics:
    """evaluation metrics keeping precision and recall explicit alongside F1 and honest savings."""

    classifier: str
    profile: str
    precision: float
    recall: float
    micro_f1: float
    macro_f1: float
    zero_f1_count: int
    per_label: dict[str, dict[str, float]] = field(default_factory=dict)
    escalation_rate: float = 0.0
    judge_calls: int = 0
    budget_unescalated_count: int = 0
    budget_unescalated_rate: float = 0.0
    resolved_locally_pct: float = 0.0


@dataclass(frozen=True)
class ResourceSnapshot:
    """point-in-time system resource reading and bottleneck diagnosis."""

    stage: str
    classifier: str | None
    cpu_percent: float
    ram_used_mb: float
    ram_total_mb: float
    disk_free_gb: float
    open_fds: int
    fd_limit: int
    gpu_util_percent: float | None = None
    gpu_vram_used_mb: float | None = None
    gpu_vram_total_mb: float | None = None
    bottleneck: str = "none"
