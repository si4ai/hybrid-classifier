"""outbound action protocol, precision-biased gate, and adapter registry.

precision-vs-recall tradeoff and threshold rationale:
    outbound actions (webhooks, desk wakes, ticket creation, notifications)
    cross an external side-effect boundary where false positives (spurious
    alerts, noisy wakes, wrong state transitions) are substantially more
    costly than false negatives (skipping an uncertain prediction so it stays
    in a queue or awaits judge resolution).

    therefore ActionGate is precision-biased by default:
    - false negatives are preferred over false positives
    - unresolved gray-zone items never trigger actions unless allow_gray=True
    - accepted labels (local or judge-resolved) must meet min_confidence
      (default 0.80), which filters out borderline accepts near a threshold

    for continuous-loop and batch-triage wakes, GrayZoneBatchGate aggregates
    uncertain items and fires one batched webhook only when accumulated
    gray-zone volume or rate crosses an explicit threshold, avoiding one-alert
    per-item noise while still surfacing drift or backlog buildup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, Union, runtime_checkable

from hybrid_classifier.models import Prediction, PresetKind, ProfileDecision
from hybrid_classifier.telemetry.violations import is_strict_protocol

ActionSource = Literal["local", "judge", "gray_override"]
ActionStatus = Literal["delivered", "skipped", "failed"]
LoopLifecycleEventType = Literal["wave_finished", "paused_for_debug", "candidate_ready"]
BatchTriggerEventType = Literal["gray_zone_batch", "drift_alert"]


@dataclass(frozen=True)
class ActionEvent:
    """immutable outbound action payload derived from an accepted prediction."""

    event_id: str
    classifier: str
    item_id: str
    profile: str
    preset: PresetKind
    accepted_labels: tuple[str, ...]
    scores: dict[str, float]
    confidence: float
    source: ActionSource
    gray_labels: tuple[str, ...] = ()
    artifact_version: str = "unversioned"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raw = f"{self.classifier}:{self.item_id}:{self.profile}:{','.join(self.accepted_labels)}"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
            object.__setattr__(self, "event_id", f"act-{digest}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(
                f"ActionEvent.confidence must be in [0.0, 1.0], got {self.confidence}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "classifier": self.classifier,
            "item_id": self.item_id,
            "profile": self.profile,
            "preset": self.preset,
            "accepted_labels": list(self.accepted_labels),
            "scores": dict(self.scores),
            "confidence": self.confidence,
            "source": self.source,
            "gray_labels": list(self.gray_labels),
            "artifact_version": self.artifact_version,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class LoopLifecycleEvent:
    """immutable outbound payload for continuous-loop lifecycle wakes."""

    event_type: LoopLifecycleEventType
    classifier: str
    event_id: str = ""
    cycle: int | None = None
    test_micro_f1: float | None = None
    delta: float | None = None
    split_hash: str = ""
    artifact_path: str = ""
    reasons: tuple[str, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid = ("wave_finished", "paused_for_debug", "candidate_ready")
        if self.event_type not in valid:
            raise ValueError(
                f"LoopLifecycleEvent.event_type must be one of {valid}, got {self.event_type!r}"
            )
        if not self.classifier or not self.classifier.strip():
            raise ValueError("LoopLifecycleEvent.classifier must be non-empty")
        if not self.event_id:
            raw = (
                f"loop:{self.event_type}:{self.classifier}:{self.cycle}:"
                f"{self.split_hash}:{self.test_micro_f1}:{self.artifact_path}"
            )
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
            object.__setattr__(self, "event_id", f"loop-{digest}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_kind": "loop_lifecycle",
            "event_id": self.event_id,
            "event_type": self.event_type,
            "classifier": self.classifier,
            "cycle": self.cycle,
            "test_micro_f1": self.test_micro_f1,
            "delta": self.delta,
            "split_hash": self.split_hash,
            "artifact_path": self.artifact_path,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BatchTriggerEvent:
    """immutable outbound payload fired once when batched gray-zone or drift thresholds trip."""

    event_type: BatchTriggerEventType
    classifier: str
    gray_zone_count: int
    total_count: int
    gray_zone_rate: float
    event_id: str = ""
    threshold_count: int | None = None
    threshold_rate: float | None = None
    sample_item_ids: tuple[str, ...] = ()
    source_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid = ("gray_zone_batch", "drift_alert")
        if self.event_type not in valid:
            raise ValueError(
                f"BatchTriggerEvent.event_type must be one of {valid}, got {self.event_type!r}"
            )
        if not self.classifier or not self.classifier.strip():
            raise ValueError("BatchTriggerEvent.classifier must be non-empty")
        if self.gray_zone_count < 0 or self.total_count < 0:
            raise ValueError("gray_zone_count and total_count must be >= 0")
        if not (0.0 <= self.gray_zone_rate <= 1.0):
            raise ValueError(
                f"gray_zone_rate must be in [0.0, 1.0], got {self.gray_zone_rate}"
            )
        if not self.event_id:
            raw = (
                f"batch:{self.event_type}:{self.classifier}:{self.gray_zone_count}:"
                f"{self.total_count}:{self.source_path}:{','.join(self.sample_item_ids[:5])}"
            )
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
            object.__setattr__(self, "event_id", f"batch-{digest}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_kind": "batch_trigger",
            "event_id": self.event_id,
            "event_type": self.event_type,
            "classifier": self.classifier,
            "gray_zone_count": self.gray_zone_count,
            "total_count": self.total_count,
            "gray_zone_rate": self.gray_zone_rate,
            "threshold_count": self.threshold_count,
            "threshold_rate": self.threshold_rate,
            "sample_item_ids": list(self.sample_item_ids),
            "source_path": self.source_path,
            "metadata": dict(self.metadata),
        }


OutboundEvent = Union[ActionEvent, LoopLifecycleEvent, BatchTriggerEvent]


@dataclass(frozen=True)
class ActionReceipt:
    """structured outcome returned by an ActionAdapter or ActionGate."""

    event_id: str
    adapter_id: str
    dispatched: bool
    status: ActionStatus
    http_status: int | None = None
    attempts: int = 0
    reason: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "adapter_id": self.adapter_id,
            "dispatched": self.dispatched,
            "status": self.status,
            "http_status": self.http_status,
            "attempts": self.attempts,
            "reason": self.reason,
            "error": self.error,
        }


@runtime_checkable
class ActionAdapter(Protocol):
    """outbound action adapter delivering gated outbound event payloads."""

    adapter_id: str

    def dispatch(self, event: OutboundEvent) -> ActionReceipt: ...


@dataclass(frozen=True)
class ActionGate:
    """precision-biased gate deciding whether a prediction triggers an ActionAdapter.

    tradeoff summary:
        - bias: precision-biased by default (FP is more costly than FN)
        - min_confidence: default 0.80 requires strong local score or judge
          confidence before triggering external side effects
        - allow_gray: default False blocks unresolved gray-zone predictions;
          callers that explicitly want recall-biased triggering can opt in
          with allow_gray=True and a lower min_confidence
    """

    min_confidence: float = 0.80
    allow_gray: bool = False
    require_accepted_labels: bool = True
    allowed_labels: tuple[str, ...] = ()
    profile: str | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError(
                f"ActionGate.min_confidence must be in [0.0, 1.0], got {self.min_confidence}"
            )

    def _resolve_profile(self, prediction: Prediction, profile: str | None) -> ProfileDecision:
        target = profile if profile is not None else self.profile
        if target is not None:
            return prediction.for_profile(target)
        if len(prediction.by_profile) == 1:
            only_name = next(iter(prediction.by_profile))
            return prediction.by_profile[only_name]
        raise ValueError(
            f"ambiguous profile for prediction {prediction.item_id!r}; "
            f"specify profile from {sorted(prediction.by_profile.keys())}"
        )

    def evaluate(
        self,
        prediction: Prediction,
        *,
        profile: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[ActionEvent | None, str]:
        """evaluate a prediction and return (ActionEvent, 'ok') or (None, skip_reason)."""

        decision = self._resolve_profile(prediction, profile)
        has_unresolved_gray = bool(decision.gray_labels) and decision.verdict is None

        if has_unresolved_gray and not self.allow_gray:
            return None, "unresolved_gray_zone"

        allowed_set = set(self.allowed_labels)
        accepted = decision.accepted_labels
        source: ActionSource

        if accepted:
            qualifying = tuple(lbl for lbl in accepted if not allowed_set or lbl in allowed_set)
            if not qualifying:
                return None, "label_filtered"
            judge_accepted = set(decision.verdict.accepted_labels) if decision.verdict else set()
            if decision.verdict is not None and any(lbl in judge_accepted for lbl in qualifying):
                source = "judge"
                confidence = float(decision.verdict.confidence)
            else:
                source = "local"
                confidence = max(float(prediction.scores.get(lbl, 0.0)) for lbl in qualifying)
        elif has_unresolved_gray and self.allow_gray:
            qualifying = tuple(
                lbl for lbl in decision.gray_labels if not allowed_set or lbl in allowed_set
            )
            if not qualifying:
                return None, "label_filtered"
            source = "gray_override"
            confidence = max(float(prediction.scores.get(lbl, 0.0)) for lbl in qualifying)
        else:
            if self.require_accepted_labels:
                return None, "no_accepted_labels"
            qualifying = ()
            source = "local"
            confidence = max(prediction.scores.values(), default=0.0)

        confidence = min(1.0, max(0.0, confidence))
        if confidence < self.min_confidence:
            return None, "below_min_confidence"

        raw_key = f"{prediction.classifier}:{prediction.item_id}:{decision.profile}:{','.join(qualifying)}"
        event_id = f"act-{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[:16]}"
        event = ActionEvent(
            event_id=event_id,
            classifier=prediction.classifier,
            item_id=prediction.item_id,
            profile=decision.profile,
            preset=decision.preset,
            accepted_labels=qualifying,
            scores=dict(prediction.scores),
            confidence=confidence,
            source=source,
            gray_labels=decision.gray_labels,
            artifact_version=prediction.artifact_version,
            metadata=dict(metadata) if metadata else {},
        )
        return event, "ok"

    def dispatch(
        self,
        prediction: Prediction,
        adapter: ActionAdapter,
        *,
        profile: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ActionReceipt:
        """gate a prediction and dispatch via adapter only when it passes."""

        if is_strict_protocol() and not isinstance(adapter, ActionAdapter):
            raise TypeError(
                f"adapter {adapter!r} does not satisfy ActionAdapter protocol"
            )
        event, reason = self.evaluate(prediction, profile=profile, metadata=metadata)
        if event is None:
            fallback_id = f"skip-{prediction.classifier}-{prediction.item_id}"
            return ActionReceipt(
                event_id=fallback_id,
                adapter_id=getattr(adapter, "adapter_id", "unknown"),
                dispatched=False,
                status="skipped",
                attempts=0,
                reason=reason,
            )
        receipt = adapter.dispatch(event)
        if is_strict_protocol() and not isinstance(receipt, ActionReceipt):
            raise TypeError(
                f"adapter {adapter.adapter_id!r} returned {type(receipt).__name__}, expected ActionReceipt"
            )
        return receipt

    def dispatch_batch(
        self,
        predictions: Sequence[Prediction],
        adapter: ActionAdapter,
        *,
        profile: str | None = None,
    ) -> list[ActionReceipt]:
        """evaluate and dispatch a sequence of predictions through adapter."""

        return [self.dispatch(pred, adapter, profile=profile) for pred in predictions]


def _record_is_gray(record: Mapping[str, Any]) -> bool:
    """detect whether one escalation or prediction JSONL row represents a gray-zone item."""
    if bool(record.get("escalated")):
        return True
    gray_labels = record.get("gray_labels")
    if isinstance(gray_labels, (list, tuple)) and len(gray_labels) > 0:
        return True
    by_profile = record.get("by_profile")
    if isinstance(by_profile, Mapping):
        for prof in by_profile.values():
            if isinstance(prof, Mapping):
                p_gray = prof.get("gray_labels")
                if isinstance(p_gray, (list, tuple)) and len(p_gray) > 0:
                    return True
                if bool(prof.get("escalated")):
                    return True
    return False


@dataclass(frozen=True)
class GrayZoneBatchGate:
    """batched gray-zone and drift trigger firing once per threshold crossing.

    tradeoff summary:
        - avoids noisy 1-webhook-per-item storms on uncertain predictions
        - fires one BatchTriggerEvent when accumulated gray-zone items reach
          min_gray_count OR when gray_zone_rate >= max_gray_zone_rate (once at
          least min_total_items have been observed)
    """

    min_gray_count: int | None = 10
    max_gray_zone_rate: float | None = None
    min_total_items: int = 1
    max_sample_ids: int = 10

    def __post_init__(self) -> None:
        if self.min_gray_count is None and self.max_gray_zone_rate is None:
            raise ValueError(
                "GrayZoneBatchGate requires min_gray_count and/or max_gray_zone_rate"
            )
        if self.min_gray_count is not None and self.min_gray_count < 1:
            raise ValueError("min_gray_count must be >= 1")
        if self.max_gray_zone_rate is not None and not (0.0 <= self.max_gray_zone_rate <= 1.0):
            raise ValueError(
                f"max_gray_zone_rate must be in [0.0, 1.0], got {self.max_gray_zone_rate}"
            )
        if self.min_total_items < 1:
            raise ValueError("min_total_items must be >= 1")

    def evaluate_records(
        self,
        classifier: str,
        records: Sequence[Mapping[str, Any]],
        *,
        source_path: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> tuple[BatchTriggerEvent | None, str]:
        """evaluate a batch of escalation/prediction records and return at most one event."""
        total = len(records)
        if total == 0:
            return None, "empty_batch"
        gray_ids: list[str] = []
        gray_count = 0
        for idx, rec in enumerate(records):
            if _record_is_gray(rec):
                gray_count += 1
                if len(gray_ids) < self.max_sample_ids:
                    item_id = rec.get("item_id", rec.get("id", f"row-{idx}"))
                    gray_ids.append(str(item_id))

        rate = round(gray_count / total, 6)
        count_tripped = (
            self.min_gray_count is not None and gray_count >= self.min_gray_count
        )
        rate_tripped = (
            self.max_gray_zone_rate is not None
            and total >= self.min_total_items
            and rate >= self.max_gray_zone_rate
        )
        if not count_tripped and not rate_tripped:
            return None, "below_threshold"

        event_type: BatchTriggerEventType = (
            "drift_alert" if rate_tripped and not count_tripped else "gray_zone_batch"
        )
        event = BatchTriggerEvent(
            event_type=event_type,
            classifier=classifier,
            gray_zone_count=gray_count,
            total_count=total,
            gray_zone_rate=rate,
            threshold_count=self.min_gray_count,
            threshold_rate=self.max_gray_zone_rate,
            sample_item_ids=tuple(gray_ids),
            source_path=source_path,
            metadata=dict(metadata) if metadata else {},
        )
        return event, "ok"

    def evaluate_escalation_jsonl(
        self,
        classifier: str,
        jsonl_path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[BatchTriggerEvent | None, str]:
        """read an escalation JSONL file and evaluate batched gray-zone/drift thresholds."""
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"escalation log not found: {path}")
        records: list[Mapping[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except ValueError as exc:
                    raise ValueError(
                        f"corrupt JSON in escalation log {path} at line {line_no}: {exc}"
                    ) from exc
                if not isinstance(obj, Mapping):
                    raise ValueError(
                        f"expected JSON object in escalation log {path} at line {line_no}"
                    )
                records.append(obj)
        return self.evaluate_records(
            classifier,
            records,
            source_path=str(path),
            metadata=metadata,
        )

    def dispatch_escalation_jsonl(
        self,
        classifier: str,
        jsonl_path: str | Path,
        adapter: ActionAdapter,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ActionReceipt:
        """evaluate an escalation JSONL file and dispatch a single webhook when tripped."""
        if is_strict_protocol() and not isinstance(adapter, ActionAdapter):
            raise TypeError(
                f"adapter {adapter!r} does not satisfy ActionAdapter protocol"
            )
        event, reason = self.evaluate_escalation_jsonl(
            classifier,
            jsonl_path,
            metadata=metadata,
        )
        if event is None:
            return ActionReceipt(
                event_id=f"skip-batch-{classifier}",
                adapter_id=getattr(adapter, "adapter_id", "unknown"),
                dispatched=False,
                status="skipped",
                attempts=0,
                reason=reason,
            )
        receipt = adapter.dispatch(event)
        if is_strict_protocol() and not isinstance(receipt, ActionReceipt):
            raise TypeError(
                f"adapter {adapter.adapter_id!r} returned {type(receipt).__name__}, expected ActionReceipt"
            )
        return receipt


ActionAdapterFactory = Callable[..., ActionAdapter]


class ActionRegistry:
    """registry mapping action adapter names to ActionAdapter factories."""

    def __init__(self) -> None:
        self._factories: dict[str, ActionAdapterFactory] = {}

    def register(self, name: str, factory: ActionAdapterFactory) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("action adapter name must be non-empty")
        self._factories[key] = factory

    def has(self, name: str) -> bool:
        return name.strip().lower() in self._factories

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys()))

    def create(self, name: str, **kwargs: Any) -> ActionAdapter:
        key = name.strip().lower()
        if key not in self._factories:
            raise KeyError(
                f"unknown action adapter {name!r}; registered adapters: {list(self.names())}"
            )
        return self._factories[key](**kwargs)


_DEFAULT_ACTION_REGISTRY = ActionRegistry()


def default_action_registry() -> ActionRegistry:
    """return the default registry of built-in outbound action adapters."""

    return _DEFAULT_ACTION_REGISTRY


def list_action_adapters() -> tuple[str, ...]:
    """return the sorted names of all registered action adapters."""

    return _DEFAULT_ACTION_REGISTRY.names()


def get_action_adapter(name: str, **kwargs: Any) -> ActionAdapter:
    """instantiate a registered action adapter by name."""

    return _DEFAULT_ACTION_REGISTRY.create(name, **kwargs)
