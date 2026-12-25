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
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

from hybrid_classifier.models import Prediction, PresetKind, ProfileDecision
from hybrid_classifier.telemetry.violations import is_strict_protocol

ActionSource = Literal["local", "judge", "gray_override"]
ActionStatus = Literal["delivered", "skipped", "failed"]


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


@runtime_checkable
class ActionAdapter(Protocol):
    """outbound action adapter delivering gated ActionEvent payloads."""

    adapter_id: str

    def dispatch(self, event: ActionEvent) -> ActionReceipt: ...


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
