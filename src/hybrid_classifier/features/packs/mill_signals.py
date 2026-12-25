"""reference messaging and wake-event signal pack implementing FeatureAdapter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from hybrid_classifier.models import Item

_ROLE_BUCKETS = ("human", "builder", "validator", "release", "gardener", "auditor", "system")
_CARD_STATES = ("open", "claimed", "shipped", "done", "blocked")


def _nonneg_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and fval >= 0.0 else default
    return default


def _bool_flag(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return 1.0 if value > 0 else 0.0
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"1", "true", "yes"} else 0.0
    if isinstance(value, (list, tuple, set)):
        return 1.0 if len(value) > 0 else 0.0
    return 0.0


def _bucket(value: float, low: float, high: float) -> str:
    if value <= 0.0:
        return "none"
    if value < low:
        return "low"
    if value < high:
        return "mid"
    return "high"


@dataclass(frozen=True)
class MillEventSignalAdapter:
    """extracts messaging, queue, and card-state signals from optional metadata.

    this adapter has zero runtime dependency on external desk or mail services:
    callers pass ordinary dict keys in item.metadata and omitted keys default
    safely to zero.
    """

    adapter_id: str = "mill_event"
    include_text: bool = True
    signal_prefix: str = "mill"
    queue_age_scale_s: float = 3600.0

    def _compute_row(self, item: Item) -> tuple[dict[str, float], str, str]:
        meta = item.metadata
        direct_mention = _bool_flag(
            meta.get(
                "direct_mention",
                meta.get("is_direct_mention", meta.get("mentioned", meta.get("mentions"))),
            )
        )
        thread_depth = _nonneg_float(
            meta.get("thread_depth", meta.get("reply_depth", meta.get("thread_length")))
        )
        thread_depth_norm = min(1.0, thread_depth / 10.0)

        raw_role = str(
            meta.get("sender_role") or meta.get("from_role") or meta.get("author_role") or ""
        ).strip().lower()
        role_bucket = raw_role if raw_role in _ROLE_BUCKETS else ("other" if raw_role else "unknown")

        if "queue_age_s" in meta or "queue_age_seconds" in meta or "age_seconds" in meta:
            queue_age_s = _nonneg_float(
                meta.get("queue_age_s", meta.get("queue_age_seconds", meta.get("age_seconds")))
            )
        elif "age_minutes" in meta:
            queue_age_s = _nonneg_float(meta.get("age_minutes")) * 60.0
        else:
            queue_age_s = 0.0
        scale = self.queue_age_scale_s if self.queue_age_scale_s > 0.0 else 3600.0
        queue_age_norm = min(1.0, queue_age_s / scale)

        raw_state = str(
            meta.get("card_state") or meta.get("state") or meta.get("status") or ""
        ).strip().lower()
        has_card = _bool_flag(meta.get("has_card", meta.get("card_id")))
        if has_card == 0.0 and raw_state in _CARD_STATES:
            has_card = 1.0
        card_blocked = _bool_flag(meta.get("card_blocked"))
        if raw_state == "blocked":
            card_blocked = 1.0
        card_urgent = _bool_flag(meta.get("card_urgent", meta.get("urgent")))

        signals: dict[str, float] = {
            "direct_mention": direct_mention,
            "thread_depth": thread_depth,
            "thread_depth_norm": thread_depth_norm,
            "queue_age_s": queue_age_s,
            "queue_age_norm": queue_age_norm,
            "has_card": has_card,
            "card_urgent": card_urgent,
            "card_is_open": 1.0 if raw_state == "open" else 0.0,
            "card_is_claimed": 1.0 if raw_state == "claimed" else 0.0,
            "card_is_shipped": 1.0 if raw_state == "shipped" else 0.0,
            "card_is_done": 1.0 if raw_state == "done" else 0.0,
            "card_is_blocked": card_blocked,
            "sender_is_human": 1.0 if role_bucket == "human" else 0.0,
            "sender_is_builder": 1.0 if role_bucket == "builder" else 0.0,
            "sender_is_validator": 1.0 if role_bucket == "validator" else 0.0,
            "sender_is_release": 1.0 if role_bucket == "release" else 0.0,
            "sender_is_gardener": 1.0 if role_bucket == "gardener" else 0.0,
            "sender_is_auditor": 1.0 if role_bucket == "auditor" else 0.0,
            "sender_is_system": 1.0 if role_bucket == "system" else 0.0,
            "sender_is_other": 1.0 if role_bucket == "other" else 0.0,
        }
        card_label = raw_state if raw_state in _CARD_STATES else ("none" if not has_card else "other")
        return signals, role_bucket, card_label

    def to_text(self, item: Item) -> str:
        signals, role_bucket, card_label = self._compute_row(item)
        p = self.signal_prefix
        parts: list[str] = []
        if self.include_text and item.text:
            parts.append(item.text)
        parts.append(f"{p}.direct_mention={int(signals['direct_mention'])}")
        parts.append(f"{p}.sender_role={role_bucket}")
        parts.append(f"{p}.thread_depth={_bucket(signals['thread_depth'], 2.0, 6.0)}")
        parts.append(f"{p}.queue_age={_bucket(signals['queue_age_norm'], 0.2, 0.7)}")
        parts.append(f"{p}.card_state={card_label}")
        if signals["card_urgent"] > 0.0:
            parts.append(f"{p}.urgent=1")
        return "\n".join(parts)

    def extract_signals(self, items: Sequence[Item]) -> list[dict[str, float]]:
        return [self._compute_row(item)[0] for item in items]

    def adapt_items(self, items: Sequence[Item]) -> list[Item]:
        return [
            Item(id=item.id, text=self.to_text(item), metadata=dict(item.metadata))
            for item in items
        ]
