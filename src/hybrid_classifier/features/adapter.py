"""pluggable FeatureAdapter / SignalProvider seam for domain-agnostic inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from hybrid_classifier.models import Item


@runtime_checkable
class FeatureAdapter(Protocol):
    """strategy/adapter converting domain items and metadata into text and numeric signals."""

    adapter_id: str

    def to_text(self, item: Item) -> str: ...

    def extract_signals(self, items: Sequence[Item]) -> list[dict[str, float]]: ...

    def adapt_items(self, items: Sequence[Item]) -> list[Item]: ...


SignalProvider = FeatureAdapter


@dataclass(frozen=True)
class TextFeatureAdapter:
    """built-in adapter passing through item.text with optional metadata field tags."""

    adapter_id: str = "text"
    metadata_fields: tuple[str, ...] = ()

    def to_text(self, item: Item) -> str:
        if not self.metadata_fields:
            return item.text
        parts = [item.text] if item.text else []
        for key in self.metadata_fields:
            if key in item.metadata and item.metadata[key] is not None:
                parts.append(f"{key}={item.metadata[key]}")
        return "\n".join(parts)

    def extract_signals(self, items: Sequence[Item]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for item in items:
            signals: dict[str, float] = {
                "text_len": float(len(item.text)),
                "word_count": float(len(item.text.split())),
            }
            for key in self.metadata_fields:
                val = item.metadata.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    signals[key] = float(val)
            out.append(signals)
        return out

    def adapt_items(self, items: Sequence[Item]) -> list[Item]:
        if not self.metadata_fields:
            return list(items)
        return [
            Item(id=item.id, text=self.to_text(item), metadata=dict(item.metadata))
            for item in items
        ]


@dataclass(frozen=True)
class DictSignalAdapter:
    """built-in adapter rendering structured dict/AST/graph/tabular metadata signals."""

    adapter_id: str = "dict_signals"
    signal_keys: tuple[str, ...] = ()
    include_text: bool = True
    signal_prefix: str = "sig"

    def _selected_keys(self, item: Item) -> list[str]:
        if self.signal_keys:
            return [k for k in self.signal_keys if k in item.metadata]
        return sorted(item.metadata.keys())

    def to_text(self, item: Item) -> str:
        parts: list[str] = []
        if self.include_text and item.text:
            parts.append(item.text)
        for key in self._selected_keys(item):
            val = item.metadata[key]
            if val is None:
                continue
            if isinstance(val, (list, tuple, set)):
                joined = ",".join(str(x) for x in val)
                parts.append(f"{self.signal_prefix}.{key}={joined}")
            else:
                parts.append(f"{self.signal_prefix}.{key}={val}")
        return "\n".join(parts)

    def extract_signals(self, items: Sequence[Item]) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        for item in items:
            row: dict[str, float] = {}
            for key in self._selected_keys(item):
                val = item.metadata[key]
                if isinstance(val, bool):
                    row[key] = 1.0 if val else 0.0
                elif isinstance(val, (int, float)):
                    row[key] = float(val)
                elif isinstance(val, (list, tuple, set)):
                    row[f"{key}_count"] = float(len(val))
            rows.append(row)
        return rows

    def adapt_items(self, items: Sequence[Item]) -> list[Item]:
        return [
            Item(id=item.id, text=self.to_text(item), metadata=dict(item.metadata))
            for item in items
        ]
