"""miner protocol, MinedItem provenance record, and thread-safe MinerRegistry."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Callable, Iterable, Protocol, runtime_checkable

from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.models import Item


@dataclass(frozen=True)
class MinedItem:
    """candidate item produced by a domain miner with provenance and optional labels."""

    item: Item
    labels: tuple[str, ...] = ()
    group: str = ""
    source: str = ""
    reason: str = ""
    priority: float = 0.0
    has_label: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_labeled_row(self) -> LabeledRow:
        """convert this mined item into a LabeledRow for stage 1 curation."""
        meta = dict(self.item.metadata)
        for key, val in self.metadata.items():
            if key not in meta:
                meta[key] = val
        enriched = Item(id=self.item.id, text=self.item.text, metadata=meta)
        return LabeledRow(item=enriched, labels=tuple(self.labels), group=self.group)


@runtime_checkable
class MinerAdapter(Protocol):
    """protocol for domain miners feeding candidate items into stage 1 curation.

    satisfies hybrid_classifier.protocols.MinerAdapter via mine(limit) while
    exposing rich provenance through mine_items(limit).
    """

    name: str

    def mine(self, limit: int) -> Iterable[Item]: ...

    def mine_items(self, limit: int) -> list[MinedItem]: ...


MinerFactory = Callable[..., MinerAdapter]


class MinerRegistry:
    """thread-safe registry mapping miner type names to factory callables."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._factories: dict[str, MinerFactory] = {}

    def register(
        self, kind: str, factory: MinerFactory, *, replace: bool = False
    ) -> MinerFactory:
        if not kind:
            raise ValueError("miner kind must be a non-empty string")
        with self._lock:
            existing = self._factories.get(kind)
            if existing is not None and existing is not factory and not replace:
                raise ValueError(f"miner kind {kind!r} is already registered")
            self._factories[kind] = factory
        return factory

    def get(self, kind: str) -> MinerFactory:
        with self._lock:
            try:
                return self._factories[kind]
            except KeyError:
                raise KeyError(
                    f"unknown miner kind {kind!r}; registered: {list(self.names())}"
                ) from None

    def has(self, kind: str) -> bool:
        with self._lock:
            return kind in self._factories

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._factories.keys()))

    def build(self, kind: str, **kwargs: Any) -> MinerAdapter:
        factory = self.get(kind)
        return factory(**kwargs)


_DEFAULT = MinerRegistry()


def default_miner_registry() -> MinerRegistry:
    """process-wide registry holding the built-in domain miners."""
    return _DEFAULT
