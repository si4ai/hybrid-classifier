"""built-in reference domain signal packs and name registry.

every pack implements FeatureAdapter using ordinary metadata dicts and text,
keeping hybrid-classifier generic with zero hard dependency on external tools.
"""

from __future__ import annotations

from typing import Any, Callable

from hybrid_classifier.features.adapter import FeatureAdapter
from hybrid_classifier.features.packs.document_signals import DocumentStructureSignalAdapter
from hybrid_classifier.features.packs.mill_signals import MillEventSignalAdapter
from hybrid_classifier.features.packs.rco_signals import RcoGraphSignalAdapter

SignalPackFactory = Callable[..., FeatureAdapter]


class SignalPackRegistry:
    """registry mapping pack names to FeatureAdapter factories."""

    def __init__(self) -> None:
        self._factories: dict[str, SignalPackFactory] = {}

    def register(self, name: str, factory: SignalPackFactory) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("signal pack name must be non-empty")
        self._factories[key] = factory

    def has(self, name: str) -> bool:
        return name.strip().lower() in self._factories

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys()))

    def create(self, name: str, **kwargs: Any) -> FeatureAdapter:
        key = name.strip().lower()
        if key not in self._factories:
            raise KeyError(
                f"unknown signal pack {name!r}; registered packs: {list(self.names())}"
            )
        return self._factories[key](**kwargs)


_DEFAULT_REGISTRY = SignalPackRegistry()
_DEFAULT_REGISTRY.register("rco_graph", RcoGraphSignalAdapter)
_DEFAULT_REGISTRY.register("mill_event", MillEventSignalAdapter)
_DEFAULT_REGISTRY.register("document_structure", DocumentStructureSignalAdapter)


def default_signal_pack_registry() -> SignalPackRegistry:
    """return the default registry of built-in reference signal packs."""

    return _DEFAULT_REGISTRY


def list_signal_packs() -> tuple[str, ...]:
    """return the sorted names of all built-in signal packs."""

    return _DEFAULT_REGISTRY.names()


def get_signal_pack(name: str, **kwargs: Any) -> FeatureAdapter:
    """instantiate a built-in signal pack by registered name."""

    return _DEFAULT_REGISTRY.create(name, **kwargs)


__all__ = [
    "DocumentStructureSignalAdapter",
    "MillEventSignalAdapter",
    "RcoGraphSignalAdapter",
    "SignalPackFactory",
    "SignalPackRegistry",
    "default_signal_pack_registry",
    "get_signal_pack",
    "list_signal_packs",
]
