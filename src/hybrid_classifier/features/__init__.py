"""pluggable feature adapter, signal provider seam, and built-in signal packs."""

from hybrid_classifier.features.adapter import (
    DictSignalAdapter,
    FeatureAdapter,
    SignalProvider,
    TextFeatureAdapter,
)
from hybrid_classifier.features.packs import (
    DocumentStructureSignalAdapter,
    MillEventSignalAdapter,
    RcoGraphSignalAdapter,
    SignalPackRegistry,
    default_signal_pack_registry,
    get_signal_pack,
    list_signal_packs,
)

__all__ = [
    "DictSignalAdapter",
    "DocumentStructureSignalAdapter",
    "FeatureAdapter",
    "MillEventSignalAdapter",
    "RcoGraphSignalAdapter",
    "SignalPackRegistry",
    "SignalProvider",
    "TextFeatureAdapter",
    "default_signal_pack_registry",
    "get_signal_pack",
    "list_signal_packs",
]
