"""pluggable feature adapter and signal provider seam."""

from hybrid_classifier.features.adapter import (
    DictSignalAdapter,
    FeatureAdapter,
    SignalProvider,
    TextFeatureAdapter,
)

__all__ = [
    "DictSignalAdapter",
    "FeatureAdapter",
    "SignalProvider",
    "TextFeatureAdapter",
]
