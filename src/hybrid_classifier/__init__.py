"""hybrid-classifier: pre-LLM hybrid classifier with multi-classifier and multi-profile support."""

from hybrid_classifier.config import CatalogConfig, ClassifierConfig, load_config, load_config_dict
from hybrid_classifier.models import (
    EscalationRecord,
    EvalMetrics,
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    Prediction,
    ProfileDecision,
    ResourceSnapshot,
    ThresholdBand,
)
from hybrid_classifier.monitor import SystemResourceMonitor
from hybrid_classifier.runtime import (
    ArtifactStore,
    ClassifierCatalog,
    ClassifierPool,
    EncoderCache,
    PoolRequest,
    SinglePassScorer,
)

__version__ = "0.1.0"

__all__ = [
    "ArtifactStore",
    "CatalogConfig",
    "ClassifierCatalog",
    "ClassifierConfig",
    "ClassifierPool",
    "EncoderCache",
    "EscalationRecord",
    "EvalMetrics",
    "Item",
    "JudgeRequest",
    "JudgeVerdict",
    "OperatingProfile",
    "PoolRequest",
    "Prediction",
    "ProfileDecision",
    "ResourceSnapshot",
    "SinglePassScorer",
    "SystemResourceMonitor",
    "ThresholdBand",
    "__version__",
    "load_config",
    "load_config_dict",
]
