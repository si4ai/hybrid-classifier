"""bundled hc meta-classifiers, wired in shadow mode only."""

from hybrid_classifier.meta.artifacts import (
    META_CLASSIFIERS,
    BundledMetaModel,
    MetaArtifactError,
    load_bundled_meta,
)
from hybrid_classifier.meta.shadow import (
    SHADOW_LOG_ENV,
    observe_judge_routing,
    observe_label_triage,
    observe_warm_start_search,
    score_meta_features,
    shadow_enabled,
)

__all__ = [
    "META_CLASSIFIERS",
    "BundledMetaModel",
    "MetaArtifactError",
    "SHADOW_LOG_ENV",
    "load_bundled_meta",
    "observe_judge_routing",
    "observe_label_triage",
    "observe_warm_start_search",
    "score_meta_features",
    "shadow_enabled",
]
