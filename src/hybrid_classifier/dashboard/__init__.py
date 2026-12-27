"""read-only live operations and training dashboard served by hc serve."""

from hybrid_classifier.dashboard.api import DashboardRoutes
from hybrid_classifier.dashboard.loops import (
    build_loops_payload,
    build_operational_stat_block,
    extract_worst_slice,
)
from hybrid_classifier.dashboard.provider import DashboardProvider
from hybrid_classifier.dashboard.stats import (
    DEFAULT_AVG_TOKENS_PER_LLM_CALL,
    ROLLOUT_STAGES,
    PredictionStats,
)

__all__ = [
    "DEFAULT_AVG_TOKENS_PER_LLM_CALL",
    "DashboardProvider",
    "DashboardRoutes",
    "PredictionStats",
    "ROLLOUT_STAGES",
    "build_loops_payload",
    "build_operational_stat_block",
    "extract_worst_slice",
]
