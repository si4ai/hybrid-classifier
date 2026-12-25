"""parallel recipe search and experimentation engine."""

from hybrid_classifier.search.collate import collate_search_bundles
from hybrid_classifier.search.halving import SuccessiveHalvingStrategy
from hybrid_classifier.search.monte_carlo import MonteCarloStrategy
from hybrid_classifier.search.protocol import (
    DEFAULT_OBJECTIVES,
    ConfidenceInterval,
    ObjectiveSpec,
    ParetoPoint,
    PromotionDecision,
    SearchReport,
    SearchSpace,
    SearchStrategy,
    SearchStrategyRegistry,
    TrialResult,
    TrialSpec,
    config_fingerprint,
    default_search_registry,
    get_search_strategy,
)
from hybrid_classifier.search.runner import (
    ClassifierTrialEvaluator,
    ParallelSearchRunner,
    TrialEvaluator,
)
from hybrid_classifier.search.space_loader import (
    default_search_space_for_classifier,
    load_search_space,
    search_space_from_dict,
)
from hybrid_classifier.search.stats import (
    bootstrap_ci,
    evaluate_promotion,
    paired_delta_ci,
    select_pareto_frontier,
)

__all__ = [
    "ClassifierTrialEvaluator",
    "ConfidenceInterval",
    "DEFAULT_OBJECTIVES",
    "MonteCarloStrategy",
    "ObjectiveSpec",
    "ParallelSearchRunner",
    "ParetoPoint",
    "PromotionDecision",
    "SearchReport",
    "SearchSpace",
    "SearchStrategy",
    "SearchStrategyRegistry",
    "SuccessiveHalvingStrategy",
    "TrialEvaluator",
    "TrialResult",
    "TrialSpec",
    "bootstrap_ci",
    "collate_search_bundles",
    "config_fingerprint",
    "default_search_registry",
    "default_search_space_for_classifier",
    "evaluate_promotion",
    "get_search_strategy",
    "load_search_space",
    "paired_delta_ci",
    "search_space_from_dict",
    "select_pareto_frontier",
]
