"""pairwise similarity task recipe (task = 'pairwise', aliases: 'similarity', 'pair')."""

from hybrid_classifier.tasks.pairwise.features import (
    PAIR_SEPARATOR,
    configured_signal_keys,
    cosine_similarity,
    encode_pairs,
    extract_pair,
    pair_interaction_vector,
)
from hybrid_classifier.tasks.pairwise.handle import (
    PAIRWISE_TASK,
    PairwiseHandle,
    PairwiseJudgeContract,
    PairwisePrediction,
    check_pairwise_gold,
    positive_label_of,
)
from hybrid_classifier.tasks.pairwise.head import PAIRWISE_HEAD_TYPE, PairwiseSimilarityHead
from hybrid_classifier.tasks.pairwise.loop import PairwiseLoop
from hybrid_classifier.tasks.pairwise.task import PairwiseTask

__all__ = [
    "PAIRWISE_HEAD_TYPE",
    "PAIRWISE_TASK",
    "PAIR_SEPARATOR",
    "PairwiseHandle",
    "PairwiseJudgeContract",
    "PairwiseLoop",
    "PairwisePrediction",
    "PairwiseSimilarityHead",
    "PairwiseTask",
    "check_pairwise_gold",
    "configured_signal_keys",
    "cosine_similarity",
    "encode_pairs",
    "extract_pair",
    "pair_interaction_vector",
    "positive_label_of",
]
