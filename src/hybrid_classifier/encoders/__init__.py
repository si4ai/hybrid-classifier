"""encoder adapters and fine-tuning strategies."""

from hybrid_classifier.encoders.finetune import (
    ContrastivePair,
    ContrastiveSetFitStrategy,
    FineTuneConfig,
    FineTunedEncoder,
    FineTuneReport,
    FineTuneStrategy,
    LoraFineTuneStrategy,
    ProjectionFineTuneStrategy,
    RECOMMENDED_CODE_ENCODERS,
    VALID_FINETUNE_STRATEGIES,
    build_contrastive_pairs,
    get_finetune_strategy,
    valid_finetune_strategies,
)
from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.encoders.onnx_sentence import OnnxSentenceEncoder
from hybrid_classifier.encoders.sentence_transformer import SentenceTransformerEncoder

__all__ = [
    "ContrastivePair",
    "ContrastiveSetFitStrategy",
    "FineTuneConfig",
    "FineTunedEncoder",
    "FineTuneReport",
    "FineTuneStrategy",
    "HashProjectionEncoder",
    "LoraFineTuneStrategy",
    "OnnxSentenceEncoder",
    "ProjectionFineTuneStrategy",
    "RECOMMENDED_CODE_ENCODERS",
    "SentenceTransformerEncoder",
    "VALID_FINETUNE_STRATEGIES",
    "build_contrastive_pairs",
    "get_finetune_strategy",
    "valid_finetune_strategies",
]
