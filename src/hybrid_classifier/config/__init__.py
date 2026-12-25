"""Configuration package."""

from hybrid_classifier.config.loader import load_config, load_config_dict
from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetDefinition
from hybrid_classifier.config.schema import (
    CatalogConfig,
    ClassifierConfig,
    MinerConfig,
    EncoderCacheConfig,
    EncoderConfig,
    HeadConfig,
    JudgeConfig,
    RuntimeConfig,
)

__all__ = [
    "BUILTIN_PRESETS",
    "CatalogConfig",
    "ClassifierConfig",
    "MinerConfig",
    "EncoderCacheConfig",
    "EncoderConfig",
    "HeadConfig",
    "JudgeConfig",
    "PresetDefinition",
    "RuntimeConfig",
    "load_config",
    "load_config_dict",
]
