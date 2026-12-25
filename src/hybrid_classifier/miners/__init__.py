"""domain miners feeding candidate and hard-negative items into stage 1 curation."""

from __future__ import annotations

from typing import Any

from hybrid_classifier.miners.escalation_log import EscalationLogMiner
from hybrid_classifier.miners.hard_negative import HardNegativeMiner, ScoredSample, load_scored_jsonl
from hybrid_classifier.miners.protocol import (
    MinedItem,
    MinerAdapter,
    MinerRegistry,
    default_miner_registry,
)

default_miner_registry().register(EscalationLogMiner.name, EscalationLogMiner)
default_miner_registry().register(HardNegativeMiner.name, HardNegativeMiner)


def build_miner_from_config(cfg: Any, *, classifier: str | None = None) -> MinerAdapter:
    """instantiate a configured miner from a MinerConfig dataclass."""
    kind = str(cfg.type)
    if kind == EscalationLogMiner.name:
        return EscalationLogMiner(
            cfg.path,
            classifier=classifier,
            only_escalated=bool(cfg.only_escalated),
            require_verdict=bool(cfg.require_verdict),
        )
    if kind == HardNegativeMiner.name:
        return HardNegativeMiner(
            path=cfg.path or None,
            high_confidence_fp_threshold=float(cfg.high_confidence_fp_threshold),
            high_confidence_fn_threshold=float(cfg.high_confidence_fn_threshold),
            boundary_center=float(cfg.boundary_center),
            boundary_margin=float(cfg.boundary_margin),
            include_near_boundary=bool(cfg.include_near_boundary),
        )
    return default_miner_registry().build(kind, path=cfg.path)


__all__ = [
    "EscalationLogMiner",
    "HardNegativeMiner",
    "MinedItem",
    "MinerAdapter",
    "MinerRegistry",
    "ScoredSample",
    "build_miner_from_config",
    "default_miner_registry",
    "load_scored_jsonl",
]
