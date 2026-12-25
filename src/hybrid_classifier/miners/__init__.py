"""domain miners feeding candidate and hard-negative items into stage 1 curation."""

from __future__ import annotations

from pathlib import Path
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


def require_miner_source(kind: str, paths: Any) -> None:
    """fail clearly when an explicitly named miner source file or directory is missing.

    a configured miner path, or a CLI --miner-log path, names a source the caller
    expects to mine; a missing source is an error rather than a silent zero-row mine.
    library callers that construct a miner directly keep the lenient behavior.
    """
    if paths is None or (isinstance(paths, (str, Path)) and str(paths) == ""):
        raise ValueError(f"miner {kind!r} requires a path")
    raw = [paths] if isinstance(paths, (str, Path)) else list(paths)
    for item in raw:
        p = Path(item)
        if not p.exists():
            raise ValueError(f"miner {kind!r} path does not exist: {p}")


def build_miner_from_config(cfg: Any, *, classifier: str | None = None) -> MinerAdapter:
    """instantiate a configured miner from a MinerConfig dataclass."""
    kind = str(cfg.type)
    require_miner_source(kind, cfg.path)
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
    "require_miner_source",
]
