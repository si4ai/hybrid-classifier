"""domain miners feeding candidate and hard-negative items into stage 1 curation."""

from __future__ import annotations

import warnings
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


def require_miner_source(kind: str, paths: Any, *, missing_ok: bool = False) -> None:
    """fail clearly when an explicitly named miner source file or directory is missing.

    a configured miner path, or a CLI --miner-log path, names a source the caller
    expects to mine; a missing source is an error rather than a silent zero-row mine.
    library callers that construct a miner directly keep the lenient behavior.
    with missing_ok=True a missing path is a warning instead: a configured miner log
    that a fresh workspace has not written yet mines 0 rows rather than failing the run.
    """
    if paths is None or (isinstance(paths, (str, Path)) and str(paths) == ""):
        raise ValueError(f"miner {kind!r} requires a path")
    raw = [paths] if isinstance(paths, (str, Path)) else list(paths)
    for item in raw:
        p = Path(item)
        if not p.exists():
            if missing_ok:
                warnings.warn(
                    f"miner {kind!r} path does not exist yet: {p}; mining 0 rows from it",
                    stacklevel=2,
                )
                continue
            raise ValueError(f"miner {kind!r} path does not exist: {p}")


def build_miner_from_config(cfg: Any, *, classifier: str | None = None) -> MinerAdapter:
    """instantiate a configured miner from a MinerConfig dataclass."""
    kind = str(cfg.type)
    # a configured miner file may not exist yet on a fresh workspace; mine 0 rows then.
    require_miner_source(kind, cfg.path, missing_ok=True)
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
