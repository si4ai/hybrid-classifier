"""TOML loader and default builder for recipe search spaces."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.search.protocol import (
    DEFAULT_OBJECTIVES,
    ObjectiveSpec,
    SearchSpace,
)


def search_space_from_dict(
    raw: Mapping[str, Any],
    *,
    classifier: str | None = None,
) -> SearchSpace:
    """construct a validated SearchSpace from a parsed TOML or dict table."""

    table = raw.get("search", raw)
    if not isinstance(table, Mapping):
        raise ValueError("search space table must be a mapping")
    cls_name = str(classifier or table.get("classifier", ""))
    encoders = tuple(dict(e) for e in table.get("encoders", ()))
    heads = tuple(dict(h) for h in table.get("heads", ()))
    profiles = tuple(str(p) for p in table.get("profiles", ()))
    raw_hp = table.get("hyperparams", {})
    hyperparams = {str(k): tuple(v) for k, v in dict(raw_hp).items()}
    raw_obj = table.get("objectives", ())
    objectives = (
        tuple(ObjectiveSpec.from_dict(o) for o in raw_obj) if raw_obj else DEFAULT_OBJECTIVES
    )
    rungs = tuple(float(r) for r in table.get("rungs", (0.25, 0.5, 1.0)))
    return SearchSpace(
        classifier=cls_name,
        encoders=encoders,
        heads=heads,
        profiles=profiles,
        hyperparams=hyperparams,
        objectives=objectives,
        rungs=rungs,
        eta=int(table.get("eta", 2)),
        promotion_margin=float(table.get("promotion_margin", 0.0)),
        confidence_level=float(table.get("confidence_level", 0.95)),
        bootstrap_resamples=int(table.get("bootstrap_resamples", 500)),
    )


def load_search_space(path: str | Path, *, classifier: str | None = None) -> SearchSpace:
    """load a SearchSpace from a TOML file."""

    file_path = Path(path)
    with file_path.open("rb") as fh:
        raw = tomllib.load(fh)
    return search_space_from_dict(raw, classifier=classifier)


def default_search_space_for_classifier(cfg: ClassifierConfig) -> SearchSpace:
    """build a reasonable default search space from an existing classifier config."""

    base_enc = {
        "type": cfg.encoder.type,
        "encoder_id": cfg.encoder.encoder_id,
        "model_name": cfg.encoder.model_name,
        "revision": cfg.encoder.revision,
        "device": cfg.encoder.device,
        "dtype": cfg.encoder.dtype,
        "dims": cfg.encoder.dims,
    }
    encoders = (
        base_enc,
        {**base_enc, "dims": max(64, cfg.encoder.dims // 2)},
    )
    heads = (
        {
            "type": "linear_logistic",
            "learning_rate": cfg.head.learning_rate,
            "epochs": cfg.head.epochs,
            "l2": cfg.head.l2,
        },
        {"type": "prototype", "scale": 4.0},
    )
    profiles = tuple(cfg.active_profiles or (cfg.default_profile,))
    return SearchSpace(
        classifier=cfg.name,
        encoders=encoders,
        heads=heads,
        profiles=profiles,
        hyperparams={
            "l2": (0.005, 0.01, 0.05),
            "scale": (3.0, 4.0, 6.0),
        },
    )
