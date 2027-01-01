"""Tests for ClassifierCatalog isolation and ClassifierPool concurrent execution."""

from __future__ import annotations

from pathlib import Path

from hybrid_classifier.config import load_config_dict
from hybrid_classifier.models import Item
from hybrid_classifier.runtime import ClassifierCatalog, ClassifierPool, PoolRequest


def _make_catalog(tmp_path: Path) -> ClassifierCatalog:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
                "max_workers": 4,
            },
            "classifiers": {
                "rco_concepts": {
                    "labels": ["layer.api", "layer.ui"],
                    "default_profile": "recall",
                    "active_profiles": ["recall", "balanced", "precision"],
                    "preload": True,
                    "encoder": {"type": "hash_projection", "encoder_id": "shared-v1", "dims": 64},
                },
                "mill_wake": {
                    "labels": ["wake.urgent", "wake.ignore"],
                    "default_profile": "precision",
                    "active_profiles": ["precision", "balanced"],
                    "preload": True,
                    "encoder": {"type": "hash_projection", "encoder_id": "shared-v1", "dims": 64},
                },
            },
        }
    )
    return ClassifierCatalog(cfg)


def test_catalog_trains_and_serves_multiple_classifiers_concurrently(tmp_path: Path) -> None:
    catalog = _make_catalog(tmp_path)
    preloaded = catalog.preload()
    assert set(preloaded) == {"rco_concepts", "mill_wake"}
    assert len(catalog.encoder_cache.loaded_keys()) == 1

    v_rco = catalog.train(
        "rco_concepts",
        [
            Item(id="r1", text="http rest api endpoint json"),
            Item(id="r2", text="button dom modal css view"),
        ],
        [["layer.api"], ["layer.ui"]],
    )
    v_mill = catalog.train(
        "mill_wake",
        [
            Item(id="m1", text="ci failed production alert urgent"),
            Item(id="m2", text="heartbeat status ok routine ping"),
        ],
        [["wake.urgent"], ["wake.ignore"]],
    )
    assert v_rco == "v0001"
    assert v_mill == "v0001"

    infos = {info.name: info for info in catalog.list()}
    assert infos["rco_concepts"].artifact_version == "v0001"
    assert infos["mill_wake"].artifact_version == "v0001"

    reqs = [
        PoolRequest(
            classifier="rco_concepts",
            items=(Item(id="q1", text="rest api json"),),
            profiles=("recall", "balanced", "precision"),
        ),
        PoolRequest(
            classifier="mill_wake",
            items=(Item(id="q2", text="production alert urgent"),),
            profiles=("precision", "balanced"),
        ),
        PoolRequest(
            classifier="rco_concepts",
            items=(Item(id="q3", text="css modal view"),),
            profiles=("recall",),
        ),
    ]
    with ClassifierPool(catalog, max_workers=3) as pool:
        results = pool.run_batch(reqs)

    assert len(results) == 3
    assert set(results[0][0].by_profile.keys()) == {"recall", "balanced", "precision"}
    assert set(results[1][0].by_profile.keys()) == {"precision", "balanced"}
    assert results[0][0].scores["layer.api"] > results[0][0].scores["layer.ui"]
    assert results[1][0].scores["wake.urgent"] > results[1][0].scores["wake.ignore"]

    # Unloading one classifier leaves the shared encoder loaded for the other.
    assert catalog.unload("mill_wake") is True
    assert len(catalog.encoder_cache.loaded_keys()) == 1
