"""Tests for isolated per-classifier versioned artifacts, promotion, and rollback."""

from __future__ import annotations

from pathlib import Path

from hybrid_classifier.config import BUILTIN_PRESETS
from hybrid_classifier.heads import LinearLogisticHead
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.runtime import ArtifactStore


def _fit_head(label: str) -> LinearLogisticHead:
    head = LinearLogisticHead(epochs=10)
    head.fit([[1.0, 0.0], [0.0, 1.0]], [[label], []], [label])
    return head


def test_artifact_save_promote_load_rollback_and_isolation(tmp_path: Path) -> None:
    store_a = ArtifactStore(tmp_path, "clf_a")
    store_b = ArtifactStore(tmp_path, "clf_b")
    profiles = {
        "recall": OperatingProfile(
            name="recall",
            preset="recall",
            default_band=BUILTIN_PRESETS["recall"].default_band,
        )
    }

    v1 = store_a.save_and_promote(_fit_head("alpha"), profiles)
    assert v1 == "v0001"
    assert store_a.current_version() == "v0001"
    assert store_b.current_version() is None

    v2 = store_a.save_and_promote(_fit_head("beta"), profiles)
    assert v2 == "v0002"
    assert store_a.current_version() == "v0002"

    loaded_ver, loaded_head, loaded_profiles = store_a.load_current()
    assert loaded_ver == "v0002"
    assert loaded_head.labels == ("beta",)
    assert "recall" in loaded_profiles

    rolled = store_a.rollback()
    assert rolled == "v0001"
    assert store_a.current_version() == "v0001"
    _, head_v1, _ = store_a.load_current()
    assert head_v1.labels == ("alpha",)
