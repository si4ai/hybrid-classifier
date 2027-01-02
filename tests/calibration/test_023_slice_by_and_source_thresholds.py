"""Tests for #1672: hc eval/search --slice-by, per-source thresholds, and ranking objectives."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from hybrid_classifier.calibration.source_thresholds import (
    apply_per_source_bands,
    fit_per_source_bands,
)
from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.slicing import (
    compute_full_recall_precision,
    compute_roc_auc,
)
from hybrid_classifier.models import Item, OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog


def _write_basic_config(tmp_path: Path, extra_profile_toml: str = '') -> Path:
    cfg_path = tmp_path / "hc.toml"
    lines = [
        "[runtime]",
        f"artifact_dir = {json.dumps(str(tmp_path / 'artifacts'))}",
        f"state_dir = {json.dumps(str(tmp_path / 'state'))}",
        "max_workers = 1",
        "",
        "[classifiers.router]",
        'labels = ["escalate"]',
        'default_profile = "balanced"',
        'active_profiles = ["balanced"]',
        "",
        "[classifiers.router.encoder]",
        'type = "hash_projection"',
        'encoder_id = "hash-v1"',
        "dim = 32",
        "",
        "[classifiers.router.head]",
        'type = "linear_logistic"',
        "",
        "[classifiers.router.profiles.balanced]",
        'preset = "balanced"',
        "low = 0.45",
        "high = 0.55",
        'gray_fallback = "reject"',
    ]
    if extra_profile_toml:
        lines.append(extra_profile_toml)
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def _write_sliced_dataset(path: Path) -> None:
    rows = []
    # Two distinct sources with clean lexical signals.
    for i in range(16):
        rows.append({"id": f"a-pos-{i}", "text": f"alpha urgent escalate error {i}", "labels": ["escalate"], "metadata": {"source": "src_alpha"}})
        rows.append({"id": f"a-neg-{i}", "text": f"alpha routine ok normal {i}", "labels": [], "metadata": {"source": "src_alpha"}})
    for i in range(16):
        rows.append({"id": f"b-pos-{i}", "text": f"beta urgent escalate error {i}", "labels": ["escalate"], "metadata": {"source": "src_beta"}})
        rows.append({"id": f"b-neg-{i}", "text": f"beta routine ok normal {i}", "labels": [], "metadata": {"source": "src_beta"}})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")








def test_per_source_oof_fallback_under_10_positives() -> None:
    prof = OperatingProfile(
        name="precision",
        preset="precision",
        default_band=ThresholdBand(low=0.55, high=0.65),
        source_field="source",
        source_bands={"pinned_src": ThresholdBand(low=0.70, high=0.80, source="config_source")},
        source_oof_fallback_min_positives=10,
    )
    # rich_src has 12 positives (>= 10); sparse_src has 3 positives (< 10).
    scores = []
    gold = []
    sources = []
    for i in range(12):
        scores.append({"escalate": 0.80 + 0.01 * (i % 5)})
        gold.append(["escalate"])
        sources.append("rich_src")
    for i in range(12):
        scores.append({"escalate": 0.15 + 0.01 * (i % 5)})
        gold.append([])
        sources.append("rich_src")
    for i in range(3):
        scores.append({"escalate": 0.72})
        gold.append(["escalate"])
        sources.append("sparse_src")
    for i in range(7):
        scores.append({"escalate": 0.20})
        gold.append([])
        sources.append("sparse_src")

    report = fit_per_source_bands(
        scores=scores,
        gold_labels=gold,
        sources=sources,
        profile=prof,
    )
    by_src = {d.source: d for d in report.diagnostics}
    assert by_src["rich_src"].strategy == "val_source"
    assert by_src["sparse_src"].strategy == "oof_percentile_fallback"
    assert report.bands["sparse_src"].source == "oof_percentile_fallback"
    assert "precision-biased" in report.tradeoff_rationale

    # apply_per_source_bands preserves explicit config_source unless override_config=True
    updated = apply_per_source_bands(prof, report)
    assert updated.source_bands["pinned_src"].source == "config_source"
    assert updated.source_bands["sparse_src"].source == "oof_percentile_fallback"
    assert updated.source_bands["rich_src"].source == "val_source"


def test_roc_auc_and_full_recall_precision_exact() -> None:
    scores = [{"a": 0.9}, {"a": 0.8}, {"a": 0.4}, {"a": 0.1}]
    gold = [["a"], ["a"], [], []]
    assert compute_roc_auc(scores, gold, ["a"]) == pytest.approx(1.0)
    assert compute_full_recall_precision(scores, gold, ["a"]) == pytest.approx(1.0)

    mixed_scores = [{"a": 0.9}, {"a": 0.7}, {"a": 0.5}, {"a": 0.1}]
    mixed_gold = [["a"], [], ["a"], []]
    assert compute_roc_auc(mixed_scores, mixed_gold, ["a"]) == pytest.approx(0.75)
    # min positive score is 0.5 -> 3 items >= 0.5, 2 are positive -> 2/3
    assert compute_full_recall_precision(mixed_scores, mixed_gold, ["a"]) == pytest.approx(2.0 / 3.0, abs=1e-5)
