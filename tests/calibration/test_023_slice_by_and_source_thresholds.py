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


def test_eval_slice_by_markdown_and_json_with_regression_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write_basic_config(tmp_path)
    data = tmp_path / "data.jsonl"
    _write_sliced_dataset(data)

    assert hc_main(["train", "--config", str(cfg), "--classifier", "router", "--input", str(data), "--json"]) == 0
    capsys.readouterr()

    # Baseline sets src_beta impossibly high (1.01 -> clipped? use 0.9999 vs degraded eval or 1.0).
    eval_path = tmp_path / "eval.jsonl"
    eval_rows = [
        {"id": "e1", "text": "alpha urgent escalate error", "labels": ["escalate"], "metadata": {"source": "src_alpha"}},
        {"id": "e2", "text": "alpha routine ok normal", "labels": [], "metadata": {"source": "src_alpha"}},
        {"id": "e3", "text": "beta routine ok normal", "labels": ["escalate"], "metadata": {"source": "src_beta"}},
        {"id": "e4", "text": "beta urgent escalate error", "labels": [], "metadata": {"source": "src_beta"}},
    ]
    eval_path.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({"src_alpha": 0.50, "src_beta": 0.90}), encoding="utf-8")

    # JSON output
    rc = hc_main([
        "eval", "--config", str(cfg), "--classifier", "router",
        "--input", str(eval_path), "--slice-by", "source",
        "--baseline", str(baseline_path), "--json",
    ])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert "slice_breakdown" in out_json
    sb = out_json["slice_breakdown"]["balanced"]
    assert sb["slice_by"] == "source"
    assert "src_beta" in sb["regressed_slices"]
    by_name = {s["slice_value"]: s for s in sb["slices"]}
    assert by_name["src_beta"]["regressed"] is True
    assert by_name["src_beta"]["delta_micro_f1"] < 0

    # Default Markdown output
    rc_md = hc_main([
        "eval", "--config", str(cfg), "--classifier", "router",
        "--input", str(eval_path), "--slice-by", "source",
        "--baseline", str(baseline_path), "--md",
    ])
    assert rc_md == 0
    out_md = capsys.readouterr().out
    assert "Slice breakdown: balanced by source" in out_md
    assert "REGRESSION" in out_md
    assert "Regressions flagged: src_beta" in out_md


def test_search_slice_by_and_ranking_objectives(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _write_basic_config(tmp_path)
    data = tmp_path / "data.jsonl"
    _write_sliced_dataset(data)
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps({"src_alpha": 0.99, "src_beta": 0.10}), encoding="utf-8")

    rc = hc_main([
        "search", "--config", str(cfg), "--classifier", "router",
        "--input", str(data), "--trials", "2", "--workers", "1",
        "--slice-by", "source", "--baseline", str(baseline_path),
        "--objective", "roc_auc", "--json",
    ])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert "slice_breakdown" in report
    assert report["slice_breakdown"]["slice_by"] == "source"
    assert len(report["slice_breakdown"]["slices"]) == 2
    first_metrics = report["trials"][0]["metrics"]
    assert "roc_auc" in first_metrics
    assert "full_recall_precision" in first_metrics
    assert 0.0 <= first_metrics["roc_auc"] <= 1.0
    assert 0.0 <= first_metrics["full_recall_precision"] <= 1.0

    # Also verify full_recall_precision objective in Markdown mode
    rc2 = hc_main([
        "search", "--config", str(cfg), "--classifier", "router",
        "--input", str(data), "--trials", "1", "--workers", "1",
        "--slice-by", "source", "--objective", "full_recall_precision", "--md",
    ])
    assert rc2 == 0
    md_out = capsys.readouterr().out
    assert "Slice breakdown:" in md_out


def test_per_source_thresholds_config_artifact_and_tail_block(tmp_path: Path) -> None:
    extra = '\n'.join([
        'source_field = "source"',
        "source_oof_fallback_min_positives = 10",
        "source_oof_percentile = 0.75",
        "tail_block_max_score = 0.25",
        "",
        "[classifiers.router.profiles.balanced.sources.strict_src]",
        "low = 0.85",
        "high = 0.90",
        "",
        "[classifiers.router.profiles.balanced.sources.lenient_src]",
        "low = 0.10",
        "high = 0.20",
    ])
    cfg_path = _write_basic_config(tmp_path, extra_profile_toml=extra)
    cfg = load_config(cfg_path)
    prof = cfg.classifiers["router"].profiles["balanced"]
    assert prof.source_field == "source"
    assert prof.source_oof_fallback_min_positives == 10
    assert prof.source_oof_percentile == pytest.approx(0.75)
    assert prof.tail_block_max_score == pytest.approx(0.25)
    assert "strict_src" in prof.source_bands
    assert "lenient_src" in prof.source_bands

    # Tail-block overrides even lenient_src when score <= 0.25
    assert prof.classify_score_for("escalate", 0.22, source="lenient_src") == "reject"
    assert prof.classify_score_for("escalate", 0.30, source="lenient_src") == "accept"
    assert prof.classify_score_for("escalate", 0.60, source="strict_src") == "reject"
    assert prof.classify_score_for("escalate", 0.95, source="strict_src") == "accept"

    # Verify ArtifactStore round-trip preserves per-source bands and tail_block_max_score
    catalog = ClassifierCatalog(cfg)
    items = [
        Item(id="1", text="urgent escalate", metadata={"source": "strict_src"}),
        Item(id="2", text="normal ok", metadata={"source": "lenient_src"}),
    ]
    catalog.train("router", items, [["escalate"], []])
    store = ArtifactStore(cfg.runtime.artifact_dir, "router")
    _, _, loaded_profiles = store.load_current()
    lp = loaded_profiles["balanced"]
    assert lp.source_field == "source"
    assert lp.source_bands["strict_src"].high == pytest.approx(0.90)
    assert lp.tail_block_max_score == pytest.approx(0.25)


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
