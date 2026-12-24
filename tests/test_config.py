"""Tests for TOML configuration loading, presets, per-class overrides, and CLI precedence."""

from __future__ import annotations

from pathlib import Path
import pytest

from hybrid_classifier.config import BUILTIN_PRESETS, load_config, load_config_dict


def test_builtin_presets_document_fp_fn_tradeoffs() -> None:
    assert BUILTIN_PRESETS["recall"].preferred_error == "false_positive"
    assert BUILTIN_PRESETS["recall"].gray_fallback == "accept"
    assert BUILTIN_PRESETS["precision"].preferred_error == "false_negative"
    assert BUILTIN_PRESETS["precision"].gray_fallback == "reject"
    assert BUILTIN_PRESETS["balanced"].preferred_error == "equal"
    assert BUILTIN_PRESETS["balanced"].gray_fallback == "undecided"
    for preset in BUILTIN_PRESETS.values():
        assert preset.rationale


def test_load_example_toml_multi_classifier() -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "hybrid-classifier.toml"
    cfg = load_config(example)
    assert set(cfg.classifiers.keys()) == {"rco_concepts", "mill_wake"}

    rco = cfg.classifiers["rco_concepts"]
    assert rco.default_profile == "recall"
    assert rco.active_profiles == ("recall", "balanced", "precision")
    assert rco.profiles["recall"].band_for("parse.codegen").low == 0.20
    assert rco.profiles["recall"].band_for("layer.api").low == 0.30

    mill = cfg.classifiers["mill_wake"]
    assert mill.default_profile == "precision"
    assert mill.profiles["precision"].gray_fallback == "reject"


def test_cli_overrides_take_precedence() -> None:
    data = {
        "classifiers": {
            "demo": {
                "labels": ["a", "b"],
                "default_profile": "recall",
                "active_profiles": ["recall", "precision"],
                "profiles": {
                    "recall": {"preset": "recall", "low": 0.30, "high": 0.55},
                    "precision": {"preset": "precision", "low": 0.60, "high": 0.85},
                },
            }
        }
    }
    cfg = load_config_dict(
        data,
        cli_overrides={
            "classifier": "demo",
            "profile": "recall",
            "threshold_low": 0.15,
            "threshold_high": 0.45,
            "judge_mode": "sync",
        },
    )
    band = cfg.classifiers["demo"].profiles["recall"].default_band
    assert band.low == 0.15
    assert band.high == 0.45
    assert band.source == "cli"
    assert cfg.classifiers["demo"].judge.mode == "sync"


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="at least one label"):
        load_config_dict({"classifiers": {"bad": {"labels": [], "default_profile": "balanced"}}})

    with pytest.raises(ValueError, match="Invalid ThresholdBand"):
        load_config_dict(
            {
                "classifiers": {
                    "bad_band": {
                        "labels": ["x"],
                        "default_profile": "recall",
                        "profiles": {"recall": {"preset": "recall", "low": 0.8, "high": 0.4}},
                    }
                }
            }
        )
