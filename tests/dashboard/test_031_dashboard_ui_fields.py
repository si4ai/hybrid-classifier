"""dashboard UI fields for 0.3.1 backend metadata, precheck stats, and bundle format."""

from __future__ import annotations

import json
from pathlib import Path

from hybrid_classifier.dashboard.loops import build_loops_payload, build_operational_stat_block
from hybrid_classifier.dashboard.view import DASHBOARD_HTML


def _html() -> str:
    return DASHBOARD_HTML


def test_operational_stat_block_passes_backend_precheck_and_bundle_fields() -> None:
    block = build_operational_stat_block(
        "demo",
        catalog_row={
            "encoder_type": "hash_projection",
            "head_type": "linear_logistic",
            "default_profile": "precision",
            "cycle_id": "cycle-7",
            "model_file": "head_linear.json",
            "runtime_hint": "blas_linear",
            "target": "cpu",
            "profiles": [
                {
                    "profile": "precision",
                    "default_band": {"low": 0.2, "high": 0.8},
                    "preferred_error": "false_positive",
                }
            ],
        },
        ledger_entry={
            "cycles": [
                {
                    "cycle": "cycle-7",
                    "precheck": {
                        "caught": 5,
                        "pass_to_hc": 11,
                        "combined": {"micro_f1": 0.91},
                    },
                }
            ]
        },
    )
    assert block["cycle_id"] == "cycle-7"
    assert block["model_backend"] == "linear_logistic"
    assert block["operating_profile"] == "precision"
    assert block["target_perf_range"]["gray_low"] == 0.2
    assert block["precheck"]["caught"] == 5
    assert block["precheck"]["pass_to_hc"] == 11
    assert block["precheck"]["combined"] == {"micro_f1": 0.91}
    assert block["bundle_runtime"]["model_file"] == "head_linear.json"
    assert block["bundle_runtime"]["runtime"] == "blas_linear"
    assert block["bundle_runtime"]["target"] == "cpu"


def test_operational_stat_block_null_fallbacks_are_explicit() -> None:
    block = build_operational_stat_block("empty")
    assert block["cycle_id"] is None
    assert block["model_backend"] is None
    assert block["operating_profile"] == "balanced"
    assert block["target_perf_range"] is None
    assert block["precheck"] is None
    assert block["bundle_runtime"] is None


def test_loops_payload_includes_new_stat_block_fields(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    ledger.write_text(
        json.dumps(
            {
                "schema": "hc-loops-ledger/1",
                "loops": {
                    "demo": {
                        "cycle_id": "cycle-3",
                        "model_backend": "prototype",
                        "operating_profile": "recall",
                        "target_perf_range": {"gray_low": 0.1, "gray_high": 0.4},
                        "precheck": {"caught": 2, "pass_to_hc": 8},
                        "artifact_type": "onnx_classifier",
                        "runtime_hint": "onnxruntime-cpu",
                        "target": "cpu",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    payload = build_loops_payload(
        tmp_path / "state",
        catalog_classifiers=[],
        prediction_snapshot={},
        learning_curves={},
        ledger_path=ledger,
    )
    op = payload["classifiers"][0]["operational_stat_block"]
    assert op["cycle_id"] == "cycle-3"
    assert op["model_backend"] == "prototype"
    assert op["operating_profile"] == "recall"
    assert op["target_perf_range"] == {"gray_low": 0.1, "gray_high": 0.4}
    assert op["precheck"] == {"caught": 2, "pass_to_hc": 8}
    assert op["bundle_runtime"]["model_file"] == "model.onnx"
    assert op["bundle_runtime"]["runtime"] == "onnxruntime-cpu"


def test_dashboard_html_references_new_fields_and_null_fallbacks() -> None:
    html = _html()
    for token in (
        "op.cycle_id",
        "op.model_backend",
        "op.operating_profile",
        "op.target_perf_range",
        "op.precheck",
        "op.bundle_runtime",
        "precheck not recorded",
        "bundle format not recorded",
        "not reported",
        "head_linear.json",
        "model.onnx",
    ):
        assert token in html, token
    assert "function opCardHtml" in html
    assert "function textOrFallback" in html
    assert "function perfRangeText" in html
