"""unit and HTTP tests for #1678: persistent PredictionStats, token-efficiency, shadow telemetry, worst-slice, and /api/dashboard/loops."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from urllib import error as urlerror
from urllib import request as urlrequest

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config import load_config
from hybrid_classifier.daemon import DaemonRunner, build_server
from hybrid_classifier.dashboard.learning import record_learning_curve
from hybrid_classifier.dashboard.loops import (
    LEDGER_SCHEMA,
    build_operational_stat_block,
    extract_worst_slice,
)
from hybrid_classifier.dashboard.stats import PredictionStats
from hybrid_classifier.runtime import ClassifierCatalog

CONFIG = """
[runtime]
artifact_dir = "{artifacts}"
state_dir = "{state}"

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "precision"
active_profiles = ["precision", "recall", "balanced"]
preload = true

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64

[classifiers.demo.profiles.precision]
preset = "precision"
low = 0.55
high = 0.80

[classifiers.demo.profiles.recall]
preset = "recall"
low = 0.30
high = 0.55

[classifiers.demo.profiles.balanced]
preset = "balanced"
low = 0.40
high = 0.65
"""

TRAIN = [
    {"id": "t1", "text": "http api rest endpoint json", "labels": ["layer.api"]},
    {"id": "t2", "text": "fastapi route controller api", "labels": ["layer.api"]},
    {"id": "t3", "text": "react button dom widget ui", "labels": ["layer.ui"]},
    {"id": "t4", "text": "css modal stylesheet view ui", "labels": ["layer.ui"]},
    {"id": "t5", "text": "http route json handler api", "labels": ["layer.api"]},
    {"id": "t6", "text": "button widget css ui view", "labels": ["layer.ui"]},
    {"id": "t7", "text": "rest json api endpoint handler", "labels": ["layer.api"]},
    {"id": "t8", "text": "dom css widget button view", "labels": ["layer.ui"]},
]

SAMPLE_LEDGER = {
    "schema": LEDGER_SCHEMA,
    "updated_at": "2026-12-26T22:00:00-08:00",
    "hc_version": "0.2.3",
    "primary_metric": "test_micro_f1",
    "stop_rule": "2 consecutive cycles with delta <= 0",
    "loops": {
        "demo": {
            "loop": "demo-repo",
            "status": "shadow",
            "training_status": "paused: awaiting live shadow labels",
            "offline_training": "paused",
            "outcome": "Avoid unnecessary LLM calls on clear API vs UI routing decisions.",
            "best": {
                "cycle": "cycle_2",
                "test_micro_f1": 0.88,
                "champion": "linear_logistic_v2",
            },
            "cycles": [
                {
                    "cycle": "cycle_1",
                    "cycle_no": 1,
                    "at_pt": "2026-12-25 10:00 PT",
                    "hc": "0.2.2",
                    "host": "cpu-box",
                    "profile": "precision",
                    "baseline_micro_f1": 0.72,
                    "test_micro_f1": 0.81,
                    "delta": 0.09,
                    "precision": 0.85,
                    "recall": 0.78,
                    "gray_zone_rate": 0.12,
                    "llm_tokens": 0,
                    "status": "promoted",
                    "promoted": True,
                    "artifact_sha256": "a" * 64,
                    "split_hashes": {"train_sha256": "b" * 64, "test_sha256": "c" * 64},
                },
                {
                    "cycle": "cycle_2",
                    "cycle_no": 2,
                    "at_pt": "2026-12-26 14:00 PT",
                    "hc": "0.2.3",
                    "host": "gpu-box",
                    "profile": "precision",
                    "baseline_micro_f1": 0.81,
                    "test_micro_f1": 0.88,
                    "delta": 0.07,
                    "precision": 0.90,
                    "recall": 0.86,
                    "status_quo_miss_rate": 0.22,
                    "status_quo_false_alarm_rate": 0.18,
                    "gray_zone_rate": 0.08,
                    "llm_tokens": 1200,
                    "status": "shadow_ready",
                    "promoted": True,
                    "candidate_bytes": 49152,
                    "artifact_sha256": "d" * 64,
                    "slices": {
                        "source_a": {"micro_f1": 0.92, "baseline_micro_f1": 0.84, "delta": 0.08},
                        "source_b": {"micro_f1": 0.74, "baseline_micro_f1": 0.79, "delta": -0.05},
                    },
                },
            ],
        },
        "other_clf": {
            "loop": "other-repo",
            "status": "training",
            "training_status": "active: running cycle 3 sweep",
            "offline_training": "active",
            "best": {"cycle": "cycle_2", "test_micro_f1": 0.65},
            "cycles": [
                {
                    "cycle": "cycle_3",
                    "cycle_no": 3,
                    "profile": "recall",
                    "test_micro_f1": 0.65,
                    "baseline_micro_f1": 0.60,
                    "delta": 0.05,
                    "precision": 0.62,
                    "recall": 0.70,
                    "status": "running",
                }
            ],
        },
    },
}


def _fake_pred(item_id: str, *, accepted: tuple[str, ...], gray: bool = False, escalated: bool = False) -> SimpleNamespace:
    decision = SimpleNamespace(
        accepted_labels=accepted,
        gray_labels=("layer.api",) if gray else (),
        escalated=escalated,
        preset="precision",
    )
    return SimpleNamespace(item_id=item_id, by_profile={"precision": decision})


def _get(url: str) -> tuple[int, dict]:
    req = urlrequest.Request(url, method="GET")
    with urlrequest.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read())


def _post(url: str, payload: dict) -> tuple[int, dict]:
    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read())


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
    cfg = tmp_path / "hc.toml"
    cfg.write_text(
        CONFIG.format(
            artifacts=(tmp_path / "artifacts").as_posix(),
            state=(tmp_path / "state").as_posix(),
        ),
        encoding="utf-8",
    )
    rows = tmp_path / "train.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in TRAIN), encoding="utf-8")
    assert cli_main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    ledger_path = tmp_path / "state" / "dashboard" / "ledger.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(SAMPLE_LEDGER, indent=2), encoding="utf-8")
    return cfg, ledger_path


def test_prediction_stats_persists_across_restarts_and_separates_traffic(tmp_path: Path) -> None:
    stats_file = tmp_path / "prediction_stats.json"
    stats = PredictionStats(persist_path=stats_file, avg_tokens_per_llm_call=1000)

    stats.record(
        "demo",
        [
            _fake_pred("i1", accepted=("layer.api",), gray=False, escalated=False),
            _fake_pred("i2", accepted=(), gray=True, escalated=True),
        ],
        stage="active",
        judge_tokens_used=400,
        latency_ms=4.0,
    )
    stats.record(
        "demo",
        [_fake_pred("s1", accepted=("layer.ui",), gray=False, escalated=False)],
        stage="shadow",
        latency_ms=2.0,
    )
    stats.record_shadow_comparison("demo", agreed=True)
    stats.record_shadow_comparison("demo", agreed=False, outcome_winner="classifier")
    stats.record_shadow_comparison("demo", agreed=False, outcome_winner="status_quo", false_negative_escape=True)

    assert stats_file.is_file()

    # Reload from disk to verify persistence across restarts
    reloaded = PredictionStats(persist_path=stats_file)
    snap = reloaded.snapshot()
    assert snap["persisted"] is True
    assert snap["total_predictions"] == 3
    demo = snap["classifiers"]["demo"]
    assert demo["stage"] == "shadow"
    assert demo["traffic"]["live"]["predictions"] == 2
    assert demo["traffic"]["live"]["llm_calls_avoided"] == 1
    assert demo["traffic"]["live"]["tokens_saved"] == 1000
    assert demo["traffic"]["live"]["judge_tokens_used"] == 400
    assert demo["traffic"]["live"]["net_tokens_saved"] == 600
    assert demo["traffic"]["shadow"]["predictions"] == 1
    assert demo["traffic"]["shadow"]["llm_calls_avoided"] == 1

    te = demo["token_efficiency"]
    assert te["llm_calls_avoided"] == 2
    assert te["tokens_saved"] == 2000
    assert te["judge_tokens_used"] == 400
    assert te["net_tokens_saved"] == 1600

    sh = demo["shadow_telemetry"]
    assert sh["comparisons"] == 3
    assert sh["agreements"] == 1
    assert sh["disagreement_count"] == 2
    assert sh["agreement_rate"] == round(1 / 3, 4)
    assert sh["disagreement_win_rate"] == 0.5
    assert sh["disagreement_loss_rate"] == 0.5
    assert sh["false_negative_escapes"] == 1
    assert sh["false_negative_escape_rate"] == round(1 / 3, 4)


def test_worst_slice_guardrail_surfaces_single_slice_regression() -> None:
    ws = extract_worst_slice(SAMPLE_LEDGER["loops"]["demo"])
    assert ws["pooled_f1"] == 0.88
    assert ws["slice_key"] == "source_b"
    assert ws["worst_slice_f1"] == 0.74
    assert ws["worst_slice_delta"] == -0.05
    assert ws["regressed"] is True

    op = build_operational_stat_block("demo", ledger_entry=SAMPLE_LEDGER["loops"]["demo"])
    assert op["trust_health"]["drift_badge"] == "degraded"
    assert op["operational_errors"]["miss_rate"] == 0.14
    assert op["operational_errors"]["false_alarm_rate"] == 0.1
    assert op["operational_errors"]["miss_rate_delta"] == -0.08
    assert op["operational_errors"]["false_alarm_rate_delta"] == -0.08


def test_http_dashboard_loops_token_efficiency_and_persistence(tmp_path: Path) -> None:
    cfg, ledger_path = _setup_workspace(tmp_path)
    record_learning_curve(
        tmp_path / "state",
        classifier="demo",
        points=[
            {"fraction": 0.5, "n_train": 4, "micro_f1": 0.75},
            {"fraction": 1.0, "n_train": 8, "micro_f1": 0.88},
        ],
    )

    # First daemon lifecycle: serve live + shadow predictions
    catalog1 = ClassifierCatalog(load_config(cfg))
    runner1 = DaemonRunner(
        build_server(catalog1, port=0, ledger_path=ledger_path, avg_tokens_per_llm_call=1200)
    ).start()
    try:
        st, _ = _post(
            runner1.url + "/classify",
            {
                "classifier_id": "demo",
                "items": [{"id": "live-1", "text": "http api rest endpoint json"}],
                "stage": "active",
            },
        )
        assert st == 200
        st, _ = _post(
            runner1.url + "/classify",
            {
                "classifier_id": "demo",
                "items": [
                    {"id": "sh-1", "text": "http api rest endpoint json"},
                    {"id": "sh-2", "text": "react button dom widget ui"},
                ],
                "shadow": True,
                "status_quo_labels": [["layer.api"], ["layer.api"]],
                "outcome_labels": [["layer.api"], ["layer.ui"]],
            },
        )
        assert st == 200
    finally:
        runner1.stop()

    # Second daemon lifecycle: verify PredictionStats persisted across restart
    catalog2 = ClassifierCatalog(load_config(cfg))
    runner2 = DaemonRunner(
        build_server(catalog2, port=0, ledger_path=ledger_path, avg_tokens_per_llm_call=1200)
    ).start()
    try:
        status, loops = _get(runner2.url + "/api/dashboard/loops")
        assert status == 200
        assert loops["schema"] == LEDGER_SCHEMA
        assert loops["ledger_found"] is True
        assert loops["summary"]["total_classifiers"] == 2
        demo_loop = next(c for c in loops["classifiers"] if c["classifier"] == "demo")
        op = demo_loop["operational_stat_block"]
        assert op["state"] == "shadow"
        assert op["training_status"]["mode"] == "paused"
        assert "awaiting live shadow labels" in op["training_status"]["reason"]
        assert op["error_stance"]["target"] == "precision_biased"
        assert op["worst_slice"]["slice_key"] == "source_b"
        assert op["worst_slice"]["worst_slice_delta"] == -0.05
        assert op["worst_slice"]["regressed"] is True
        assert op["token_and_runtime"]["llm_calls_avoided"] > 0
        assert op["token_and_runtime"]["tokens_saved"] == op["token_and_runtime"]["llm_calls_avoided"] * 1200
        assert op["trust_health"]["live_volume"] == 1
        assert op["trust_health"]["shadow_volume"] == 2

        ml = demo_loop["ml_details"]
        assert ml["current_cycle"] == "cycle_2"
        assert ml["cycle_count"] == 2
        assert ml["artifact_hashes"]["cycle_2"] == "d" * 64
        assert ml["split_hashes"]["cycle_1.train_sha256"] == "b" * 64
        assert ml["learning_curve"] is not None

        # Filter by classifier
        status, filtered = _get(runner2.url + "/api/dashboard/loops?classifier=other_clf")
        assert status == 200
        assert [c["classifier"] for c in filtered["classifiers"]] == ["other_clf"]
        assert filtered["classifiers"][0]["operational_stat_block"]["training_status"]["mode"] == "active"
        assert filtered["classifiers"][0]["ml_details"]["active_wave"] == "cycle_3"

        # Dedicated token-efficiency endpoint
        status, te_payload = _get(runner2.url + "/api/dashboard/token-efficiency?classifier=demo")
        assert status == 200
        assert te_payload["persisted"] is True
        assert te_payload["totals"]["llm_calls_avoided"] > 0
        assert len(te_payload["classifiers"]) == 1
        assert te_payload["classifiers"][0]["traffic"]["live"]["predictions"] == 1
        assert te_payload["classifiers"][0]["traffic"]["shadow"]["predictions"] == 2
        assert te_payload["classifiers"][0]["shadow_telemetry"]["comparisons"] == 2

        # Summary endpoint also exposes top-level operational stat block fields per classifier
        status, summary = _get(runner2.url + "/api/dashboard/summary")
        assert status == 200
        assert summary["predictions"]["total_predictions"] == 3
        demo_sum = next(c for c in summary["classifiers"] if c["classifier"] == "demo")
        for key in (
            "state",
            "training_status",
            "outcome",
            "error_stance",
            "operational_errors",
            "worst_slice",
            "token_and_runtime",
            "trust_health",
            "operational_stat_block",
        ):
            assert key in demo_sum

        # Read-only guarantee
        for path in ("/api/dashboard/loops", "/api/dashboard/token-efficiency"):
            req = urlrequest.Request(runner2.url + path, data=b"{}", method="POST")
            with pytest.raises(urlerror.HTTPError) as exc:
                urlrequest.urlopen(req, timeout=10)
            assert exc.value.code == 404
    finally:
        runner2.stop()
