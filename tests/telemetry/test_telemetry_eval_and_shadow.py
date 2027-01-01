"""tests for deterministic telemetry evaluation, additive shadow triage, and hc telemetry eval CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.telemetry.evaluator import (
    BaselineEnvelope,
    TelemetryThresholds,
    evaluate_telemetry,
    evaluate_telemetry_file,
    parse_baseline_routing,
)
from hybrid_classifier.telemetry.schema import (
    TELEMETRY_SCHEMA_VERSION,
    TelemetryRecord,
    TelemetryValidationError,
    parse_telemetry_lines,
)
from hybrid_classifier.telemetry.shadow_triage import (
    SHADOW_FEATURE_ORDER,
    ShadowTelemetryTriager,
)


def _record(
    *,
    band: str = "accept",
    score: float = 0.9,
    latency_ms: float = 12.0,
    error_code: str | None = None,
    schema_version: str = TELEMETRY_SCHEMA_VERSION,
    provider: str = "cpu",
    slice_tags: tuple[str, ...] = ("prod",),
) -> TelemetryRecord:
    return TelemetryRecord(
        timestamp="2026-12-31T16:00:00Z",
        bundle_id="rco-concepts-v1",
        artifact_version="v0001",
        schema_version=schema_version,
        band=band,  # type: ignore[arg-type]
        score=score,
        latency_ms=latency_ms,
        provider=provider,
        input_hash="sha256:abc123",
        error_code=error_code,
        slice_tags=slice_tags,
    )


def _write_jsonl(path: Path, rows: list[dict[str, object] | str]) -> Path:
    lines: list[str] = []
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _export_minimal_shadow_bundle(tmp_path: Path) -> Path:
    artifact_dir = tmp_path / "artifact_v1"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    head = {
        "type": "linear_logistic",
        "dims": 6,
        "labels": ["anomaly"],
        "weights": {"anomaly": [1.5, 1.0, 1.0, 0.5, 2.0, -0.2]},
        "biases": {"anomaly": -0.5},
    }
    profiles = {
        "balanced": {"default_band": {"low": 0.35, "high": 0.65}, "class_bands": {}},
    }
    manifest = {
        "classifier": "telemetry_triage",
        "version": "v0001",
        "task": "binary",
        "encoder": {"type": "hash", "dim": 6},
    }
    (artifact_dir / "head.json").write_text(json.dumps(head), encoding="utf-8")
    (artifact_dir / "profiles.json").write_text(json.dumps(profiles), encoding="utf-8")
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    bundle_dir = tmp_path / "shadow_bundle"
    fixtures = [
        {"features": [0.0, 0.0, 0.0, 1.0, 0.0, 1.0], "operating_profile": "balanced"},
        {"features": [0.5, 0.3, 0.2, 3.0, 0.4, 0.5], "operating_profile": "balanced"},
    ]
    export_standalone_bundle(
        artifact_dir,
        bundle_dir,
        target="cpu",
        license_id="Apache-2.0",
        fixture_inputs=fixtures,
    )
    return bundle_dir


def test_telemetry_record_strict_validation() -> None:
    rec = _record()
    assert rec.to_dict()["band"] == "accept"

    with pytest.raises(TelemetryValidationError):
        _record(score=float("nan"))
    with pytest.raises(TelemetryValidationError):
        _record(score=float("inf"))
    with pytest.raises(TelemetryValidationError):
        _record(score=True)  # type: ignore[arg-type]
    with pytest.raises(TelemetryValidationError):
        _record(latency_ms=-0.1)
    with pytest.raises(TelemetryValidationError):
        _record(band="unknown")
    with pytest.raises(TelemetryValidationError):
        TelemetryRecord.from_dict({"timestamp": "2026-12-31T16:00:00Z"})


def test_parse_baseline_routing_validation() -> None:
    assert parse_baseline_routing("0.7,0.2,0.1") == (0.7, 0.2, 0.1)
    with pytest.raises(TelemetryValidationError):
        parse_baseline_routing("0.7,0.2")
    with pytest.raises(TelemetryValidationError):
        parse_baseline_routing("0.7,0.2,0.5")


def test_deterministic_eval_healthy_and_alerts() -> None:
    baseline = BaselineEnvelope(accept_rate=0.7, gray_rate=0.2, reject_rate=0.1, p95_latency_ms=20.0)
    healthy = (
        [_record(band="accept", latency_ms=10.0) for _ in range(7)]
        + [_record(band="gray", latency_ms=14.0) for _ in range(2)]
        + [_record(band="reject", latency_ms=18.0)]
    )
    res = evaluate_telemetry(
        healthy,
        baseline=baseline,
        thresholds=TelemetryThresholds(max_routing_drift=0.1, max_error_rate=0.05, max_p95_ms=25.0),
    )
    assert res.ok is True
    assert res.alerts == ()
    assert res.routing["accept_rate"] == pytest.approx(0.7)
    assert res.latency_ms["p95"] <= 20.0
    assert set(res.features.keys()) == set(SHADOW_FEATURE_ORDER)

    degraded = [
        _record(band="reject", latency_ms=120.0, error_code="timeout", schema_version="2.0.0")
        for _ in range(10)
    ]
    bad = evaluate_telemetry(
        degraded,
        baseline=baseline,
        thresholds=TelemetryThresholds(
            max_routing_drift=0.1,
            max_error_rate=0.05,
            max_p95_ms=50.0,
            expected_schema_version="1.0.0",
        ),
    )
    assert bad.ok is False
    codes = {a.code for a in bad.alerts}
    assert {"routing_drift", "error_spike", "latency_spike", "schema_mismatch"}.issubset(codes)


def test_corrupt_and_empty_jsonl_fail_closed(tmp_path: Path) -> None:
    good_row = _record().to_dict()
    mixed_file = _write_jsonl(
        tmp_path / "corrupt.jsonl",
        [
            good_row,
            "{not-valid-json",
            json.dumps({**good_row, "score": 0.5}).replace("0.5", "NaN"),
            json.dumps({"timestamp": "2026-12-31T16:00:00Z"}),
        ],
    )
    ev = evaluate_telemetry_file(mixed_file)
    assert ev.ok is False
    assert ev.valid_count == 1
    assert ev.corrupt_count == 3
    assert any(a.code == "corrupt_input" for a in ev.alerts)

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n\n", encoding="utf-8")
    ev_empty = evaluate_telemetry_file(empty_file)
    assert ev_empty.ok is False
    assert any(a.code == "empty_input" for a in ev_empty.alerts)

    records, corrupt = parse_telemetry_lines(["{bad"])
    assert records == []
    assert len(corrupt) == 1


def test_shadow_triage_never_overrides_hard_alerts_and_fails_open(tmp_path: Path) -> None:
    baseline = BaselineEnvelope(accept_rate=0.8, gray_rate=0.1, reject_rate=0.1)
    drifted = [_record(band="reject", error_code="err_500") for _ in range(10)]

    optimistic_shadow = ShadowTelemetryTriager(
        scorer=lambda vec, fmap: {"label": "healthy", "score": 0.99, "band": "accept"}
    )
    ev_drifted = evaluate_telemetry(
        drifted,
        baseline=baseline,
        thresholds=TelemetryThresholds(max_routing_drift=0.1, max_error_rate=0.05),
        shadow_triager=optimistic_shadow,
    )
    assert ev_drifted.ok is False
    assert {a.code for a in ev_drifted.alerts} >= {"routing_drift", "error_spike"}
    assert ev_drifted.shadow_triage is not None
    assert ev_drifted.shadow_triage.shadow_only is True
    assert ev_drifted.shadow_triage.band == "accept"
    assert ev_drifted.shadow_triage.shadow_error is None

    healthy = [_record(band="accept") for _ in range(8)] + [_record(band="gray"), _record(band="reject")]
    pessimistic_shadow = ShadowTelemetryTriager(
        scorer=lambda vec, fmap: {"label": "anomaly", "score": 0.95, "band": "reject"}
    )
    ev_healthy = evaluate_telemetry(
        healthy,
        baseline=baseline,
        thresholds=TelemetryThresholds(max_routing_drift=0.1, max_error_rate=0.05),
        shadow_triager=pessimistic_shadow,
    )
    assert ev_healthy.ok is True
    assert ev_healthy.alerts == ()
    assert ev_healthy.shadow_triage is not None
    assert ev_healthy.shadow_triage.shadow_only is True
    assert ev_healthy.shadow_triage.band == "reject"

    missing_shadow = ShadowTelemetryTriager(bundle_path=tmp_path / "does_not_exist")
    ev_missing = evaluate_telemetry(healthy, baseline=baseline, shadow_triager=missing_shadow)
    assert ev_missing.ok is True
    assert ev_missing.shadow_triage is not None
    assert ev_missing.shadow_triage.shadow_only is True
    assert ev_missing.shadow_triage.shadow_error is not None
    assert "not found" in ev_missing.shadow_triage.shadow_error

    bundle_dir = _export_minimal_shadow_bundle(tmp_path)
    bundle_shadow = ShadowTelemetryTriager(bundle_path=bundle_dir, allow_unsigned=True)
    ev_bundle = evaluate_telemetry(healthy, baseline=baseline, shadow_triager=bundle_shadow)
    assert ev_bundle.ok is True
    assert ev_bundle.shadow_triage is not None
    assert ev_bundle.shadow_triage.shadow_error is None
    assert ev_bundle.shadow_triage.shadow_only is True
    assert ev_bundle.shadow_triage.band in {"accept", "gray", "reject"}
    assert ev_bundle.shadow_triage.artifact_digest is not None

    strict_shadow = ShadowTelemetryTriager(bundle_path=bundle_dir, allow_unsigned=False)
    ev_strict = evaluate_telemetry(healthy, baseline=baseline, shadow_triager=strict_shadow)
    assert ev_strict.ok is True
    assert ev_strict.shadow_triage is not None
    assert ev_strict.shadow_triage.shadow_error is not None


def test_cli_telemetry_eval_md_json_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = (
        [_record(band="accept", latency_ms=10.0).to_dict() for _ in range(7)]
        + [_record(band="gray", latency_ms=15.0).to_dict() for _ in range(2)]
        + [_record(band="reject", latency_ms=20.0).to_dict()]
    )
    jsonl = _write_jsonl(tmp_path / "ok.jsonl", rows)

    rc_md = cli_main(
        [
            "telemetry",
            "eval",
            "--input",
            str(jsonl),
            "--baseline-routing",
            "0.7,0.2,0.1",
            "--max-p95-ms",
            "30",
        ]
    )
    out_md = capsys.readouterr().out
    assert rc_md == 0
    assert "valid_count" in out_md

    rc_json = cli_main(
        [
            "telemetry",
            "eval",
            "--input",
            str(jsonl),
            "--baseline-routing",
            "0.7,0.2,0.1",
            "--shadow-bundle",
            str(tmp_path / "missing_bundle"),
            "--format",
            "json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc_json == 0
    assert payload["ok"] is True
    assert payload["shadow_triage"]["shadow_only"] is True
    assert payload["shadow_triage"]["shadow_error"] is not None

    rc_alert = cli_main(
        [
            "telemetry",
            "eval",
            "--input",
            str(jsonl),
            "--max-p95-ms",
            "5.0",
            "--format",
            "json",
        ]
    )
    alert_payload = json.loads(capsys.readouterr().out)
    assert rc_alert == 1
    assert alert_payload["ok"] is False
    assert any(a["code"] == "latency_spike" for a in alert_payload["alerts"])

    rc_bad = cli_main(
        [
            "telemetry",
            "eval",
            "--input",
            str(jsonl),
            "--baseline-routing",
            "0.5,0.5,0.5",
        ]
    )
    err = json.loads(capsys.readouterr().err)
    assert rc_bad == 2
    assert "error" in err

    with pytest.raises(SystemExit) as exc:
        cli_main(["telemetry", "eval", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "examples:" in help_out
    assert "defaults:" in help_out
    assert "precedence:" in help_out
