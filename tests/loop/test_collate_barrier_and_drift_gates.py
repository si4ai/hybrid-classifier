"""tests for the collate barrier and deterministic drift floor gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hybrid_classifier.loop.collate_barrier import (
    CollateBarrier,
    CollateBarrierConfig,
    resolve_band,
)
from hybrid_classifier.loop.drift_gates import (
    DriftGateConfig,
    RoutingEnvelope,
    SliceGateSpec,
    evaluate_drift_gates,
)
from hybrid_classifier.loop.manifests import (
    MANIFEST_SCHEMA_VERSION,
    ArtifactFileRef,
    LineageEnvelope,
    ProbabilityArtifactSet,
    ShardManifest,
    WaveManifest,
)
from hybrid_classifier.models import ThresholdBand

SRC = Path(__file__).resolve().parents[2] / "src"


def _rows(n: int = 60, *, slice_cycle: tuple[str, ...] = ()) -> list[dict]:
    rows = []
    for i in range(n):
        positive = i % 2 == 0
        # positives score high, negatives low, with a little spread
        score = 0.55 + 0.4 * ((i % 5) / 5.0) if positive else 0.05 + 0.4 * ((i % 5) / 5.0)
        row = {"score": round(min(0.99, score), 4), "label": 1 if positive else 0}
        if slice_cycle:
            row["slice"] = slice_cycle[i % len(slice_cycle)]
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def _lineage(wave_id: str, producer: str, run_id: str, parent: str | None = None) -> LineageEnvelope:
    return LineageEnvelope(
        run_id=run_id,
        artifact_version="v0001",
        schema_version=MANIFEST_SCHEMA_VERSION,
        producer_loop=producer,
        wave_id=wave_id,
        parent_run_id=parent,
    )


def _wave(
    root: Path,
    *,
    n_shards: int = 2,
    statuses: dict[str, str] | None = None,
    missing: tuple[str, ...] = (),
    corrupt: tuple[str, ...] = (),
    zero_coverage: tuple[str, ...] = (),
    shadow_only: bool = False,
    slices: tuple[str, ...] = (),
    wave_id: str = "wave-c1",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    val = root / "frozen" / "val.jsonl"
    test = root / "frozen" / "test.jsonl"
    _write_jsonl(val, _rows(60, slice_cycle=slices))
    _write_jsonl(test, _rows(40, slice_cycle=slices))
    expected = tuple(f"shard-{i:03d}" for i in range(n_shards))
    shards: dict[str, ShardManifest] = {}
    for i, shard_id in enumerate(expected):
        if shard_id in missing:
            continue
        prob = root / "shards" / shard_id / "val.jsonl"
        _write_jsonl(prob, _rows(20))
        ref = ArtifactFileRef.from_file(prob, root=root)
        if shard_id in corrupt:
            prob.write_text(prob.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        shards[shard_id] = ShardManifest(
            wave_id=wave_id,
            shard_id=shard_id,
            classifier="demo",
            task_type="binary",
            status=(statuses or {}).get(shard_id, "completed"),  # type: ignore[arg-type]
            lineage=_lineage(wave_id, "binary", f"run-{i}", parent="coord-1"),
            n_samples=0 if shard_id in zero_coverage else 20,
            label_coverage=0.0 if shard_id in zero_coverage else 1.0,
            metrics={"micro_f1": 0.7 + 0.05 * i},
            prob_files=ProbabilityArtifactSet(val=ref),
        )
    wave = WaveManifest(
        wave_id=wave_id,
        classifier="demo",
        task_type="binary",
        n_shards=n_shards,
        expected_shard_ids=expected,
        lineage=_lineage(wave_id, "wave_coordinator", "coord-1"),
        frozen_val_ref=ArtifactFileRef.from_file(val, root=root),
        frozen_test_ref=ArtifactFileRef.from_file(test, root=root),
        shadow_only=shadow_only,
        shards=shards,
    )
    return wave.save(root / "wave_manifest.json")


def test_quorum_passes_when_all_shards_present(tmp_path: Path) -> None:
    path = _wave(tmp_path / "w")
    summary = CollateBarrier().run(path)
    assert summary.quorum_passed
    assert summary.admitted_shards == ["shard-000", "shard-001"]
    assert summary.missing_shards == []
    assert summary.winner_shard_id == "shard-001"
    assert summary.verdict == "promote"


def test_missing_shard_fails_under_strict_quorum(tmp_path: Path) -> None:
    path = _wave(tmp_path / "w", n_shards=3, missing=("shard-002",))
    strict = CollateBarrier(CollateBarrierConfig(strict_quorum=True)).run(path)
    assert not strict.quorum_passed
    assert strict.missing_shards == ["shard-002"]
    assert strict.verdict == "rejected"
    assert any("missing shards" in r for r in strict.reasons)

    wave = WaveManifest.load(path)
    wave.quorum_min_shards = 2
    wave.save(path)
    loose = CollateBarrier(CollateBarrierConfig(strict_quorum=False)).run(path)
    assert loose.quorum_passed
    assert loose.missing_shards == ["shard-002"]


def test_corrupt_digest_and_zero_coverage_shards_are_quarantined(tmp_path: Path) -> None:
    path = _wave(
        tmp_path / "w",
        n_shards=3,
        corrupt=("shard-001",),
        zero_coverage=("shard-002",),
    )
    summary = CollateBarrier().run(path)
    assert summary.admitted_shards == ["shard-000"]
    assert "sha256 mismatch" in summary.quarantined_shards["shard-001"]
    assert "zero label coverage" in summary.quarantined_shards["shard-002"]
    assert not summary.quorum_passed
    assert summary.verdict == "rejected"


def test_failed_shard_is_quarantined(tmp_path: Path) -> None:
    path = _wave(tmp_path / "w", statuses={"shard-001": "failed"})
    summary = CollateBarrier().run(path)
    assert summary.quarantined_shards["shard-001"] == "status failed"


def test_shadow_only_and_paused_for_debug_verdicts(tmp_path: Path) -> None:
    shadow = CollateBarrier(CollateBarrierConfig(shadow_only=True)).run(_wave(tmp_path / "s"))
    assert shadow.verdict == "shadow_only"
    wave_shadow = CollateBarrier().run(_wave(tmp_path / "ws", shadow_only=True))
    assert wave_shadow.verdict == "shadow_only"
    paused = CollateBarrier().run(
        _wave(tmp_path / "p", statuses={"shard-000": "paused_for_debug"})
    )
    assert paused.verdict == "paused_for_debug"
    assert "shard-000" in paused.admitted_shards


@pytest.mark.parametrize("method", ["none", "temperature", "platt"])
def test_recalibration_fits_on_frozen_validation_only(tmp_path: Path, method: str, monkeypatch) -> None:
    from hybrid_classifier.calibration.bands import BandCalibrator
    from hybrid_classifier.calibration.strategies import PlattCalibrator
    from hybrid_classifier.calibration.temperature import TemperatureCalibrator

    root = tmp_path / "w"
    path = _wave(root)
    val_rows = [json.loads(line) for line in (root / "frozen" / "val.jsonl").read_text().splitlines()]
    test_rows = [json.loads(line) for line in (root / "frozen" / "test.jsonl").read_text().splitlines()]
    fit_sizes: list[int] = []

    for cls in (BandCalibrator, PlattCalibrator, TemperatureCalibrator):
        original = cls.fit if hasattr(cls, "fit") else None
        if cls is BandCalibrator:
            original = cls.calibrate_band

            def band_spy(self, scores, gold_labels, profile, *a, _orig=original, **kw):
                fit_sizes.append(len(scores))
                return _orig(self, scores, gold_labels, profile, *a, **kw)

            monkeypatch.setattr(cls, "calibrate_band", band_spy)
        else:
            def fit_spy(self, scores, gold_labels, _orig=original):
                fit_sizes.append(len(scores))
                return _orig(self, scores, gold_labels)

            monkeypatch.setattr(cls, "fit", fit_spy)

    summary = CollateBarrier(CollateBarrierConfig(calibration_method=method)).run(path)
    assert summary.calibration_method == method
    assert set(summary.recalibrated_profiles) == {"recall", "balanced", "precision"}
    for profile in summary.recalibrated_profiles.values():
        assert profile["fit_split"] == "frozen_val"
        assert profile["fit_rows"] == len(val_rows)
        assert 0.0 <= profile["low"] <= profile["high"] <= 1.0
    assert fit_sizes and all(size == len(val_rows) for size in fit_sizes)
    assert len(test_rows) != len(val_rows)
    assert set(summary.test_metrics) == {"micro_f1", "precision", "recall"}
    assert summary.fit_split == "frozen_val"

    with pytest.raises(ValueError):
        CollateBarrierConfig(calibration_method="isotonic")  # type: ignore[arg-type]


def test_reload_diff_zero_pass_and_mismatch_fail(tmp_path: Path) -> None:
    root = tmp_path / "w"
    path = _wave(root)
    val = root / "frozen" / "val.jsonl"
    reload_path = root / "reload_scores.jsonl"
    reload_path.write_text(val.read_text(encoding="utf-8"), encoding="utf-8")
    ok = CollateBarrier(CollateBarrierConfig(require_reload_zero=True)).run(path)
    assert ok.reload_diff == 0.0
    assert ok.verdict == "promote"

    rows = [json.loads(line) for line in val.read_text(encoding="utf-8").splitlines()]
    rows[0]["score"] = round(rows[0]["score"] + 0.01, 4)
    _write_jsonl(reload_path, rows)
    bad = CollateBarrier(CollateBarrierConfig(require_reload_zero=True)).run(path)
    assert bad.reload_diff is not None and bad.reload_diff > 0.0
    assert bad.verdict == "rejected"

    reload_path.unlink()
    missing = CollateBarrier(CollateBarrierConfig(require_reload_zero=True)).run(path)
    assert missing.verdict == "rejected"


def _wave_obj(tmp_path: Path):
    return WaveManifest.load(_wave(tmp_path / "lw"))


def test_drift_holdout_floor_and_step_delta(tmp_path: Path) -> None:
    wave = _wave_obj(tmp_path)
    low = evaluate_drift_gates(
        DriftGateConfig(min_holdout_metric=0.8), holdout_metrics={"micro_f1": 0.7}, wave=wave
    )
    assert not low.passed and "holdout_floor" in low.failed_checks()
    high = evaluate_drift_gates(
        DriftGateConfig(min_holdout_metric=0.6), holdout_metrics={"micro_f1": 0.7}, wave=wave
    )
    assert high.passed
    absent = evaluate_drift_gates(DriftGateConfig(min_holdout_metric=0.6), wave=wave)
    assert "holdout_floor" in absent.failed_checks()

    jump = evaluate_drift_gates(
        DriftGateConfig(max_step_delta=0.1), history=[0.5, 0.52, 0.9, 0.91], wave=wave
    )
    assert "max_step_delta" in jump.failed_checks()
    smooth = evaluate_drift_gates(
        DriftGateConfig(max_step_delta=0.1), history=[0.5, 0.52, 0.55, 0.57], wave=wave
    )
    assert smooth.passed


def test_drift_flip_flop_sign_oscillation(tmp_path: Path) -> None:
    cfg = DriftGateConfig()
    up_down_up = evaluate_drift_gates(cfg, history=[0.5, 0.6, 0.55, 0.65])
    assert "flip_flop" in up_down_up.failed_checks()
    down_up_down = evaluate_drift_gates(cfg, history=[0.6, 0.5, 0.55, 0.45])
    assert "flip_flop" in down_up_down.failed_checks()
    steady = evaluate_drift_gates(cfg, history=[0.5, 0.55, 0.6, 0.62], wave=_wave_obj(tmp_path))
    assert steady.passed


def test_drift_routing_envelope_violation(tmp_path: Path) -> None:
    env = RoutingEnvelope(gray=(0.0, 0.3))
    bad = evaluate_drift_gates(
        DriftGateConfig(routing_envelope=env),
        routing_rates={"accept": 0.4, "gray": 0.5, "reject": 0.1},
    )
    assert "routing_envelope" in bad.failed_checks()
    ok = evaluate_drift_gates(
        DriftGateConfig(routing_envelope=env),
        routing_rates={"accept": 0.6, "gray": 0.2, "reject": 0.2},
        wave=_wave_obj(tmp_path),
    )
    assert ok.passed
    missing = evaluate_drift_gates(DriftGateConfig(routing_envelope=env))
    assert "routing_envelope" in missing.failed_checks()


def test_drift_slice_gates_gold_vs_llm_judge_and_missing_slice(tmp_path: Path) -> None:
    gates = (SliceGateSpec.parse("gold:micro_f1:0.0"), SliceGateSpec.parse("llm_judge:micro_f1:-0.02"))
    cfg = DriftGateConfig(slice_gates=gates)
    baseline = {"gold": {"micro_f1": 0.80}, "llm_judge": {"micro_f1": 0.70}}
    ok = evaluate_drift_gates(
        cfg,
        slice_metrics={"gold": {"micro_f1": 0.81}, "llm_judge": {"micro_f1": 0.69}},
        baseline_slice_metrics=baseline,
        wave=_wave_obj(tmp_path),
    )
    assert ok.passed
    regress = evaluate_drift_gates(
        cfg,
        slice_metrics={"gold": {"micro_f1": 0.75}, "llm_judge": {"micro_f1": 0.69}},
        baseline_slice_metrics=baseline,
    )
    assert "slice_gate:gold" in regress.failed_checks()
    missing = evaluate_drift_gates(
        cfg,
        slice_metrics={"gold": {"micro_f1": 0.81}},
        baseline_slice_metrics=baseline,
    )
    check = next(c for c in missing.checks if c.name == "slice_gate:llm_judge")
    assert check.status == "fail" and "missing_slice" in check.reason
    with pytest.raises(ValueError):
        SliceGateSpec.parse("gold:micro_f1")


def test_drift_lineage_join_mismatch(tmp_path: Path) -> None:
    wave = _wave_obj(tmp_path)
    assert evaluate_drift_gates(DriftGateConfig(), wave=wave).passed
    shard = wave.shards["shard-000"]
    shard.lineage = LineageEnvelope(
        run_id="run-x",
        artifact_version="v0001",
        schema_version="other-schema/9",
        producer_loop="binary",
        wave_id=wave.wave_id,
        parent_run_id="coord-1",
    )
    report = evaluate_drift_gates(DriftGateConfig(), wave=wave)
    check = next(c for c in report.checks if c.name == "lineage_join")
    assert check.status == "fail" and "schema_version mismatch" in check.reason
    absent = evaluate_drift_gates(DriftGateConfig(), wave=None)
    check = next(c for c in absent.checks if c.name == "lineage_join")
    assert check.status == "fail" and "missing_lineage" in check.reason


def test_source_vs_class_precedence_modes() -> None:
    source = ThresholdBand(low=0.3, high=0.5)
    klass = ThresholdBand(low=0.5, high=0.7)
    default = ThresholdBand(low=0.4, high=0.6)
    kw = {"source_band": source, "class_band": klass, "default_band": default}
    assert resolve_band(**kw) is source
    assert resolve_band(**kw, precedence="class_overrides_source") is klass
    assert resolve_band(**kw, precedence="most_conservative") is klass
    assert CollateBarrierConfig().source_vs_class_precedence == "source_overrides_class"


def _cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_cli_collate_wave_manifest_json_out_and_slice_gate(tmp_path: Path) -> None:
    root = tmp_path / "w"
    path = _wave(root, slices=("gold", "llm_judge"))
    out = tmp_path / "summary.json"
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps({"gold": {"micro_f1": 0.0}, "llm_judge": {"micro_f1": 0.0}}), encoding="utf-8"
    )
    proc = _cli(
        "collate",
        "--wave-manifest", str(path),
        "--json-out", str(out),
        "--slice-gate", "gold:micro_f1:0.0",
        "--slice-gate", "llm_judge:micro_f1:-0.02",
        "--baseline-slices", str(baseline),
        "--strict-quorum",
        "--format", "json",
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["wave_id"] == "wave-c1"
    assert summary["quorum_passed"] is True
    assert summary["verdict"] == "promote"
    names = {c["name"] for c in summary["drift_gate_report"]["checks"]}
    assert {"slice_gate:gold", "slice_gate:llm_judge"} <= names

    shadow = _cli("collate", "--wave-manifest", str(path), "--shadow-only", "--format", "json")
    assert shadow.returncode == 0, shadow.stderr
    assert json.loads(shadow.stdout)["verdict"] == "shadow_only"

    help_proc = _cli("collate", "--help")
    assert help_proc.returncode == 0
    for flag in ("--wave-manifest", "--shadow-only", "--strict-quorum", "--no-strict-quorum", "--require-reload-zero", "--json-out", "--slice-gate"):
        assert flag in help_proc.stdout

    legacy = _cli("collate")
    assert legacy.returncode == 2


@pytest.mark.parametrize("excluded", ["failed", "quarantined", "corrupt"])
@pytest.mark.parametrize("bad_lineage", ["mismatch", "incomplete"])
def test_lineage_checks_only_admitted_shards(
    tmp_path: Path, excluded: str, bad_lineage: str
) -> None:
    from dataclasses import replace

    path = _wave(
        tmp_path / "w",
        n_shards=3,
        statuses={} if excluded == "corrupt" else {"shard-002": excluded},
        corrupt=("shard-002",) if excluded == "corrupt" else (),
    )
    wave = WaveManifest.load(path)
    wave.quorum_min_shards = 2
    good = wave.shards["shard-002"].lineage
    wave.shards["shard-002"].lineage = replace(
        good, artifact_version="v9999" if bad_lineage == "mismatch" else None
    )
    wave.save(path)
    barrier = CollateBarrier(CollateBarrierConfig(strict_quorum=False))

    summary = barrier.run(path)
    assert summary.quorum_passed
    assert summary.admitted_shards == ["shard-000", "shard-001"]
    assert "shard-002" in summary.quarantined_shards
    check = next(c for c in summary.drift_gate_report["checks"] if c["name"] == "lineage_join")
    assert check["status"] == "pass"
    assert summary.verdict == "promote"

    # standalone evaluation keeps checking every shard unless given admitted ids
    wave = WaveManifest.load(path)
    assert "lineage_join" in evaluate_drift_gates(DriftGateConfig(), wave=wave).failed_checks()
    assert evaluate_drift_gates(
        DriftGateConfig(), wave=wave, admitted_shard_ids=summary.admitted_shards
    ).passed

    wave.shards["shard-001"].lineage = replace(
        wave.shards["shard-001"].lineage,
        artifact_version="v9999" if bad_lineage == "mismatch" else None,
    )
    wave.save(path)
    held = barrier.run(path)
    check = next(c for c in held.drift_gate_report["checks"] if c["name"] == "lineage_join")
    assert check["status"] == "fail" and "shard-001" in check["reason"]
    assert held.verdict == "paused_for_debug"

    missing = evaluate_drift_gates(
        DriftGateConfig(), wave=wave, admitted_shard_ids=["shard-absent"]
    )
    assert "lineage_join" in missing.failed_checks()
