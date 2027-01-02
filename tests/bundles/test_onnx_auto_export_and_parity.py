"""tests for card #1706: automatic ONNX export, runtime x format matrix, and live parity proof."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.bundles.manifest import BundleError, BundleManifest
from hybrid_classifier.bundles.onnx_builder import (
    SUPPORTED_RUNTIME_FORMAT_COMBOS,
    build_head_onnx_bytes,
    resolve_export_format,
)
from hybrid_classifier.bundles.onnx_inspect import inspect_onnx_model
from hybrid_classifier.bundles.signing import SignaturePolicy
from hybrid_classifier.bundles.transposition import (
    BundleScorer,
    ConsumerPolicy,
    OnnxRuntimeAdapter,
    onnxruntime_available,
    read_parity_fixtures,
    run_parity_check,
)
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.heads.prototype import PrototypeHead
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.artifacts import ArtifactStore

UNSIGNED = SignaturePolicy(allow_unsigned=True)


def _make_profiles() -> dict[str, OperatingProfile]:
    return {
        "balanced": OperatingProfile(
            name="balanced",
            preset="balanced",
            default_band=ThresholdBand(low=0.35, high=0.65),
            preferred_error="balanced",
        ),
        "precision": OperatingProfile(
            name="precision",
            preset="precision",
            default_band=ThresholdBand(low=0.25, high=0.80),
            preferred_error="false_positive",
        ),
    }


def _make_linear_artifact(tmp_path: Path) -> Path:
    store = ArtifactStore(tmp_path / "artifacts_lin", "lin_clf")
    head = LinearLogisticHead()
    head.fit(
        [
            [1.0, 0.2, -0.1, 0.5],
            [0.8, 0.3, -0.2, 0.7],
            [-1.0, -0.3, 0.4, -0.6],
            [-0.9, -0.2, 0.5, -0.4],
        ],
        [["a"], ["a", "b"], ["b"], []],
        labels=("a", "b"),
    )
    version = store.save_and_promote(head, _make_profiles())
    return store.root / version


def _make_prototype_artifact(tmp_path: Path) -> Path:
    store = ArtifactStore(tmp_path / "artifacts_proto", "proto_clf")
    head = PrototypeHead()
    head.fit(
        [
            [1.0, 0.1, 0.0, 0.2],
            [0.9, 0.2, 0.1, 0.1],
            [-1.0, -0.1, 0.2, -0.3],
            [-0.8, -0.2, 0.1, -0.2],
        ],
        [["pos"], ["pos"], [], []],
        labels=("pos",),
    )
    version = store.save_and_promote(head, _make_profiles())
    return store.root / version


def test_runtime_format_matrix_and_fail_closed_rejections(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert len(SUPPORTED_RUNTIME_FORMAT_COMBOS) == 3
    assert resolve_export_format(target="cpu", export_format="auto") == "linear"
    assert resolve_export_format(target="cpu", export_format="linear") == "linear"
    assert resolve_export_format(target="cpu", export_format="onnx") == "onnx"
    assert resolve_export_format(target="gpu", export_format="auto") == "onnx"
    assert resolve_export_format(target="both", export_format="auto") == "onnx"

    with pytest.raises(BundleError, match="CPU-only"):
        resolve_export_format(target="gpu", export_format="linear")
    with pytest.raises(BundleError, match="CPU-only"):
        resolve_export_format(target="both", export_format="linear")
    with pytest.raises(BundleError, match="--onnx-model"):
        resolve_export_format(target="cpu", export_format="linear", has_explicit_onnx=True)
    with pytest.raises(BundleError, match="unsupported export format"):
        resolve_export_format(target="cpu", export_format="tensorrt")

    # CLI fail-closed exit code 2 for unsupported combo
    v_dir = _make_linear_artifact(tmp_path)
    rc = cli_main(
        [
            "export",
            "--license", "Apache-2.0",
            "--artifact",
            str(v_dir),
            "--output",
            str(tmp_path / "bad_combo"),
            "--target",
            "gpu",
            "--format",
            "linear",
        ]
    )
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert "CPU-only" in err["error"]


@pytest.mark.parametrize("kind", ["linear", "prototype"])
def test_auto_onnx_export_passes_static_inspection(tmp_path: Path, kind: str) -> None:
    v_dir = _make_linear_artifact(tmp_path) if kind == "linear" else _make_prototype_artifact(tmp_path)
    out = tmp_path / f"bundle_{kind}_onnx"
    res = export_standalone_bundle(
        v_dir,
        out,
        license_id="Apache-2.0",
        target="cpu",
        export_format="onnx",
        feature_schema=[{"name": f"f{i}", "dtype": "float"} for i in range(4)],
    )
    assert (out / "model.onnx").is_file()
    manifest = BundleManifest.from_dict(json.loads((out / "manifest.json").read_text(encoding="utf-8")))
    assert manifest.artifact_type == "onnx_classifier"
    assert manifest.runtime_hint == "onnxruntime-cpu"
    assert res.bundles["cpu"] == str(out)

    inspection = inspect_onnx_model(out / "model.onnx")
    assert inspection.ok, inspection.errors
    assert inspection.ir_version == 7
    assert ("", 13) in inspection.opset_imports


@pytest.mark.skipif(not onnxruntime_available(), reason="onnxruntime not installed in this environment")
@pytest.mark.parametrize("kind", ["linear", "prototype"])
def test_live_onnxruntime_cpu_parity_and_batch_scoring(tmp_path: Path, kind: str) -> None:
    v_dir = _make_linear_artifact(tmp_path) if kind == "linear" else _make_prototype_artifact(tmp_path)
    out = tmp_path / f"bundle_{kind}_ort"
    schema = [{"name": f"f{i}", "dtype": "float"} for i in range(4)]
    export_standalone_bundle(
        v_dir,
        out,
        license_id="Apache-2.0",
        target="cpu",
        export_format="onnx",
        feature_schema=schema,
    )
    # 1. Exact parity against native hc parity_fixtures.jsonl via onnxruntime-cpu
    parity = run_parity_check(
        out,
        "onnxruntime-cpu",
        keyring=[],
        policy=UNSIGNED,
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
        eps=1e-5,
    )
    assert parity.ok, parity.failures
    assert parity.fixtures > 0
    assert parity.runtime_used == "onnxruntime-cpu"

    # 2. Batched scoring + named feature_schema parity against blas_linear
    ort_scorer = BundleScorer.open(
        out,
        [],
        policy=UNSIGNED,
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
        runtime="onnxruntime-cpu",
    )
    lin_scorer = BundleScorer.open(
        out,
        [],
        policy=UNSIGNED,
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("blas_linear",)),
        runtime="blas_linear",
    )
    fixtures = read_parity_fixtures(out)[:8]
    named_rows = [
        {"features": {f"f{i}": row["features"][i] for i in range(4)}} for row in fixtures
    ]
    ort_batch = ort_scorer.score_batch(named_rows, operating_profile="balanced")
    lin_batch = lin_scorer.score_batch(named_rows, operating_profile="balanced")
    assert len(ort_batch) == len(lin_batch) == len(fixtures)
    for got, want in zip(ort_batch, lin_batch):
        assert got.decision == want.decision
        assert got.label_decisions == want.label_decisions
        for lbl in want.calibrated_scores:
            assert abs(got.calibrated_scores[lbl] - want.calibrated_scores[lbl]) <= 1e-5


@pytest.mark.skipif(
    not onnxruntime_available() or not OnnxRuntimeAdapter.gpu_providers(),
    reason="no CUDA/GPU onnxruntime execution provider available on this runner",
)
def test_live_onnxruntime_gpu_parity(tmp_path: Path) -> None:
    v_dir = _make_linear_artifact(tmp_path)
    out = tmp_path / "bundle_gpu"
    export_standalone_bundle(v_dir, out, target="gpu", export_format="onnx", license_id="Apache-2.0")
    parity = run_parity_check(
        out,
        "onnxruntime-gpu",
        keyring=[],
        policy=UNSIGNED,
        consumer_policy=ConsumerPolicy(require_provider="gpu", allowed_runtimes=("onnxruntime-gpu",)),
        eps=1e-5,
    )
    assert parity.ok, parity.failures


def test_target_both_auto_exports_onnx_and_emits_siblings_without_gpu(tmp_path: Path) -> None:
    v_dir = _make_linear_artifact(tmp_path)
    out = tmp_path / "bundle_both"
    res = export_standalone_bundle(v_dir, out, target="both", license_id="Apache-2.0")
    if res.dual:
        assert (out / "model.onnx").is_file()
    else:
        cpu_dir = Path(res.bundles["cpu"])
        gpu_dir = Path(res.bundles["gpu"])
        assert (cpu_dir / "model.onnx").is_file()
        assert (gpu_dir / "model.onnx").is_file()
        gpu_manifest = BundleManifest.from_dict(json.loads((gpu_dir / "manifest.json").read_text(encoding="utf-8")))
        assert gpu_manifest.runtime_hint == "onnxruntime-gpu"
