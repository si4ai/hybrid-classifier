"""tests for multi-member blend-onnx bundle export, verification, tamper rejection, and hc-runtime scoring."""

from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from hybrid_classifier.bundles.blend_export import BlendMemberSpec, export_blend_onnx_bundle
from hybrid_classifier.bundles.onnx_builder import build_head_onnx_bytes
from hybrid_classifier.bundles.signing import Ed25519Provider, SignaturePolicy, TrustAnchor, TrustKeyring
from hybrid_classifier.bundles.transposition import (
    BundleScorer,
    ConsumerPolicy,
    TranspositionError,
    run_parity_check,
)
from hybrid_classifier.bundles.verify import verify_bundle

onnxruntime = pytest.importorskip("onnxruntime")


def _write_linear_onnx(path: Path, weights: list[float], bias: float, label: str = "pos") -> Path:
    head = {
        "type": "linear_logistic",
        "dims": len(weights),
        "labels": [label],
        "weights": {label: weights},
        "biases": {label: bias},
    }
    path.write_bytes(build_head_onnx_bytes(head))
    return path


def _write_multiclass_onnx(path: Path, weights: list[list[float]], biases: list[float], labels: list[str]) -> Path:
    head = {
        "type": "multiclass_softmax",
        "dims": len(weights[0]),
        "labels": labels,
        "weights": weights,
        "biases": biases,
    }
    path.write_bytes(build_head_onnx_bytes(head))
    return path


def test_blend_onnx_logit_weighted_sum_signed_and_parity(tmp_path: Path) -> None:
    m0 = _write_linear_onnx(tmp_path / "m0.onnx", [1.0, -0.5], 0.1)
    m1 = _write_linear_onnx(tmp_path / "m1.onnx", [0.4, 0.8], -0.2)

    priv_key, pub_key = Ed25519Provider.generate_keypair()
    keyring = TrustKeyring([TrustAnchor.from_public_key("k-blend-1", "ed25519", pub_key)])
    parity_rows = [[1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [0.5, 0.5]]

    calibration = {
        "labels": ["pos"],
        "calibrator": {"kind": "identity"},
        "profiles": {"balanced": {"pos": {"low": 0.4, "high": 0.6}}},
        "default_profile": "balanced",
    }
    res = export_blend_onnx_bundle(
        output_dir=tmp_path / "bundle",
        classifier_id="demo_blend",
        version="0.1.0",
        members=[
            BlendMemberSpec(onnx_path=m0, weight=0.6, platt_a=1.1, platt_b=-0.05),
            BlendMemberSpec(onnx_path=m1, weight=0.4, platt_a=0.9, platt_b=0.05),
        ],
        combine="logit_weighted_sum",
        calibration=calibration,
        parity_inputs=parity_rows,
        signing_key_bytes=priv_key,
        key_id="k-blend-1",
        keyring=keyring,
    )
    assert res.signed is True
    assert res.parity_ok is True
    assert res.parity_fixtures == len(parity_rows)

    scorer = BundleScorer.open(
        res.bundle_dir,
        keyring,
        policy=SignaturePolicy(allow_unsigned=False),
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
    )
    dec = scorer.score([1.0, 0.0], operating_profile="balanced")
    # Manual check: z0 = 1.1*(1.0+0.1)-0.05 = 1.16; z1 = 0.9*(0.4-0.2)+0.05 = 0.23
    expected_z = 0.6 * 1.16 + 0.4 * 0.23
    assert math.isclose(dec.logits["pos"], expected_z, rel_tol=1e-4, abs_tol=1e-4)

    # Batch scoring matches single scoring
    batch = scorer.score_batch(parity_rows, operating_profile="balanced")
    assert len(batch) == len(parity_rows)
    assert math.isclose(batch[0].logits["pos"], dec.logits["pos"], abs_tol=1e-5)


def test_blend_onnx_softmax_avg_multiclass(tmp_path: Path) -> None:
    labels = ["a", "b", "c"]
    m0 = _write_multiclass_onnx(tmp_path / "m0.onnx", [[1.0, 0.0], [0.0, 1.0], [-0.5, -0.5]], [0.1, 0.0, -0.1], labels)
    m1 = _write_multiclass_onnx(tmp_path / "m1.onnx", [[0.2, 0.8], [0.9, 0.1], [-0.2, -0.2]], [0.0, 0.2, -0.2], labels)

    calibration = {
        "task_type": "multiclass",
        "labels": labels,
        "calibrator": {"kind": "identity"},
        "profiles": {"balanced": {"min_top1": 0.45}},
        "default_profile": "balanced",
    }
    res = export_blend_onnx_bundle(
        output_dir=tmp_path / "bundle_mc",
        classifier_id="demo_mc",
        version="0.1.0",
        members=[
            BlendMemberSpec(onnx_path=m0, weight=0.5),
            BlendMemberSpec(onnx_path=m1, weight=0.5),
        ],
        combine="softmax_avg",
        calibration=calibration,
        parity_inputs=[[1.0, 0.0], [0.0, 1.0]],
    )
    assert res.parity_ok is True
    pr = run_parity_check(
        res.bundle_dir,
        "onnxruntime-cpu",
        keyring=TrustKeyring([]),
        policy=SignaturePolicy(allow_unsigned=True),
    )
    assert pr.ok is True


def test_blend_onnx_rejects_tampered_member_sha256(tmp_path: Path) -> None:
    m0 = _write_linear_onnx(tmp_path / "m0.onnx", [1.0, 0.0], 0.0)
    m1 = _write_linear_onnx(tmp_path / "m1.onnx", [0.0, 1.0], 0.0)
    calibration = {
        "labels": ["pos"],
        "calibrator": {"kind": "identity"},
        "profiles": {"balanced": {"pos": {"low": 0.4, "high": 0.6}}},
        "default_profile": "balanced",
    }
    res = export_blend_onnx_bundle(
        output_dir=tmp_path / "bundle_tamper",
        classifier_id="demo_tamper",
        version="0.1.0",
        members=[BlendMemberSpec(onnx_path=m0, weight=0.5), BlendMemberSpec(onnx_path=m1, weight=0.5)],
        combine="logit_weighted_sum",
        calibration=calibration,
        parity_inputs=[[1.0, 0.0]],
    )

    # Open scorer before tampering, then tamper member_00.onnx on disk -> runtime re-check MUST fail closed
    scorer = BundleScorer.open(
        res.bundle_dir,
        TrustKeyring([]),
        policy=SignaturePolicy(allow_unsigned=True),
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
    )
    member_file = res.bundle_dir / "members" / "member_00.onnx"
    member_file.write_bytes(member_file.read_bytes() + b"tampered")

    ver = verify_bundle(res.bundle_dir, TrustKeyring([]), policy=SignaturePolicy(allow_unsigned=True))
    assert ver.ok is False

    with pytest.raises(TranspositionError, match="digest"):
        scorer.score([1.0, 0.0], operating_profile="balanced")
