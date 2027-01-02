"""tests for multi-member blend-onnx bundle export, verification, tamper rejection, and hc-runtime scoring."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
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

# skip (not module-level importorskip) so selected test ids still collect when onnxruntime is absent
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None, reason="onnxruntime not installed"
)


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


def _stage_standalone_runtime(tmp_path: Path) -> Path:
    """build runtime_pkg into an isolated tree; returns runtime_pkg/src for PYTHONPATH."""

    import shutil

    repo = Path(__file__).resolve().parents[1]
    stage = tmp_path / "rt_stage"
    shutil.copytree(repo / "runtime_pkg", stage / "runtime_pkg")
    shutil.copytree(repo / "src" / "hybrid_classifier" / "bundles", stage / "src" / "hybrid_classifier" / "bundles")
    (stage / "tools").mkdir(exist_ok=True)
    shutil.copy2(repo / "tools" / "build_runtime_pkg.py", stage / "tools" / "build_runtime_pkg.py")
    subprocess.run([sys.executable, str(stage / "tools" / "build_runtime_pkg.py")], check=True, capture_output=True)
    return stage / "runtime_pkg" / "src"


def _rt_env(rt_src: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(rt_src)
    env.pop("PYTHONHOME", None)
    return env


@pytest.mark.parametrize("combine", ["logit_weighted_sum", "softmax_avg"])
def test_signed_blend_recipe_runtime_verify_score_parity(tmp_path: Path, combine: str) -> None:
    from hybrid_classifier.recipes.engine import run_recipe

    m0 = _write_linear_onnx(tmp_path / "m0.onnx", [1.0, -0.5], 0.1)
    m1 = _write_linear_onnx(tmp_path / "m1.onnx", [0.4, 0.8], -0.2)
    priv, pub = Ed25519Provider.generate_keypair()
    pem = _raw_to_pem(priv)
    key_path = tmp_path / "sign.pem"
    key_path.write_bytes(pem)
    import base64

    keyring_path = tmp_path / "keyring.json"
    keyring_path.write_text(
        json.dumps({"keys": [{"key_id": "blend-test-key", "alg": "ed25519", "pubkey_b64": base64.b64encode(pub).decode("ascii")}]}),
        encoding="utf-8",
    )
    recipe = tmp_path / "blend.toml"
    recipe.write_text(
        '[recipe]\nschema_version = "hc.recipe.v1"\nname = "signed-blend"\n\n'
        '[train]\nkind = "blend_onnx"\n\n'
        f'[blend]\ncombine = "{combine}"\n\n'
        '[[members]]\nonnx = "m0.onnx"\nweight = 0.6\n\n'
        '[[members]]\nonnx = "m1.onnx"\nweight = 0.4\n\n'
        '[export]\nartifact_type = "blend_onnx"\nlicense = "Apache-2.0"\n',
        encoding="utf-8",
    )
    from hybrid_classifier.cli.main import main as hc_main

    out = tmp_path / "run"
    assert hc_main([
        "recipe", "run", str(recipe), "--out", str(out), "--sign-key", str(key_path),
        "--key-id", "blend-test-key", "--keyring", str(keyring_path), "--json",
    ]) == 0
    bundle = out / "bundle"
    fixtures = [line for line in (bundle / "parity_fixtures.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(fixtures) >= 1
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "blend_onnx"
    assert manifest["signatures"][0]["key_id"] == "blend-test-key"

    keyring = TrustKeyring([TrustAnchor.from_public_key("blend-test-key", "ed25519", pub)])
    ver = verify_bundle(bundle, keyring, policy=SignaturePolicy(allow_unsigned=False))
    assert ver.ok, ver.errors

    rt_src = _stage_standalone_runtime(tmp_path)
    env = _rt_env(rt_src)
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import hc_runtime, hc_runtime.cli as c; from hc_runtime._bundles import verify; "
            "print(hc_runtime.__file__); print(c._load_modules()[-1].__name__)",
        ],
        env=env, capture_output=True, text=True, check=True,
    )
    probe_lines = probe.stdout.strip().splitlines()
    assert Path(probe_lines[0]).resolve().is_relative_to(rt_src.resolve())
    assert probe_lines[1] == "hc_runtime._bundles.verify"
    kr = _write_runtime_keyring(tmp_path, pub)
    for action in ("verify", "parity"):
        proc = subprocess.run(
            [sys.executable, "-m", "hc_runtime.cli", action, str(bundle), "--keyring", str(kr)],
            env=env, capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True
        if action == "verify":
            assert payload["verified_key_ids"] == ["blend-test-key"]
        else:
            assert payload["fixtures"] == len(fixtures)
    row = json.dumps({"features": json.loads(fixtures[0])["features"]})
    proc = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "score", str(bundle), "--keyring", str(kr), "--features", row],
        env=env, capture_output=True, text=True,
    )
    assert proc.returncode in (0, 1, 2), proc.stdout + proc.stderr
    scored = json.loads(proc.stdout)
    assert "calibrated_scores" in scored
    expected = json.loads(fixtures[0])["expected"]["logits"]
    for label, value in expected.items():
        assert math.isclose(scored["logits"][label], value, abs_tol=1e-5)

    tampered = bundle / "members" / "member_01.onnx"
    tampered.write_bytes(tampered.read_bytes() + b"x")
    proc = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "verify", str(bundle), "--keyring", str(kr)],
        env=env, capture_output=True, text=True,
    )
    assert proc.returncode != 0


def _raw_to_pem(raw: bytes) -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = Ed25519PrivateKey.from_private_bytes(raw)
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _write_runtime_keyring(tmp_path: Path, pub: bytes) -> Path:
    import base64

    path = tmp_path / "rt_keyring.json"
    path.write_text(
        json.dumps({"keys": [{"key_id": "blend-test-key", "alg": "ed25519", "pubkey_b64": base64.b64encode(pub).decode("ascii")}]}),
        encoding="utf-8",
    )
    return path


def test_blend_export_without_parity_inputs_writes_fixtures(tmp_path: Path) -> None:
    m0 = _write_linear_onnx(tmp_path / "m0.onnx", [1.0, 0.0], 0.0)
    m1 = _write_linear_onnx(tmp_path / "m1.onnx", [0.0, 1.0], 0.0)
    res = export_blend_onnx_bundle(
        output_dir=tmp_path / "bundle_nofix",
        classifier_id="demo_nofix",
        version="0.1.0",
        members=[BlendMemberSpec(onnx_path=m0, weight=0.5), BlendMemberSpec(onnx_path=m1, weight=0.5)],
        combine="logit_weighted_sum",
        calibration={
            "labels": ["pos"],
            "calibrator": {"kind": "identity"},
            "profiles": {"balanced": {"pos": {"low": 0.4, "high": 0.6}}},
            "default_profile": "balanced",
        },
    )
    lines = [line for line in (res.bundle_dir / "parity_fixtures.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 16
    assert res.parity_fixtures == 16
    assert res.parity_ok is True
