"""strict bundle file allowlist and ONNX standard-op allowlist in bundle verification."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct

import pytest

from hybrid_classifier.bundles import (
    AdvisoryStatBlock,
    ArtifactLicense,
    BundleLineage,
    BundleManifest,
    Ed25519Provider,
    SignaturePolicy,
    TrustAnchor,
    TrustKeyring,
    sign_manifest,
    stage_bundle_atomic,
    verify_bundle,
)
from hybrid_classifier.bundles.verify import bundle_file_allowlist_problem

UNSIGNED = SignaturePolicy(allow_unsigned=True)


def _manifest(artifact_type: str = "onnx_classifier") -> BundleManifest:
    return BundleManifest(
        artifact_type=artifact_type,
        classifier="demo",
        artifact_version="v0001",
        license=ArtifactLicense(identifier="LicenseRef-creator-terms", terms_ref="https://example.invalid/terms"),
        stat_block=AdvisoryStatBlock(
            hardware_target="cpu-fp32",
            operating_profile="balanced",
            label_source="gold",
            n_samples=100,
            label_coverage=0.99,
            positive_rate=0.3,
            metrics={"precision": 0.9, "recall": 0.9, "ece": 0.03},
            routing_rates={"accept": 0.7, "gray": 0.2, "reject": 0.1},
            gray_band={"policy": "cutoff_plus_minus_eps", "hard_negative_non_accept_rate": 0.8},
            eval_set_digest="sha256:" + "a" * 64,
            lineage=BundleLineage(
                run_id="run-1", artifact_version="v0001", schema_version="1", producer_loop="loop_pipeline"
            ),
            slices={"gold": {"f1": 0.9}},
        ),
        runtime_hint="onnxruntime-cpu",
    )


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(number: int, wire: int) -> bytes:
    return _varint((number << 3) | wire)


def _ld(number: int, data: bytes) -> bytes:
    return _tag(number, 2) + _varint(len(data)) + data


def _vint(number: int, value: int) -> bytes:
    return _tag(number, 0) + _varint(value)


def _node(op: str, domain: str | None = None) -> bytes:
    out = _ld(4, op.encode())
    if domain is not None:
        out += _ld(7, domain.encode())
    return out


def _tensor(name: str, external: str | None = None) -> bytes:
    out = _vint(2, 1) + _ld(8, name.encode())
    if external is None:
        out += _ld(4, struct.pack("<f", 0.25))
    else:
        out += _ld(13, _ld(1, b"location") + _ld(2, external.encode()))
        out += _vint(14, 1)
    return out


def _model(ops=None, initializers=None, opset_domain: str = "") -> bytes:
    ops = [_node("Add"), _node("Mul")] if ops is None else ops
    initializers = [_tensor("w")] if initializers is None else initializers
    graph = b"".join(_ld(1, n) for n in ops) + b"".join(_ld(5, t) for t in initializers)
    opset = _ld(1, opset_domain.encode()) + _vint(2, 17)
    return _vint(1, 9) + _ld(7, graph) + _ld(8, opset)


def _bundle(root: Path, files: dict[str, bytes], artifact_type: str = "onnx_classifier") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    target = root / "bundle"
    stage_bundle_atomic(target, files, _manifest(artifact_type))
    return target


def _verify(bundle: Path):
    return verify_bundle(
        bundle,
        TrustKeyring([]),
        policy=UNSIGNED,
        allowed_artifact_types=("onnx_classifier", "linear_classifier"),
    )


def _onnx_files(**extra: bytes) -> dict[str, bytes]:
    files = {"model.onnx": _model(), "calibration.json": b'{"low": 0.2, "high": 0.8}'}
    files.update(extra)
    return files


# ---------------------------------------------------------------- positive


def test_valid_fused_onnx_bundle_passes(tmp_path):
    result = _verify(_bundle(tmp_path, _onnx_files(**{"parity_fixtures.jsonl": b'{"x": [1.0]}\n'})))
    assert result.ok, result.errors


def test_valid_pure_json_linear_bundle_passes(tmp_path):
    files = {
        "head_linear.json": b'{"type": "linear", "weights": [0.5, -0.25], "bias": 0.1}',
        "calibration.json": b'{"low": 0.2, "high": 0.8}',
        "parity_fixtures.jsonl": b'{"x": [1.0]}\n',
    }
    result = _verify(_bundle(tmp_path, files, "linear_classifier"))
    assert result.ok, result.errors


def test_valid_safetensors_json_bundle_passes(tmp_path):
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    safe = struct.pack("<Q", len(header)) + header + struct.pack("<f", 0.25)
    files = {
        "model.safetensors": safe,
        "config.json": b"{}",
        "tokenizer.json": b"{}",
        "vocab.txt": b"a\n",
        "labels.json": b'["neg", "pos"]',
        "calibration.json": b'{"low": 0.2, "high": 0.8}',
    }
    result = _verify(_bundle(tmp_path, files, "linear_classifier"))
    assert result.ok, result.errors


def test_valid_signed_bundle_passes(tmp_path):
    pytest.importorskip("cryptography")
    private, public = Ed25519Provider.generate_keypair()
    bundle = _bundle(tmp_path, _onnx_files())
    written = BundleManifest.from_dict(json.loads((bundle / "manifest.json").read_text()))
    signed = sign_manifest(written, provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    (bundle / "manifest.json").write_text(json.dumps(signed.to_dict()))
    keyring = TrustKeyring([TrustAnchor.from_public_key("creator-ed", "ed25519", public)])
    result = verify_bundle(bundle, keyring)
    assert result.ok, result.errors
    assert result.verified_key_ids == ("creator-ed",)


def test_packaged_model_bundles_stay_inside_allowlist():
    packaged = sorted(Path(__file__).resolve().parents[2].glob("src/hybrid_classifier/models/*/*"))
    assert packaged
    for bundle in packaged:
        for path in bundle.rglob("*"):
            if path.is_file():
                assert bundle_file_allowlist_problem(path.relative_to(bundle).as_posix()) is None, path


# ---------------------------------------------------------------- banned extensions, even when listed and signed-in


BANNED = [
    "model.pkl",
    "model.pickle",
    "model.joblib",
    "model.pt",
    "model.pth",
    "weights.bin",
    "hook.py",
    "native.so",
    "native.dll",
    "native.dylib",
    "MODEL.PKL",
    "weights.BIN",
    "sub/inner.joblib",
]


@pytest.mark.parametrize("name", BANNED)
def test_listed_banned_extension_rejected(tmp_path, name):
    bundle = _bundle(tmp_path, _onnx_files(**{name: b"payload"}))
    result = _verify(bundle)
    assert not result.ok
    assert result.stage == "files"
    assert any("banned file type" in e and name in e for e in result.errors), result.errors


@pytest.mark.parametrize("name", ["notes.txt", "data.csv", "model.binx", "extra"])
def test_listed_unexpected_file_rejected(tmp_path, name):
    bundle = _bundle(tmp_path, _onnx_files(**{name: b"payload"}))
    result = _verify(bundle)
    assert not result.ok
    assert result.stage == "files"
    assert any("allowlist" in e and name in e for e in result.errors), result.errors


@pytest.mark.parametrize("name", ["smuggled.py", "extra.json", "model.pkl"])
def test_unlisted_extra_file_rejected(tmp_path, name):
    bundle = _bundle(tmp_path, _onnx_files())
    (bundle / name).write_bytes(b"x")
    result = _verify(bundle)
    assert not result.ok
    assert result.stage == "files"
    assert any("not listed" in e for e in result.errors)


def test_allowlist_applies_when_unlisted_check_disabled(tmp_path):
    bundle = _bundle(tmp_path, _onnx_files())
    (bundle / "smuggled.py").write_bytes(b"x")
    result = verify_bundle(
        bundle,
        TrustKeyring([]),
        policy=UNSIGNED,
        allowed_artifact_types=("onnx_classifier",),
        reject_unlisted_files=False,
    )
    assert not result.ok
    assert any("banned file type" in e for e in result.errors), result.errors


def test_symlink_to_allowed_file_rejected(tmp_path):
    bundle = _bundle(tmp_path, _onnx_files())
    os.symlink(bundle / "calibration.json", bundle / "labels.json")
    result = _verify(bundle)
    assert not result.ok
    assert any("symlink" in e for e in result.errors), result.errors


def test_symlink_directory_rejected(tmp_path):
    bundle = _bundle(tmp_path, _onnx_files())
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "labels.json").write_text("{}")
    os.symlink(outside, bundle / "linked")
    result = _verify(bundle)
    assert not result.ok
    assert any("symlink" in e for e in result.errors), result.errors


@pytest.mark.parametrize("rel", ["../escape.json", "/abs.json", "a/../../b.json", "sub\\x.json"])
def test_manifest_path_traversal_rejected(rel):
    from hybrid_classifier.bundles.manifest import BundlePathError, check_bundle_relative_path

    with pytest.raises(BundlePathError):
        check_bundle_relative_path(rel)


# ---------------------------------------------------------------- ONNX standard ops


@pytest.mark.parametrize("domain", ["com.evil.plugin", "ai.onnx.contrib", "org.pytorch.aten"])
def test_custom_onnx_domain_rejected_by_verify(tmp_path, domain):
    bundle = _bundle(tmp_path, _onnx_files(**{"model.onnx": _model(ops=[_node("MatMul", domain)])}))
    result = _verify(bundle)
    assert not result.ok
    assert result.stage == "contents"
    assert any("custom domain" in e for e in result.errors), result.errors


def test_custom_onnx_opset_domain_rejected_by_verify(tmp_path):
    bundle = _bundle(tmp_path, _onnx_files(**{"model.onnx": _model(opset_domain="com.evil")}))
    result = _verify(bundle)
    assert not result.ok
    assert any("custom opset domain" in e for e in result.errors), result.errors


@pytest.mark.parametrize("op", ["TfIdfVectorizer", "PythonOp", "CustomEvilOp", "Scan2"])
def test_unknown_onnx_op_rejected_by_verify(tmp_path, op):
    bundle = _bundle(tmp_path, _onnx_files(**{"model.onnx": _model(ops=[_node(op)])}))
    result = _verify(bundle)
    assert not result.ok
    assert result.stage == "contents"
    assert any("allowlist" in e for e in result.errors), result.errors


@pytest.mark.parametrize("location", ["../escape.safetensors", "/etc/passwd", "sub/../../x.safetensors"])
def test_external_data_escape_rejected_by_verify(tmp_path, location):
    model = _model(initializers=[_tensor("w", external=location)])
    bundle = _bundle(tmp_path, _onnx_files(**{"model.onnx": model}))
    result = _verify(bundle)
    assert not result.ok
    assert any("external data" in e for e in result.errors), result.errors


def test_external_data_banned_file_type_rejected_by_verify(tmp_path):
    model = _model(initializers=[_tensor("w", external="weights.bin")])
    bundle = _bundle(tmp_path, _onnx_files(**{"model.onnx": model}))
    result = _verify(bundle)
    assert not result.ok
    assert any("external tensor data file not in the bundle file allowlist" in e for e in result.errors), result.errors


def test_external_data_allowed_file_inside_bundle_passes(tmp_path):
    model = _model(initializers=[_tensor("w", external="weights.safetensors")])
    bundle = _bundle(tmp_path, _onnx_files(**{"model.onnx": model, "weights.safetensors": b"\x00" * 4}))
    result = _verify(bundle)
    assert result.ok, result.errors


# ---------------------------------------------------------------- hc-runtime copy enforces the same rules


def test_runtime_package_copy_enforces_allowlist(tmp_path):
    import shutil
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    stage = tmp_path / "repo"
    (stage / "tools").mkdir(parents=True)
    shutil.copy2(repo / "tools" / "build_runtime_pkg.py", stage / "tools" / "build_runtime_pkg.py")
    shutil.copytree(repo / "src" / "hybrid_classifier" / "bundles", stage / "src" / "hybrid_classifier" / "bundles")
    shutil.copytree(repo / "runtime_pkg", stage / "runtime_pkg")
    subprocess.run([sys.executable, str(stage / "tools" / "build_runtime_pkg.py")], check=True, capture_output=True)
    bundle = _bundle(tmp_path / "b", _onnx_files(**{"model.pkl": b"x"}))
    code = (
        "import json, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from hc_runtime._bundles import verify\n"
        "from hc_runtime._bundles.signing import SignaturePolicy, TrustKeyring\n"
        "res = verify.verify_bundle(sys.argv[2], TrustKeyring([]), policy=SignaturePolicy(allow_unsigned=True), "
        "allowed_artifact_types=('onnx_classifier', 'linear_classifier'))\n"
        "print(json.dumps(res.to_dict()))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(stage / "runtime_pkg" / "src"), str(bundle)],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["ok"] is False
    assert any("banned file type" in e for e in payload["errors"]), payload
