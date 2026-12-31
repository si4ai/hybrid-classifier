"""tests for signed standalone bundle security, manifest contract, and intake checks."""

from __future__ import annotations

import ast
import base64
import hashlib
import hmac
import io
import json
from pathlib import Path
import struct
import tarfile
import zipfile

import pytest

from hybrid_classifier.bundles import (
    AdvisoryStatBlock,
    ArchiveError,
    ArchiveLimits,
    ArtifactLicense,
    BundleFileEntry,
    BundleManifest,
    BundlePathError,
    Ed25519Provider,
    BundleLineage,
    ManifestError,
    NonFiniteFloatError,
    OnnxOpPolicy,
    SignaturePolicy,
    TrustAnchor,
    TrustKeyring,
    assert_finite_floats,
    canonical_manifest_bytes,
    inspect_onnx_model,
    safe_extract_archive,
    sign_manifest,
    stage_bundle_atomic,
    verify_bundle,
    verify_manifest_signatures,
)
from hybrid_classifier.bundles import verify as verify_module

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "hybrid_classifier"


# ---------------------------------------------------------------- helpers


def _lineage() -> BundleLineage:
    return BundleLineage(run_id="run-1", artifact_version="v0001", schema_version="1", producer_loop="loop_pipeline")


def _manifest(**overrides) -> BundleManifest:
    base = dict(
        artifact_type="onnx_classifier",
        classifier="demo",
        artifact_version="v0001",
        license=ArtifactLicense(identifier="LicenseRef-creator-terms", terms_ref="https://example.invalid/terms"),
        stat_block=AdvisoryStatBlock(
            hardware_target="cpu-fp32",
            operating_profile="balanced",
            label_source="gold",
            n_samples=12500,
            label_coverage=0.994,
            positive_rate=0.31,
            metrics={"precision": 0.94, "recall": 0.89, "ece": 0.03},
            routing_rates={"accept": 0.74, "gray": 0.16, "reject": 0.10},
            gray_band={"policy": "cutoff_plus_minus_eps", "hard_negative_non_accept_rate": 0.82},
            eval_set_digest="sha256:" + "a" * 64,
            lineage=_lineage(),
            slices={"gold": {"f1": 0.91}},
        ),
        runtime_hint="onnxruntime-cpu",
    )
    base.update(overrides)
    return BundleManifest(**base)


class MockMlDsa65Provider:
    """deterministic stand-in for an ML-DSA backend; exercises policy plumbing only."""

    algorithm = "ml-dsa-65"

    @staticmethod
    def _mac(payload: bytes, key: bytes) -> bytes:
        return hmac.new(bytes(key), b"ml-dsa-65:" + payload, hashlib.sha512).digest()

    def sign(self, payload: bytes, private_key: bytes) -> bytes:
        return self._mac(payload, private_key)

    def verify(self, payload: bytes, signature: bytes, public_key: bytes) -> bool:
        return hmac.compare_digest(signature, self._mac(payload, public_key))


PQ_KEY = b"mock-pq-key"
PROVIDERS = {"ml-dsa-65": MockMlDsa65Provider()}


@pytest.fixture(scope="module")
def ed_keys():
    pytest.importorskip("cryptography")
    return Ed25519Provider.generate_keypair()


def _ed_keyring(public: bytes, key_id: str = "creator-ed") -> TrustKeyring:
    return TrustKeyring([TrustAnchor.from_public_key(key_id, "ed25519", public)])


def _pq_anchor(key_id: str = "creator-pq") -> TrustAnchor:
    return TrustAnchor.from_public_key(key_id, "ml-dsa-65", PQ_KEY)


# ---------------------------------------------------------------- manifest contract


def test_manifest_round_trip_and_license_separate_from_hc():
    manifest = _manifest(sibling_bundles=("demo-gpu",))
    raw = manifest.to_dict()
    again = BundleManifest.from_dict(json.loads(json.dumps(raw)))
    assert again == manifest
    assert again.license.identifier == "LicenseRef-creator-terms"
    assert again.artifact_type == "onnx_classifier"
    assert again.runtime_hint == "onnxruntime-cpu"
    assert again.stat_block.advisory is True


EXACT_STAT_BLOCK = {
    "advisory": True,
    "hardware_target": "cpu-fp32",
    "operating_profile": "balanced",
    "eval_split": "test_holdout",
    "label_source": "gold",
    "n_samples": 12500,
    "label_coverage": 0.994,
    "metrics": {"precision": 0.94, "recall": 0.89, "ece": 0.03, "brier": 0.08},
    "routing_rates": {"accept": 0.74, "gray": 0.16, "reject": 0.10},
    "gray_band": {"policy": "cutoff_plus_minus_eps", "hard_negative_non_accept_rate": 0.82},
    "eval_set_digest": "sha256:" + "b" * 64,
}


def test_stat_block_exact_specified_shape_round_trips():
    block = AdvisoryStatBlock.from_dict(json.loads(json.dumps(EXACT_STAT_BLOCK)))
    assert block.to_dict() == EXACT_STAT_BLOCK
    assert block.eval_split == "test_holdout"
    assert block.lineage is None and block.by_profile is None and block.slices is None
    manifest = _manifest(stat_block=block)
    raw = json.loads(canonical_manifest_bytes(manifest))
    assert raw["stat_block"] == EXACT_STAT_BLOCK
    assert BundleManifest.from_dict(manifest.to_dict()).stat_block == block


def test_stat_block_optional_fields_round_trip():
    full = dict(EXACT_STAT_BLOCK)
    full["positive_rate"] = 0.31
    full["by_profile"] = {"recall": {"routing_rates": {"accept": 0.8, "gray": 0.15, "reject": 0.05}}}
    full["slices"] = {"gold": {"precision": 0.95}, "llm_judge": {"precision": 0.9}}
    full["lineage"] = _lineage().to_dict()
    block = AdvisoryStatBlock.from_dict(full)
    assert block.to_dict() == full
    assert block.lineage == _lineage()


def _stat(**changes):
    raw = json.loads(json.dumps(EXACT_STAT_BLOCK))
    for key, value in changes.items():
        if value is None and key.startswith("drop_"):
            raw.pop(key[5:])
        else:
            raw[key] = value
    return raw


def test_stat_block_validation():
    bad_blocks = [
        _stat(advisory=False),
        _stat(drop_hardware_target=None),
        _stat(drop_operating_profile=None),
        _stat(drop_label_source=None),
        _stat(drop_routing_rates=None),
        _stat(drop_eval_set_digest=None),
        _stat(label_source="human"),
        _stat(n_samples=-1),
        _stat(n_samples=1.5),
        _stat(label_coverage=1.2),
        _stat(label_coverage=-0.1),
        _stat(positive_rate=1.5),
        _stat(label_coverage=float("nan")),
        _stat(metrics={"precision": float("inf")}),
        _stat(metrics={"precision": 0.9, "gray_rate": 0.16}),
        _stat(metrics={"precision": "high"}),
        _stat(routing_rates={"accept": 0.74, "gray": 0.16}),
        _stat(routing_rates={"accept": 0.74, "gray": float("-inf"), "reject": 0.1}),
        _stat(routing_rates={"accept": 0.9, "gray": 0.16, "reject": 0.10}),
        _stat(routing_rates={"accept": 0.5, "gray": 0.16, "reject": 0.10}),
        _stat(routing_rates={"accept": 1.2, "gray": -0.2, "reject": 0.0}),
        _stat(gray_band={"hard_negative_non_accept_rate": float("nan")}),
        _stat(eval_set_digest="sha256:xyz"),
        _stat(eval_set_digest="b" * 64),
        _stat(slices={"gold": 0.5}),
        _stat(target_profile="cpu-fp32"),
        _stat(sample_counts={"train": 1}),
    ]
    for bad in bad_blocks:
        with pytest.raises((ManifestError, NonFiniteFloatError)):
            AdvisoryStatBlock.from_dict(bad)


def test_stat_block_routing_rates_sum_tolerance():
    ok = _stat(routing_rates={"accept": 0.74005, "gray": 0.16, "reject": 0.10})
    assert AdvisoryStatBlock.from_dict(ok).routing_rates["accept"] == 0.74005
    off = _stat(routing_rates={"accept": 0.7402, "gray": 0.16, "reject": 0.10})
    with pytest.raises(ManifestError, match="sum to 1.0"):
        AdvisoryStatBlock.from_dict(off)


def test_canonical_bytes_exclude_signatures_and_are_stable():
    manifest = _manifest()
    body = canonical_manifest_bytes(manifest)
    assert b"signatures" not in body
    assert body == canonical_manifest_bytes(json.loads(json.dumps(manifest.to_dict())))
    assert b", " not in body
    parsed = json.loads(body)
    assert list(parsed) == sorted(parsed)


def test_artifact_type_is_not_runtime():
    with pytest.raises(ManifestError):
        _manifest(target="tpu")
    with pytest.raises(ManifestError):
        _manifest(stat_block=AdvisoryStatBlock.from_dict(_stat(advisory=False)))


def test_manifest_rejects_unsafe_file_paths():
    for bad in ("../x", "/etc/passwd", "C:\\evil", "a/../../b", "a\\b"):
        with pytest.raises(BundlePathError):
            BundleFileEntry(path=bad, sha256="0" * 64, size_bytes=1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_finite_float_rejection_everywhere(bad):
    with pytest.raises(NonFiniteFloatError):
        assert_finite_floats({"a": [{"b": bad}]})
    with pytest.raises(NonFiniteFloatError):
        AdvisoryStatBlock.from_dict(_stat(metrics={"ece": bad}))
    with pytest.raises(NonFiniteFloatError):
        canonical_manifest_bytes({"thresholds": {"low": bad}})
    with pytest.raises(NonFiniteFloatError):
        _manifest(stat_block=AdvisoryStatBlock.from_dict(_stat(gray_band={"hard_negative_gray_rate": bad})))


def test_stage_bundle_atomic_writes_and_verifies(tmp_path):
    target = tmp_path / "bundle"
    files = {"model.onnx": b"abc", "calibration.json": b"{\"low\": 0.1}", "sub/tokenizer.json": b"{}"}
    written = stage_bundle_atomic(target, files, _manifest())
    assert sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()) == [
        "calibration.json",
        "manifest.json",
        "model.onnx",
        "sub/tokenizer.json",
    ]
    entry = {e.path: e for e in written.files}["model.onnx"]
    assert entry.sha256 == hashlib.sha256(b"abc").hexdigest()
    assert entry.size_bytes == 3
    on_disk = BundleManifest.from_dict(json.loads((target / "manifest.json").read_text()))
    assert on_disk == written
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_stage_bundle_atomic_rejects_declared_digest_mismatch(tmp_path):
    target = tmp_path / "bundle"
    bad = _manifest(files=(BundleFileEntry(path="model.onnx", sha256="0" * 64, size_bytes=3),))
    with pytest.raises(ManifestError):
        stage_bundle_atomic(target, {"model.onnx": b"abc"}, bad)
    assert not target.exists()
    assert not [p for p in tmp_path.iterdir() if "staging" in p.name]


def test_stage_bundle_atomic_replaces_existing(tmp_path):
    target = tmp_path / "bundle"
    stage_bundle_atomic(target, {"model.onnx": b"one"}, _manifest())
    stage_bundle_atomic(target, {"model.onnx": b"two"}, _manifest())
    assert (target / "model.onnx").read_bytes() == b"two"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bundle"]


# ---------------------------------------------------------------- signing


def test_ed25519_signed_round_trip(ed_keys, tmp_path):
    private, public = ed_keys
    signed = sign_manifest(_manifest(), provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    assert signed.signatures[0].alg == "ed25519"
    result = verify_manifest_signatures(signed, _ed_keyring(public))
    assert result.ok, result.errors
    keyring_file = tmp_path / "keyring.json"
    keyring_file.write_text(json.dumps({"keys": [{"key_id": "creator-ed", "alg": "ed25519", "pubkey_b64": base64.b64encode(public).decode()}]}))
    assert verify_manifest_signatures(signed.to_dict(), keyring_file).ok


def test_unsigned_rejected_by_default_and_allowed_when_overridden():
    keyring = TrustKeyring([])
    result = verify_manifest_signatures(_manifest(), keyring)
    assert not result.ok and result.unsigned
    assert verify_manifest_signatures(_manifest(), keyring, policy=SignaturePolicy(allow_unsigned=True)).ok
    assert SignaturePolicy().allow_unsigned is False


@pytest.mark.parametrize("field", ["stat_block", "license", "files", "artifact_type"])
def test_tampering_breaks_signature(ed_keys, field):
    private, public = ed_keys
    manifest = _manifest(files=(BundleFileEntry(path="model.onnx", sha256="a" * 64, size_bytes=3),))
    signed = sign_manifest(manifest, provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    raw = signed.to_dict()
    if field == "stat_block":
        raw["stat_block"]["metrics"]["ece"] = 0.0
    elif field == "license":
        raw["license"]["identifier"] = "Apache-2.0"
    elif field == "files":
        raw["files"][0]["sha256"] = "b" * 64
    else:
        raw["artifact_type"] = "other"
    result = verify_manifest_signatures(raw, _ed_keyring(public))
    assert not result.ok


def test_wrong_or_unpinned_key_fails(ed_keys):
    private, public = ed_keys
    _, other_public = Ed25519Provider.generate_keypair()
    signed = sign_manifest(_manifest(), provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    assert not verify_manifest_signatures(signed, _ed_keyring(other_public)).ok
    assert not verify_manifest_signatures(signed, TrustKeyring([])).ok
    assert not verify_manifest_signatures(signed, _ed_keyring(public, key_id="someone-else")).ok


def _pq_signed(manifest):
    return sign_manifest(manifest, provider=MockMlDsa65Provider(), private_key=PQ_KEY, key_id="creator-pq")


def test_policy_single_transition_dual_sig(ed_keys):
    private, public = ed_keys
    ed_only = sign_manifest(_manifest(), provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    pq_only = _pq_signed(_manifest())
    both = _pq_signed(ed_only)
    keyring = TrustKeyring([TrustAnchor.from_public_key("creator-ed", "ed25519", public), _pq_anchor()])

    single = SignaturePolicy(mode="single")
    assert verify_manifest_signatures(ed_only, keyring, policy=single, providers=PROVIDERS).ok
    assert not verify_manifest_signatures(pq_only, keyring, policy=single, providers=PROVIDERS).ok

    transition = SignaturePolicy(mode="transition", allowed_algorithms=("ed25519", "ml-dsa-65"))
    assert verify_manifest_signatures(ed_only, keyring, policy=transition, providers=PROVIDERS).ok
    assert verify_manifest_signatures(pq_only, keyring, policy=transition, providers=PROVIDERS).ok

    dual = SignaturePolicy(mode="dual_sig", allowed_algorithms=("ed25519", "ml-dsa-65"))
    assert verify_manifest_signatures(both, keyring, policy=dual, providers=PROVIDERS).ok
    assert not verify_manifest_signatures(ed_only, keyring, policy=dual, providers=PROVIDERS).ok
    assert not verify_manifest_signatures(pq_only, keyring, policy=dual, providers=PROVIDERS).ok

    required = SignaturePolicy(mode="transition", allowed_algorithms=("ed25519", "ml-dsa-65"), required_algorithms=("ml-dsa-65",))
    assert not verify_manifest_signatures(ed_only, keyring, policy=required, providers=PROVIDERS).ok
    assert verify_manifest_signatures(both, keyring, policy=required, providers=PROVIDERS).ok


def test_extra_invalid_signature_fails_even_with_one_valid(ed_keys):
    private, public = ed_keys
    signed = sign_manifest(_manifest(), provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    raw = signed.to_dict()
    raw["signatures"].append({"alg": "ed25519", "key_id": "creator-ed", "sig_b64": base64.b64encode(b"x" * 64).decode(), "created_at": "2026-01-01T00:00:00Z"})
    assert not verify_manifest_signatures(raw, _ed_keyring(public)).ok


def test_algorithm_mismatch_with_pinned_key_fails(ed_keys):
    private, public = ed_keys
    signed = _pq_signed(_manifest())
    keyring = TrustKeyring([TrustAnchor.from_public_key("creator-pq", "ed25519", public)])
    policy = SignaturePolicy(mode="transition", allowed_algorithms=("ed25519", "ml-dsa-65"))
    assert not verify_manifest_signatures(signed, keyring, policy=policy, providers=PROVIDERS).ok


# ---------------------------------------------------------------- archives


def _zip(path: Path, entries, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", compression) as zf:
        for name, data in entries:
            if isinstance(data, zipfile.ZipInfo):
                zf.writestr(data, b"target")
            else:
                zf.writestr(name, data)


@pytest.mark.parametrize("name", ["../escape.txt", "a/../../escape.txt", "/etc/passwd", "C:\\evil.txt", "C:/evil.txt", "\\\\server\\share\\x", "..\\escape.txt"])
def test_zip_rejects_traversal_and_absolute_paths(tmp_path, name):
    archive = tmp_path / "a.zip"
    _zip(archive, [(name, b"x")])
    with pytest.raises(ArchiveError):
        safe_extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_zip_rejects_symlink_entry(tmp_path):
    archive = tmp_path / "a.zip"
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = 0o120777 << 16
    _zip(archive, [("link", info)])
    with pytest.raises(ArchiveError, match="link"):
        safe_extract_archive(archive, tmp_path / "out")


def test_zip_rejects_fifo_entry(tmp_path):
    archive = tmp_path / "a.zip"
    info = zipfile.ZipInfo("fifo")
    info.create_system = 3
    info.external_attr = 0o010644 << 16
    _zip(archive, [("fifo", info)])
    with pytest.raises(ArchiveError, match="special"):
        safe_extract_archive(archive, tmp_path / "out")


def _tar(path: Path, build, mode="w"):
    with tarfile.open(path, mode) as tf:
        build(tf)


def _add_bytes(tf, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_tar_rejects_symlink_and_hardlink(tmp_path):
    for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
        archive = tmp_path / f"l-{kind.decode()}.tar"

        def build(tf, kind=kind):
            _add_bytes(tf, "real.txt", b"x")
            info = tarfile.TarInfo("link")
            info.type = kind
            info.linkname = "real.txt" if kind == tarfile.LNKTYPE else "/etc/passwd"
            tf.addfile(info)

        _tar(archive, build)
        with pytest.raises(ArchiveError, match="link"):
            safe_extract_archive(archive, tmp_path / f"out-{kind.decode()}")


def test_tar_rejects_device_and_traversal(tmp_path):
    archive = tmp_path / "dev.tar"

    def build(tf):
        info = tarfile.TarInfo("dev")
        info.type = tarfile.CHRTYPE
        tf.addfile(info)

    _tar(archive, build)
    with pytest.raises(ArchiveError, match="special"):
        safe_extract_archive(archive, tmp_path / "out-dev")

    archive2 = tmp_path / "trav.tar"
    _tar(archive2, lambda tf: _add_bytes(tf, "../escape.txt", b"x"))
    with pytest.raises(ArchiveError):
        safe_extract_archive(archive2, tmp_path / "out-trav")
    assert not (tmp_path / "escape.txt").exists()


def test_archive_entry_count_cap(tmp_path):
    archive = tmp_path / "many.zip"
    _zip(archive, [(f"f{i}.txt", b"x") for i in range(5)])
    with pytest.raises(ArchiveError, match="max_entries"):
        safe_extract_archive(archive, tmp_path / "out", ArchiveLimits(max_entries=3))


def test_archive_total_and_entry_bytes_caps(tmp_path):
    archive = tmp_path / "big.zip"
    _zip(archive, [("a.bin", bytes(range(256)) * 20), ("b.bin", bytes(range(256)) * 20)], zipfile.ZIP_STORED)
    with pytest.raises(ArchiveError, match="max_total_bytes"):
        safe_extract_archive(archive, tmp_path / "out1", ArchiveLimits(max_total_bytes=8000))
    with pytest.raises(ArchiveError, match="max_entry_bytes"):
        safe_extract_archive(archive, tmp_path / "out2", ArchiveLimits(max_entry_bytes=4000))
    archive_tar = tmp_path / "big.tar.gz"
    _tar(archive_tar, lambda tf:  _add_bytes(tf, "a.bin", bytes(range(256)) * 20), mode="w:gz")
    with pytest.raises(ArchiveError, match="max_entry_bytes"):
        safe_extract_archive(archive_tar, tmp_path / "out3", ArchiveLimits(max_entry_bytes=4000))


def test_zip_compression_ratio_bomb(tmp_path):
    archive = tmp_path / "bomb.zip"
    _zip(archive, [("zeros.bin", b"\x00" * (5 * 1024 * 1024))])
    with pytest.raises(ArchiveError, match="compression ratio"):
        safe_extract_archive(archive, tmp_path / "out", ArchiveLimits(max_compression_ratio=50))
    assert not (tmp_path / "out").exists()


def test_targz_compression_ratio_bomb(tmp_path):
    archive = tmp_path / "bomb.tar.gz"
    _tar(archive, lambda tf: _add_bytes(tf, "zeros.bin", b"\x00" * (5 * 1024 * 1024)), mode="w:gz")
    with pytest.raises(ArchiveError, match="compression ratio"):
        safe_extract_archive(archive, tmp_path / "out", ArchiveLimits(max_compression_ratio=50))


def test_safe_archive_extracts_normal_bundle(tmp_path):
    archive = tmp_path / "ok.zip"
    _zip(archive, [("manifest.json", b"{}"), ("sub/", b""), ("sub/model.onnx", b"m")])
    result = safe_extract_archive(archive, tmp_path / "out")
    assert sorted(result.files) == ["manifest.json", "sub/model.onnx"]
    assert (tmp_path / "out" / "sub" / "model.onnx").read_bytes() == b"m"
    archive2 = tmp_path / "ok.tar.gz"
    _tar(archive2, lambda tf: _add_bytes(tf, "manifest.json", b"{}"), mode="w:gz")
    assert safe_extract_archive(archive2, tmp_path / "out2").files == ("manifest.json",)


# ---------------------------------------------------------------- onnx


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


def _node(op: str, domain: str | None = None, attrs: bytes = b"") -> bytes:
    out = _ld(4, op.encode())
    if domain is not None:
        out += _ld(7, domain.encode())
    return out + attrs


def _tensor(name: str, data_type: int, floats=None, raw: bytes | None = None, external: str | None = None) -> bytes:
    out = _vint(2, data_type) + _ld(8, name.encode())
    if floats is not None:
        if data_type == 1:
            packed = b"".join(struct.pack("<f", f) for f in floats)
            out += _ld(4, packed)
        else:
            out += b"".join(_tag(10, 1) + struct.pack("<d", f) for f in floats)
    if raw is not None:
        out += _ld(9, raw)
    if external is not None:
        out += _ld(13, _ld(1, b"location") + _ld(2, external.encode()))
        out += _vint(14, 1)
    return out


def _model(nodes=(), initializers=(), opset_domain: str = "") -> bytes:
    graph = b"".join(_ld(1, n) for n in nodes) + b"".join(_ld(5, t) for t in initializers)
    opset = _ld(1, opset_domain.encode()) + _vint(2, 17)
    return _vint(1, 9) + _ld(7, graph) + _ld(8, opset)


def _write(tmp_path: Path, data: bytes, name: str = "model.onnx") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_onnx_allowed_ops_pass(tmp_path):
    model = _model(
        nodes=[_node("MatMul"), _node("Add", "ai.onnx"), _node("softmax".capitalize()), _node("LayerNormalization"), _node("ReduceMean")],
        initializers=[_tensor("w", 1, floats=[0.5, -1.25]), _tensor("b", 11, floats=[2.0])],
    )
    result = inspect_onnx_model(_write(tmp_path, model))
    assert result.ok, result.errors
    assert [n.op_type for n in result.nodes] == ["MatMul", "Add", "softmax".capitalize(), "LayerNormalization", "ReduceMean"]
    assert result.opset_imports == (("", 17),)
    assert result.initializer_count == 2


def test_onnx_custom_domain_rejected(tmp_path):
    result = inspect_onnx_model(_write(tmp_path, _model(nodes=[_node("MatMul", "com.evil.plugin")])))
    assert not result.ok
    assert any("custom domain" in e for e in result.errors)
    result = inspect_onnx_model(_write(tmp_path, _model(nodes=[_node("MatMul")], opset_domain="com.evil")))
    assert not result.ok


def test_onnx_disallowed_op_rejected(tmp_path):
    result = inspect_onnx_model(_write(tmp_path, _model(nodes=[_node("TfIdfVectorizer")])))
    assert not result.ok
    assert any("allowlist" in e for e in result.errors)


@pytest.mark.parametrize("location", ["../escape.bin", "../../x.bin", "/etc/passwd", "C:\\weights.bin", "sub/../../x"])
def test_onnx_external_data_escape_rejected(tmp_path, location):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    model = _model(nodes=[_node("MatMul")], initializers=[_tensor("w", 1, external=location)])
    result = inspect_onnx_model(_write(bundle, model), bundle_dir=bundle)
    assert not result.ok
    assert any("external data" in e for e in result.errors)


def test_onnx_external_data_inside_bundle_allowed(tmp_path):
    model = _model(nodes=[_node("MatMul")], initializers=[_tensor("w", 1, external="weights.bin")])
    result = inspect_onnx_model(_write(tmp_path, model))
    assert result.ok, result.errors
    assert result.external_data == ("weights.bin",)
    strict = inspect_onnx_model(tmp_path / "model.onnx", OnnxOpPolicy(reject_external_data=True))
    assert not strict.ok


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_onnx_non_finite_initializer_rejected(tmp_path, bad):
    for tensor in (
        _tensor("w", 1, floats=[1.0, bad]),
        _tensor("w", 11, floats=[bad]),
        _tensor("w", 1, raw=struct.pack("<ff", 1.0, bad)),
        _tensor("w", 11, raw=struct.pack("<d", bad)),
    ):
        result = inspect_onnx_model(_write(tmp_path, _model(nodes=[_node("Add")], initializers=[tensor])))
        assert not result.ok
        assert any("non-finite" in e for e in result.errors)


def test_onnx_non_finite_in_constant_attribute_rejected(tmp_path):
    attr = _ld(5, _tensor("c", 1, floats=[float("nan")]))
    node = _node("Constant", attrs=_ld(5, attr))
    result = inspect_onnx_model(_write(tmp_path, _model(nodes=[node])))
    assert not result.ok


def test_onnx_malformed_bytes_rejected(tmp_path):
    result = inspect_onnx_model(_write(tmp_path, b"\x3a\xff\xff\xff"))
    assert not result.ok
    result = inspect_onnx_model(tmp_path / "missing.onnx")
    assert not result.ok


def test_onnx_subgraph_ops_inspected(tmp_path):
    inner_graph = _ld(1, _node("CustomEvilOp"))
    attr = _ld(6, inner_graph)
    node = _node("If", attrs=_ld(5, attr))
    result = inspect_onnx_model(_write(tmp_path, _model(nodes=[node])))
    assert not result.ok
    assert any("CustomEvilOp" in e for e in result.errors)


# ---------------------------------------------------------------- verify_bundle


def _good_bundle(tmp_path: Path, private: bytes, *, calibration: bytes = b'{"low": 0.2, "high": 0.8}') -> Path:
    target = tmp_path / "bundle"
    model = _model(nodes=[_node("MatMul"), _node("softmax".capitalize())], initializers=[_tensor("w", 1, floats=[0.1])])
    manifest = _manifest()
    staged = stage_bundle_atomic(target, {"model.onnx": model, "calibration.json": calibration}, manifest)
    signed = sign_manifest(staged, provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    (target / "manifest.json").write_text(json.dumps(signed.to_dict()))
    return target


def test_verify_bundle_happy_path(ed_keys, tmp_path):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private)
    result = verify_bundle(bundle, _ed_keyring(public))
    assert result.ok, result.errors
    assert result.stage == "complete"
    assert result.inspected_models == ("model.onnx",)
    assert result.verified_key_ids == ("creator-ed",)


def test_verify_bundle_signature_failure_aborts_before_model_inspection(ed_keys, tmp_path, monkeypatch):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private)
    calls: list[str] = []
    real = verify_module.onnx_inspect.inspect_onnx_model

    def spy(path, *args, **kwargs):
        calls.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(verify_module.onnx_inspect, "inspect_onnx_model", spy)
    opened: list[str] = []
    real_read = Path.read_bytes

    def read_spy(self):
        opened.append(self.name)
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", read_spy)

    raw = json.loads((bundle / "manifest.json").read_text())
    raw["stat_block"]["n_samples"] = 1
    (bundle / "manifest.json").write_text(json.dumps(raw))
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok
    assert result.stage == "signatures"
    assert calls == []
    assert "model.onnx" not in opened
    assert "calibration.json" not in opened

    # unsigned bundle is rejected at the same stage
    raw["signatures"] = []
    (bundle / "manifest.json").write_text(json.dumps(raw))
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok and result.stage == "signatures" and calls == []


def test_verify_bundle_order_artifact_type_before_files(ed_keys, tmp_path, monkeypatch):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private)
    manifest = BundleManifest.from_dict(json.loads((bundle / "manifest.json").read_text()))
    resigned = sign_manifest(
        BundleManifest(**{**manifest.__dict__, "artifact_type": "unknown_contract", "signatures": ()}),
        provider=Ed25519Provider(),
        private_key=private,
        key_id="creator-ed",
    )
    (bundle / "manifest.json").write_text(json.dumps(resigned.to_dict()))
    (bundle / "model.onnx").write_bytes(b"tampered")
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok and result.stage == "artifact_type"


def test_verify_bundle_detects_tampered_file_and_unlisted_file(ed_keys, tmp_path):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private)
    (bundle / "model.onnx").write_bytes((bundle / "model.onnx").read_bytes() + b"\x00")
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok and result.stage == "files"

    bundle2 = _good_bundle(tmp_path / "second", private) if (tmp_path / "second").mkdir() is None else None
    (bundle2 / "extra.bin").write_bytes(b"x")
    result = verify_bundle(bundle2, _ed_keyring(public))
    assert not result.ok and any("not listed" in e for e in result.errors)


def test_verify_bundle_rejects_symlink_file(ed_keys, tmp_path):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private)
    outside = tmp_path / "outside.onnx"
    outside.write_bytes((bundle / "model.onnx").read_bytes())
    (bundle / "model.onnx").unlink()
    (bundle / "model.onnx").symlink_to(outside)
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok and result.stage == "files"


def test_verify_bundle_rejects_non_finite_calibration_and_bad_model(ed_keys, tmp_path):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private, calibration=b'{"low": NaN}')
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok and result.stage == "contents"

    (tmp_path / "b2").mkdir()
    bundle2 = _good_bundle(tmp_path / "b2", private)
    bad_model = _model(nodes=[_node("MatMul", "com.evil")])
    manifest = BundleManifest.from_dict(json.loads((bundle2 / "manifest.json").read_text()))
    unsigned = BundleManifest(**{**manifest.__dict__, "signatures": (), "files": ()})
    staged = stage_bundle_atomic(bundle2, {"model.onnx": bad_model, "calibration.json": b"{}"}, unsigned)
    signed = sign_manifest(staged, provider=Ed25519Provider(), private_key=private, key_id="creator-ed")
    (bundle2 / "manifest.json").write_text(json.dumps(signed.to_dict()))
    result = verify_bundle(bundle2, _ed_keyring(public))
    assert not result.ok and result.stage == "contents"
    assert any("custom domain" in e for e in result.errors)


def test_verify_bundle_rejects_nan_in_manifest(ed_keys, tmp_path):
    private, public = ed_keys
    bundle = _good_bundle(tmp_path, private)
    text = (bundle / "manifest.json").read_text().replace('"ece":0.03', '"ece":NaN').replace('"ece": 0.03', '"ece": NaN')
    assert "NaN" in text
    (bundle / "manifest.json").write_text(text)
    result = verify_bundle(bundle, _ed_keyring(public))
    assert not result.ok and result.stage == "manifest"


def test_verify_bundle_missing_manifest(tmp_path):
    tmp_path.joinpath("empty").mkdir()
    result = verify_bundle(tmp_path / "empty", TrustKeyring([]))
    assert not result.ok and result.stage == "manifest"


# ---------------------------------------------------------------- static guard


_UNSAFE_ATTRS = {
    "pickle": {"load", "loads", "unpickler".capitalize()},
    "cPickle": {"load", "loads", "unpickler".capitalize()},
    "_pickle": {"load", "loads", "unpickler".capitalize()},
    "joblib": {"load"},
    "yaml": {"load", "unsafe_load"},
    "torch": {"load"},
    "dill": {"load", "loads"},
    "cloudpickle": {"load", "loads"},
    "marshal": {"load", "loads"},
}


def _weights_only_true(call: ast.Call) -> bool:
    return any(
        kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in call.keywords
    )


def find_unsafe_deserialization(source: str, filename: str = "<src>") -> list[str]:
    tree = ast.parse(source, filename=filename)
    module_alias: dict[str, str] = {}
    function_alias: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _UNSAFE_ATTRS:
                    module_alias[alias.asname or alias.name] = root
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _UNSAFE_ATTRS:
                for alias in node.names:
                    if alias.name in _UNSAFE_ATTRS[root]:
                        function_alias[alias.asname or alias.name] = (root, alias.name)
    findings: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        hit: tuple[str, str] | None = None
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            mod = module_alias.get(fn.value.id)
            if mod and fn.attr in _UNSAFE_ATTRS[mod]:
                hit = (mod, fn.attr)
        elif isinstance(fn, ast.Name) and fn.id in function_alias:
            hit = function_alias[fn.id]
        if hit is None:
            continue
        if hit == ("torch", "load") and _weights_only_true(node):
            continue
        findings.append(f"{filename}:{node.lineno}: {hit[0]}.{hit[1]}")
    return findings


def test_unsafe_deserialization_scanner_catches_both_forms():
    samples = [
        "import pickle\npickle.load(f)\n",
        "import pickle as p\np.loads(b)\n",
        "from pickle import load\nload(f)\n",
        "from pickle import loads as pl\npl(b)\n",
        "import joblib\njoblib.load(p)\n",
        "from joblib import load\nload(p)\n",
        "import yaml\nyaml.load(s)\n",
        "from yaml import unsafe_load\nunsafe_load(s)\n",
        "import torch\ntorch.load(p)\n",
        "from torch import load\nload(p)\n",
        "import torch\ntorch.load(p, weights_only=False)\n",
    ]
    for sample in samples:
        assert find_unsafe_deserialization(sample), sample
    assert not find_unsafe_deserialization("import torch\ntorch.load(p, weights_only=True)\n")
    assert not find_unsafe_deserialization("import yaml\nyaml.safe_load(s)\n")
    assert not find_unsafe_deserialization("import json\njson.load(f)\n")


def test_no_unsafe_deserialization_in_src():
    findings: list[str] = []
    files = sorted(SRC_ROOT.rglob("*.py"))
    assert files
    for path in files:
        findings.extend(find_unsafe_deserialization(path.read_text(encoding="utf-8"), path.relative_to(SRC_ROOT).as_posix()))
    assert not findings, findings
