"""tests for bundle hardening: keyring lifecycle, frozen feature schema, min runner version, webhook dead-letter."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error

import pytest

from hybrid_classifier.bundles.daemon import WebhookDispatcher, create_artifact_server
from hybrid_classifier.bundles.export import ExportError, export_standalone_bundle
from hybrid_classifier.bundles.manifest import (
    BundleManifest,
    FeatureSpec,
    ManifestError,
    TextPreprocessSpec,
)
from hybrid_classifier.bundles.signing import Ed25519Provider, SignatureError, SignaturePolicy, TrustKeyring
from hybrid_classifier.bundles.transposition import BundleScorer, FeatureSchemaError
from hybrid_classifier.bundles.verify import verify_bundle

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
UNSIGNED = SignaturePolicy(allow_unsigned=True)
LINEAR = ("linear_classifier",)

SCHEMA = [
    {"name": "alpha", "dtype": "float"},
    {"name": "beta", "dtype": "int", "min_value": 0, "max_value": 10},
]


def _cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    env.pop("PYTHONWARNINGS", None)
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    work = tmp_path_factory.mktemp("trained_hardening")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hybrid_classifier.cli.main",
            "train",
            "--config",
            str(REPO / "examples" / "hybrid-classifier.toml"),
            "--classifier",
            "rco_concepts",
            "--input",
            str(REPO / "examples" / "rco_concepts.labeled.jsonl"),
        ],
        cwd=str(work),
        env=dict(os.environ, PYTHONPATH=str(SRC)),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return work / "artifacts" / "rco_concepts" / "v0001"


@pytest.fixture()
def bundle(trained, tmp_path):
    out = tmp_path / "bundle_unsigned"
    export_standalone_bundle(trained, out, target="cpu", license_id="Apache-2.0")
    return out


def _rows(bundle_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (bundle_dir / "parity_fixtures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _signed(trained: Path, dest: Path, key_id: str = "creator-a", **kwargs) -> tuple[Path, bytes]:
    pytest.importorskip("cryptography")
    private_key, public_key = Ed25519Provider.generate_keypair()
    key_path = dest.parent / f"{dest.name}.key"
    key_path.write_bytes(private_key)
    export_standalone_bundle(
        trained,
        dest,
        target="cpu",
        license_id="Apache-2.0",
        signing_key=str(key_path),
        key_id=key_id,
        **kwargs,
    )
    return dest, public_key


def _keyring(path: Path, key_id: str, public_key: bytes, **lifecycle) -> Path:
    entry = {"key_id": key_id, "alg": "ed25519", "pubkey_b64": base64.b64encode(public_key).decode("ascii")}
    entry.update(lifecycle)
    path.write_text(json.dumps({"keys": [entry]}), encoding="utf-8")
    return path


def _resign_with_manifest_edit(bundle_dir: Path, edit) -> None:
    """edit manifest.json of an unsigned bundle in place."""

    path = bundle_dir / "manifest.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    edit(raw)
    path.write_text(json.dumps(raw, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- keyring rotation and revocation


def test_simple_keyring_defaults_to_active(trained, tmp_path):
    bundle_dir, public_key = _signed(trained, tmp_path / "signed")
    keyring = _keyring(tmp_path / "keys.json", "creator-a", public_key)
    anchors = TrustKeyring.from_file(keyring)
    anchor = anchors.get("creator-a")
    assert anchor is not None and anchor.status == "active" and anchor.not_after is None
    result = verify_bundle(bundle_dir, keyring, allowed_artifact_types=LINEAR)
    assert result.ok, result.errors
    assert result.warnings == []


def test_revoked_key_fails_closed_with_reason(trained, tmp_path):
    bundle_dir, public_key = _signed(trained, tmp_path / "signed")
    keyring = _keyring(
        tmp_path / "keys.json", "creator-a", public_key, status="revoked", revocation_reason="private key exposed"
    )
    result = verify_bundle(bundle_dir, keyring, allowed_artifact_types=LINEAR)
    assert not result.ok
    assert result.stage == "signatures"
    joined = " ".join(result.errors)
    assert "creator-a" in joined and "revoked" in joined and "private key exposed" in joined


def test_expired_not_after_fails_closed(trained, tmp_path):
    bundle_dir, public_key = _signed(trained, tmp_path / "signed")
    keyring = _keyring(tmp_path / "keys.json", "creator-a", public_key, not_after="2020-01-01T00:00:00Z")
    result = verify_bundle(bundle_dir, keyring, allowed_artifact_types=LINEAR)
    assert not result.ok
    assert "creator-a" in " ".join(result.errors) and "expired" in " ".join(result.errors)

    future = _keyring(tmp_path / "future.json", "creator-a", public_key, not_after="2999-01-01T00:00:00+00:00")
    assert verify_bundle(bundle_dir, future, allowed_artifact_types=LINEAR).ok


def test_deprecated_key_verifies_with_structured_warning(trained, tmp_path):
    bundle_dir, public_key = _signed(trained, tmp_path / "signed")
    keyring = _keyring(tmp_path / "keys.json", "creator-a", public_key, status="deprecated")
    result = verify_bundle(bundle_dir, keyring, allowed_artifact_types=LINEAR)
    assert result.ok, result.errors
    assert len(result.warnings) == 1
    assert result.warnings[0]["code"] == "deprecated_key"
    assert result.warnings[0]["key_id"] == "creator-a"
    assert result.to_dict()["warnings"] == result.warnings

    expired = _keyring(
        tmp_path / "expired.json", "creator-a", public_key, status="deprecated", not_after="2020-01-01T00:00:00Z"
    )
    assert not verify_bundle(bundle_dir, expired, allowed_artifact_types=LINEAR).ok


def test_revoked_key_cli_score_exits_3(trained, tmp_path):
    bundle_dir, public_key = _signed(trained, tmp_path / "signed")
    keyring = _keyring(tmp_path / "keys.json", "creator-a", public_key, status="revoked")
    row = _rows(bundle_dir)[0]
    proc = _cli(
        "bundle", "score", str(bundle_dir), "--keyring", str(keyring), "--features", json.dumps(row["features"])
    )
    assert proc.returncode == 3, proc.stderr
    assert "revoked" in proc.stderr


@pytest.mark.parametrize(
    "lifecycle",
    [{"status": "retired"}, {"not_after": "yesterday"}, {"not_after": "2026-01-01T00:00:00"}],
)
def test_bad_keyring_lifecycle_fields_rejected(lifecycle):
    entry = {"key_id": "k", "alg": "ed25519", "pubkey_b64": base64.b64encode(b"0" * 32).decode("ascii")}
    entry.update(lifecycle)
    with pytest.raises(SignatureError):
        TrustKeyring.from_dict({"keys": [entry]})


# ---------------------------------------------------------------- frozen feature schema and text preprocessing


def _schema_bundle(trained: Path, dest: Path) -> Path:
    export_standalone_bundle(trained, dest, target="cpu", license_id="Apache-2.0", feature_schema=SCHEMA)
    return dest


def test_feature_schema_and_text_preprocess_roundtrip(trained, tmp_path):
    preprocess = {
        "unicode_norm": "NFKC",
        "lowercase": True,
        "max_length": 256,
        "truncation": "end",
        "pooling": "mean",
        "l2_normalize": True,
    }
    out = tmp_path / "schema"
    export_standalone_bundle(
        trained,
        out,
        target="cpu",
        license_id="Apache-2.0",
        feature_schema=[FeatureSpec("alpha"), {"name": "beta", "dtype": "int", "nullable": True}],
        text_preprocess=preprocess,
        min_runner_version="0.0.1",
    )
    raw = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [spec["name"] for spec in raw["feature_schema"]] == ["alpha", "beta"]
    assert raw["feature_schema"][1] == {"name": "beta", "dtype": "int", "nullable": True}
    assert raw["text_preprocess"] == preprocess
    manifest = BundleManifest.from_dict(raw)
    assert manifest.text_preprocess == TextPreprocessSpec(**preprocess)
    assert manifest.to_dict()["text_preprocess"] == preprocess
    result = verify_bundle(out, TrustKeyring([]), policy=UNSIGNED, allowed_artifact_types=("linear_classifier",))
    assert result.ok, result.errors


def test_plain_bundle_manifest_has_no_hardening_fields(bundle):
    raw = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert "feature_schema" not in raw and "text_preprocess" not in raw and "min_runner_version" not in raw


@pytest.mark.parametrize(
    "kwargs",
    [
        {"feature_schema": [{"name": "a", "dtype": "decimal"}]},
        {"feature_schema": [{"name": "a"}, {"name": "a"}]},
        {"feature_schema": []},
        {"text_preprocess": {"unicode_norm": "UTF8"}},
        {"text_preprocess": {"pooling": "sum"}},
        {"text_preprocess": {"max_length": 0}},
        {"min_runner_version": "not-a-version"},
    ],
)
def test_export_rejects_invalid_hardening_fields(trained, tmp_path, kwargs):
    with pytest.raises((ExportError, ManifestError)):
        export_standalone_bundle(trained, tmp_path / "bad", target="cpu", **kwargs)


def test_verify_rejects_invalid_feature_schema_on_load(bundle):
    _resign_with_manifest_edit(bundle, lambda raw: raw.__setitem__("feature_schema", [{"name": "a", "dtype": "x"}]))
    result = verify_bundle(bundle, TrustKeyring([]), policy=UNSIGNED, allowed_artifact_types=("linear_classifier",))
    assert not result.ok and result.stage == "manifest"


def test_named_features_extracted_in_schema_order(trained, tmp_path):
    plain = tmp_path / "plain"
    export_standalone_bundle(trained, plain, target="cpu", license_id="Apache-2.0")
    rows = _rows(plain)
    dims = len(rows[0]["features"])
    schema = [{"name": f"f{i}", "dtype": "float"} for i in range(dims)]
    out = _schema_bundle_custom(trained, tmp_path / "schema", schema)
    scorer = BundleScorer.open(out, TrustKeyring([]), policy=UNSIGNED)
    plain_scorer = BundleScorer.open(plain, TrustKeyring([]), policy=UNSIGNED)
    for row in rows:
        values = row["features"]
        named = {f"f{i}": values[i] for i in reversed(range(dims))}
        expected = plain_scorer.score(values, operating_profile=row["operating_profile"])
        got_named = scorer.score({"features": named}, operating_profile=row["operating_profile"])
        got_positional = scorer.score(values, operating_profile=row["operating_profile"])
        assert got_named.decision == expected.decision
        assert got_named.calibrated_scores == pytest.approx(expected.calibrated_scores)
        assert got_positional.calibrated_scores == pytest.approx(expected.calibrated_scores)


def _schema_bundle_custom(trained: Path, dest: Path, schema) -> Path:
    export_standalone_bundle(trained, dest, target="cpu", license_id="Apache-2.0", feature_schema=schema)
    return dest


def test_feature_schema_mismatch_fails_closed(trained, tmp_path):
    plain = tmp_path / "plain"
    export_standalone_bundle(trained, plain, target="cpu", license_id="Apache-2.0")
    dims = len(_rows(plain)[0]["features"])
    schema = [{"name": f"f{i}", "dtype": "float"} for i in range(dims)]
    out = _schema_bundle_custom(trained, tmp_path / "schema", schema)
    scorer = BundleScorer.open(out, TrustKeyring([]), policy=UNSIGNED)
    full = {f"f{i}": 0.1 for i in range(dims)}

    missing = dict(full)
    missing.pop("f0")
    extra = dict(full, zz_extra=1.0)
    wrong = dict(full, f0="text")
    for bad in ({"features": missing}, {"features": extra}, {"features": wrong}, [0.1] * (dims + 1)):
        with pytest.raises(FeatureSchemaError):
            scorer.score(bad)

    proc = _cli("bundle", "gate", str(out), "--allow-unsigned", "--features", json.dumps({"features": missing}))
    assert proc.returncode == 4, proc.stderr
    assert "missing" in proc.stderr


def test_daemon_feature_schema_mismatch_returns_400(trained, tmp_path):
    import urllib.request

    plain = tmp_path / "plain"
    export_standalone_bundle(trained, plain, target="cpu", license_id="Apache-2.0")
    dims = len(_rows(plain)[0]["features"])
    schema = [{"name": f"f{i}", "dtype": "float"} for i in range(dims)]
    out = _schema_bundle_custom(trained, tmp_path / "schema", schema)
    server = create_artifact_server(out, keyring=TrustKeyring([]), policy=UNSIGNED, host="127.0.0.1", port=0)
    import threading

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        body = json.dumps({"features": {"f0": 0.1}}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/score", data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with pytest.raises(urllib.error.HTTPError) as info:
            urllib.request.urlopen(req, timeout=5)
        assert info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- minimum runner version


def test_min_runner_version_pass_fail_and_malformed(trained, tmp_path):
    ok_dir = tmp_path / "ok"
    export_standalone_bundle(trained, ok_dir, target="cpu", license_id="Apache-2.0", min_runner_version="0.0.1")
    result = verify_bundle(
        ok_dir, TrustKeyring([]), policy=UNSIGNED, allowed_artifact_types=("linear_classifier",), runner_version="0.3.0"
    )
    assert result.ok, result.errors

    new_dir = tmp_path / "needs_newer"
    export_standalone_bundle(trained, new_dir, target="cpu", license_id="Apache-2.0", min_runner_version="9.0.0")
    result = verify_bundle(
        new_dir, TrustKeyring([]), policy=UNSIGNED, allowed_artifact_types=("linear_classifier",), runner_version="0.3.0"
    )
    assert not result.ok and result.stage == "runner_version"
    assert "9.0.0" in result.errors[0] and "0.3.0" in result.errors[0]

    equal = verify_bundle(
        new_dir, TrustKeyring([]), policy=UNSIGNED, allowed_artifact_types=("linear_classifier",), runner_version="9.0.0"
    )
    assert equal.ok, equal.errors

    row = _rows(new_dir)[0]
    proc = _cli("bundle", "score", str(new_dir), "--allow-unsigned", "--features", json.dumps(row["features"]))
    assert proc.returncode == 3, proc.stderr

    bad_dir = tmp_path / "bad_version"
    export_standalone_bundle(trained, bad_dir, target="cpu", license_id="Apache-2.0")
    _resign_with_manifest_edit(bad_dir, lambda raw: raw.__setitem__("min_runner_version", "latest"))
    result = verify_bundle(bad_dir, TrustKeyring([]), policy=UNSIGNED, allowed_artifact_types=("linear_classifier",))
    assert not result.ok and result.stage == "runner_version"
    assert "malformed" in result.errors[0] or "not a valid" in result.errors[0]


# ---------------------------------------------------------------- webhook dead-letter


def _dispatcher_fixture(bundle_dir: Path, dead_letter: Path, **kwargs):
    server = create_artifact_server(bundle_dir, keyring=TrustKeyring([]), policy=UNSIGNED, host="127.0.0.1", port=0)
    handle = server.state.active
    row = next(r for r in _rows(bundle_dir) if r["expected"]["decision"] == "reject")
    dec = handle.scorer.score(row["features"], operating_profile=row["operating_profile"])
    dispatcher = WebhookDispatcher(
        "http://127.0.0.1:9/hook", events=("reject",), dead_letter_path=dead_letter, **kwargs
    )
    return server, handle, row, dec, dispatcher


def test_dead_letter_records_queue_overflow(bundle, tmp_path):
    dead = tmp_path / "dl" / "dead.jsonl"
    server, handle, row, dec, dispatcher = _dispatcher_fixture(bundle, dead, max_queue=1, start_worker=False)
    try:
        raw = {"features": row["features"]}
        assert dispatcher.emit(dec, handle, raw) is True
        assert dispatcher.emit(dec, handle, raw) is False
        records = [json.loads(line) for line in dead.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 1
        record = records[0]
        assert set(record) == {"timestamp", "reason", "status_code", "attempts", "event"}
        assert record["reason"] == "queue_full"
        assert record["status_code"] is None and record["attempts"] == 0
        assert record["event"]["event"] == "reject"
        assert "input" not in record["event"] and record["event"]["input_redacted"] is True
    finally:
        server.server_close()


def test_dead_letter_records_delivery_failure_and_respects_redaction(bundle, tmp_path):
    dead = tmp_path / "dead.jsonl"

    def failing_sender(url, body, headers, timeout_s):
        raise urllib.error.HTTPError(url, 503, "unavailable", {}, None)

    server, handle, row, dec, dispatcher = _dispatcher_fixture(
        bundle, dead, sender=failing_sender, redact_input=False
    )
    try:
        raw = {"features": row["features"]}
        assert dispatcher.emit(dec, handle, raw) is True
        assert dispatcher.flush(timeout=5.0)
        records = [json.loads(line) for line in dead.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 1
        assert records[0]["reason"] == "http_error"
        assert records[0]["status_code"] == 503
        assert records[0]["attempts"] == 1
        assert records[0]["event"]["input"] == raw
        assert dispatcher.stats()["failed"] == 1
    finally:
        dispatcher.close()
        server.server_close()


def test_dead_letter_flag_registered_on_serve_help():
    proc = _cli("bundle", "serve", "--help")
    assert proc.returncode == 0, proc.stderr
    assert "--webhook-dead-letter" in proc.stdout
