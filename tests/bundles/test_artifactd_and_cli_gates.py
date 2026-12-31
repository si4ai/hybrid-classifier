"""tests for Wave 3 CLI gates, non-colliding exit codes, and hc-artifactd daemon/webhooks."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from hybrid_classifier.bundles.daemon import (
    WebhookDispatcher,
    compute_webhook_signature,
    create_artifact_server,
    is_loopback_host,
    main as daemon_main,
)
from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.bundles.signing import Ed25519Provider, SignaturePolicy, TrustKeyring
from hybrid_classifier.bundles.transposition import ConsumerPolicy

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
UNSIGNED = SignaturePolicy(allow_unsigned=True)


def _cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    env.pop("PYTHONWARNINGS", None)
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args],
        cwd=str(REPO),
        env=env,
        input=stdin_text,
        capture_output=True,
        text=True,
    )


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    work = tmp_path_factory.mktemp("trained_w3")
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
    export_standalone_bundle(trained, out, target="cpu", license_id="LicenseRef-creator")
    return out


def _fixtures_by_decision(bundle_dir: Path) -> dict[str, dict]:
    rows = [
        json.loads(line)
        for line in (bundle_dir / "parity_fixtures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_decision: dict[str, dict] = {}
    for row in rows:
        by_decision.setdefault(row["expected"]["decision"], row)
    assert set(by_decision) == {"accept", "reject", "gray"}
    return by_decision


def _make_signed_bundle(
    trained: Path,
    dest: Path,
    private_key: bytes,
    key_id: str,
    *,
    license_id: str = "LicenseRef-v1",
) -> Path:
    key_path = dest.parent / f"{dest.name}_{key_id}.key"
    key_path.write_bytes(private_key)
    export_standalone_bundle(
        trained,
        dest,
        target="cpu",
        license_id=license_id,
        signing_key=str(key_path),
        key_id=key_id,
    )
    return dest


def _write_keyring(path: Path, key_id: str, public_key: bytes) -> Path:
    payload = {
        "keys": [
            {
                "key_id": key_id,
                "alg": "ed25519",
                "pubkey_b64": base64.b64encode(public_key).decode("ascii"),
            }
        ]
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------- CLI gates & exit codes


def test_cli_gate_and_score_non_colliding_exit_codes(bundle, tmp_path):
    by_decision = _fixtures_by_decision(bundle)
    expected = {"accept": 0, "reject": 1, "gray": 2}

    for kind, row in by_decision.items():
        # hc bundle gate with --bundle and piped stdin
        stdin_payload = json.dumps({"features": row["features"]})
        proc = _cli(
            "bundle",
            "gate",
            "--bundle",
            str(bundle),
            "--allow-unsigned",
            "--profile",
            row["operating_profile"],
            "--format",
            "json",
            stdin_text=stdin_payload,
        )
        assert proc.returncode == expected[kind], (kind, proc.stdout, proc.stderr)
        assert json.loads(proc.stdout)["decision"] == kind
        assert "error" not in proc.stderr

        # hc bundle score matches 0/1/2
        proc_s = _cli(
            "bundle",
            "score",
            str(bundle),
            "--allow-unsigned",
            "--features",
            json.dumps(row["features"]),
            "--profile",
            row["operating_profile"],
            "--format",
            "jsonl",
        )
        assert proc_s.returncode == expected[kind], (kind, proc_s.stdout, proc_s.stderr)
        assert json.loads(proc_s.stdout)["decision"] == kind

    # --gray-exit-code and --fail-on-gray
    gray_row = by_decision["gray"]
    proc_custom = _cli(
        "bundle",
        "gate",
        str(bundle),
        "--allow-unsigned",
        "--features",
        json.dumps(gray_row["features"]),
        "--profile",
        gray_row["operating_profile"],
        "--gray-exit-code",
        "5",
        "--format",
        "md",
    )
    assert proc_custom.returncode == 5
    assert "| gray |" in proc_custom.stdout

    proc_fail_gray = _cli(
        "bundle",
        "gate",
        str(bundle),
        "--allow-unsigned",
        "--features",
        json.dumps(gray_row["features"]),
        "--profile",
        gray_row["operating_profile"],
        "--fail-on-gray",
    )
    assert proc_fail_gray.returncode == 1

    # exit 3: verification / trust / signature error (unsigned without --allow-unsigned)
    for subcmd in ("gate", "score"):
        proc_trust = _cli(
            "bundle",
            subcmd,
            str(bundle),
            "--features",
            json.dumps(gray_row["features"]),
        )
        assert proc_trust.returncode == 3, (subcmd, proc_trust.stderr)
        assert proc_trust.stdout == ""
        assert "error" in proc_trust.stderr

    # exit 3: tampered file digest
    tampered = tmp_path / "tampered"
    import shutil

    shutil.copytree(bundle, tampered)
    (tampered / "calibration.json").write_text("{}", encoding="utf-8")
    proc_tamper = _cli(
        "bundle",
        "gate",
        "--bundle",
        str(tampered),
        "--allow-unsigned",
        "--features",
        json.dumps(gray_row["features"]),
    )
    assert proc_tamper.returncode == 3
    assert "error" in proc_tamper.stderr

    # exit 4: runtime / input / CLI usage error (wrong feature dim, bad JSON, missing input)
    for subcmd in ("gate", "score"):
        proc_dim = _cli(
            "bundle",
            subcmd,
            str(bundle),
            "--allow-unsigned",
            "--features",
            "[1, 2]",
        )
        assert proc_dim.returncode == 4, (subcmd, proc_dim.stderr)
        assert proc_dim.stdout == ""
        assert "error" in proc_dim.stderr

    proc_bad_json = _cli(
        "bundle",
        "gate",
        "--bundle",
        str(bundle),
        "--allow-unsigned",
        "--input",
        "-",
        stdin_text="{not valid json",
    )
    assert proc_bad_json.returncode == 4
    assert "error" in proc_bad_json.stderr

    proc_no_input = _cli(
        "bundle",
        "gate",
        "--bundle",
        str(bundle),
        "--allow-unsigned",
        stdin_text="",
    )
    assert proc_no_input.returncode == 4


def test_cli_gate_with_signed_bundle_and_keyring_alias(trained, tmp_path):
    pytest.importorskip("cryptography")
    private, public = Ed25519Provider.generate_keypair()
    signed = _make_signed_bundle(trained, tmp_path / "signed_gate", private, "creator-k1")
    keyring_path = _write_keyring(tmp_path / "keyring.json", "creator-k1", public)
    by_decision = _fixtures_by_decision(signed)

    in_file = tmp_path / "rows.jsonl"
    in_file.write_text(json.dumps({"features": by_decision["accept"]["features"]}) + "\n", encoding="utf-8")

    proc = _cli(
        "bundle",
        "gate",
        "--bundle",
        str(signed),
        "--keyring",
        str(keyring_path),
        "--input",
        str(in_file),
        "--profile",
        by_decision["accept"]["operating_profile"],
        "--format",
        "json",
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["decision"] == "accept"


# ---------------------------------------------------------------- hc-artifactd loopback guard & help


def test_daemon_loopback_guard_and_help(bundle, capsys):
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("0.0.0.0") is False
    assert is_loopback_host("192.168.1.50") is False

    with pytest.raises(ValueError, match="allow-non-local"):
        create_artifact_server(
            bundle,
            keyring=TrustKeyring([]),
            policy=UNSIGNED,
            host="0.0.0.0",
            port=0,
            allow_non_local=False,
        )

    assert daemon_main(["--help"]) == 0
    help_out = capsys.readouterr().out
    assert "--allow-non-local" in help_out
    assert "--reload-token" in help_out
    assert "--webhook-url" in help_out

    rc = daemon_main([str(bundle), "--allow-unsigned", "--host", "0.0.0.0", "--port", "0"])
    assert rc == 4
    err_out = capsys.readouterr().err
    assert "allow-non-local" in err_out


# ---------------------------------------------------------------- live HTTP server: /health, /info, /score, /reload


def test_artifactd_http_endpoints_reload_rollback_and_token(trained, tmp_path):
    pytest.importorskip("cryptography")
    private, public = Ed25519Provider.generate_keypair()
    keyring_path = _write_keyring(tmp_path / "trust.json", "creator-1", public)
    keyring = TrustKeyring.from_file(keyring_path)
    strict_policy = SignaturePolicy(allow_unsigned=False)

    bundle_v1 = _make_signed_bundle(trained, tmp_path / "signed_v1", private, "creator-1", license_id="LicenseRef-v1")
    bundle_v2 = _make_signed_bundle(trained, tmp_path / "signed_v2", private, "creator-1", license_id="LicenseRef-v2")
    unsigned_bad = tmp_path / "unsigned_bad"
    export_standalone_bundle(trained, unsigned_bad, target="cpu", license_id="LicenseRef-unsigned")

    tampered_v2 = tmp_path / "tampered_v2"
    import shutil

    shutil.copytree(bundle_v2, tampered_v2)
    (tampered_v2 / "head_linear.json").write_text("{}", encoding="utf-8")

    by_decision = _fixtures_by_decision(bundle_v1)

    server = create_artifact_server(
        bundle_v1,
        keyring=keyring,
        policy=strict_policy,
        consumer_policy=ConsumerPolicy(require_provider="cpu"),
        host="127.0.0.1",
        port=0,
        max_body_bytes=4096,
        reload_token="top-secret-reload",
    )
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # GET /health
        status, _, body = _http_request(f"{base_url}/health")
        assert status == 200
        health1 = json.loads(body)
        assert health1["status"] == "ok"
        assert health1["provider"] == "cpu"
        assert health1["runtime_used"] == "blas_linear"
        assert health1["schema_version"]
        assert health1["artifact_version"] == "v0001"
        assert health1["loaded_at"].endswith("Z")
        assert health1["generation"] == 1
        bundle_id_v1 = health1["bundle_id"]

        # GET /info
        status, _, body = _http_request(f"{base_url}/info")
        assert status == 200
        info1 = json.loads(body)
        assert info1["manifest"]["license"]["identifier"] == "LicenseRef-v1"
        assert "stat_block" in info1
        assert info1["operating_profile"] == "balanced"

        # POST /score single item (json, md, jsonl)
        acc = by_decision["accept"]
        score_body = json.dumps({"features": acc["features"], "profile": acc["operating_profile"]}).encode("utf-8")
        status, _, body = _http_request(
            f"{base_url}/score",
            method="POST",
            body=score_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        dec = json.loads(body)
        assert dec["decision"] == "accept"
        assert dec["runtime_used"] == "blas_linear"

        status, _, body = _http_request(
            f"{base_url}/score?format=md",
            method="POST",
            body=score_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert "| accept |" in body.decode("utf-8")

        status, _, body = _http_request(
            f"{base_url}/score?format=jsonl",
            method="POST",
            body=score_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert json.loads(body.decode("utf-8"))["decision"] == "accept"

        # POST /score batch
        batch_body = json.dumps(
            {
                "items": [
                    {"features": by_decision["accept"]["features"], "profile": by_decision["accept"]["operating_profile"]},
                    {"features": by_decision["reject"]["features"], "profile": by_decision["reject"]["operating_profile"]},
                    {"features": by_decision["gray"]["features"], "profile": by_decision["gray"]["operating_profile"]},
                ]
            }
        ).encode("utf-8")
        status, _, body = _http_request(
            f"{base_url}/score",
            method="POST",
            body=batch_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        batch_out = json.loads(body)
        assert [row["decision"] for row in batch_out] == ["accept", "reject", "gray"]

        # POST /score body size cap -> 413
        oversized = b"x" * 5000
        status, _, body = _http_request(
            f"{base_url}/score",
            method="POST",
            body=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert status == 413
        assert json.loads(body)["max_body_bytes"] == 4096

        # POST /reload auth checks: missing -> 401, wrong -> 403
        reload_v2_body = json.dumps({"bundle_path": str(bundle_v2)}).encode("utf-8")
        status, _, _ = _http_request(f"{base_url}/reload", method="POST", body=reload_v2_body)
        assert status == 401

        status, _, _ = _http_request(
            f"{base_url}/reload",
            method="POST",
            body=reload_v2_body,
            headers={"X-Reload-Token": "wrong-token"},
        )
        assert status == 403

        # POST /reload atomic swap to valid signed bundle_v2 -> 200
        status, _, body = _http_request(
            f"{base_url}/reload",
            method="POST",
            body=reload_v2_body,
            headers={"X-Reload-Token": "top-secret-reload", "Content-Type": "application/json"},
        )
        assert status == 200
        rel = json.loads(body)
        assert rel["status"] == "reloaded"
        assert rel["previous_bundle_id"] == bundle_id_v1
        assert rel["bundle_id"] != bundle_id_v1
        assert rel["generation"] == 2
        bundle_id_v2 = rel["bundle_id"]

        status, _, body = _http_request(f"{base_url}/info")
        assert json.loads(body)["manifest"]["license"]["identifier"] == "LicenseRef-v2"

        # POST /reload rollback on unsigned bundle -> 422, v2 stays active
        for bad_path in (unsigned_bad, tampered_v2):
            bad_reload = json.dumps({"bundle_path": str(bad_path)}).encode("utf-8")
            status, _, body = _http_request(
                f"{base_url}/reload",
                method="POST",
                body=bad_reload,
                headers={"X-Reload-Token": "top-secret-reload", "Content-Type": "application/json"},
            )
            assert status == 422
            rb = json.loads(body)
            assert rb["status"] == "rollback"
            assert rb["active_bundle_id"] == bundle_id_v2

        # previous verified bundle still serves normally after failed reloads
        status, _, body = _http_request(f"{base_url}/health")
        assert status == 200
        assert json.loads(body)["bundle_id"] == bundle_id_v2
        assert json.loads(body)["generation"] == 2

        status, _, body = _http_request(
            f"{base_url}/score",
            method="POST",
            body=score_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        assert json.loads(body)["decision"] == "accept"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------- webhooks: HMAC, redaction, filtering, backpressure


def test_artifactd_webhook_hmac_redaction_and_filtering(bundle):
    by_decision = _fixtures_by_decision(bundle)
    received: list[tuple[dict[str, str], bytes]] = []
    got_two = threading.Event()

    class _Receiver(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received.append(({k.lower(): v for k, v in self.headers.items()}, raw))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            if len(received) >= 2:
                got_two.set()

    hook_server = ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
    hook_port = hook_server.server_address[1]
    hook_thread = threading.Thread(target=hook_server.serve_forever, daemon=True)
    hook_thread.start()

    secret = "whsec-test-signing-key"
    webhook = WebhookDispatcher(
        f"http://127.0.0.1:{hook_port}/events",
        secret=secret,
        events=("reject", "gray"),
        timeout_s=2.0,
        max_queue=16,
        redact_input=True,
    )
    server = create_artifact_server(
        bundle,
        keyring=TrustKeyring([]),
        policy=UNSIGNED,
        host="127.0.0.1",
        port=0,
        webhook=webhook,
    )
    srv_port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        # send accept, reject, gray; only reject and gray should trigger webhooks
        for kind in ("accept", "reject", "gray"):
            row = by_decision[kind]
            req_body = json.dumps({"features": row["features"], "profile": row["operating_profile"]}).encode("utf-8")
            status, _, _ = _http_request(
                f"http://127.0.0.1:{srv_port}/score",
                method="POST",
                body=req_body,
                headers={"Content-Type": "application/json"},
            )
            assert status == 200

        assert got_two.wait(timeout=5.0), f"expected 2 webhook events, got {len(received)}"
        assert webhook.flush(timeout=5.0)
        assert len(received) == 2

        events_seen = []
        for headers, raw_body in received:
            expected_sig = compute_webhook_signature(secret, raw_body)
            assert headers.get("x-hc-signature") == expected_sig
            payload = json.loads(raw_body)
            events_seen.append(payload["decision"])
            assert payload["input_redacted"] is True
            assert "input" not in payload
            assert len(payload["input_sha256"]) == 64
            assert payload["bundle_id"]
            assert payload["lineage"]["classifier"] == "rco_concepts"
            assert payload["timestamp"].endswith("Z")
            assert "calibrated_scores" in payload
            assert "band" in payload
        assert events_seen == ["reject", "gray"]

        stats = webhook.stats()
        assert stats["enqueued"] == 2
        assert stats["delivered"] == 2
        assert stats["failed"] == 0
        assert stats["dropped"] == 0
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)
        hook_server.shutdown()
        hook_server.server_close()
        hook_thread.join(timeout=5.0)


def test_webhook_bounded_queue_backpressure_and_opt_out_redaction(bundle):
    by_decision = _fixtures_by_decision(bundle)
    server = create_artifact_server(
        bundle,
        keyring=TrustKeyring([]),
        policy=UNSIGNED,
        host="127.0.0.1",
        port=0,
    )
    try:
        handle = server.state.active
        row = by_decision["reject"]
        dec = handle.scorer.score(row["features"], operating_profile=row["operating_profile"])

        # bounded queue of size 2 with worker paused -> drops newest without blocking
        dispatcher = WebhookDispatcher(
            "http://127.0.0.1:1/never-called",
            events=("reject",),
            max_queue=2,
            redact_input=False,
            start_worker=False,
        )
        t0 = time.monotonic()
        results = [dispatcher.emit(dec, handle, {"features": row["features"]}) for _ in range(5)]
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5
        assert results == [True, True, False, False, False]
        stats = dispatcher.stats()
        assert stats["enqueued"] == 2
        assert stats["dropped"] == 3
        assert stats["queued"] == 2
        assert stats["redact_input"] is False

        # verify opt-out redaction includes raw input
        payload = dispatcher.build_payload(dec, handle, {"features": row["features"]})
        assert payload["input_redacted"] is False
        assert payload["input"] == {"features": row["features"]}
    finally:
        server.server_close()
