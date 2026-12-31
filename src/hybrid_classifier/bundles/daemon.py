"""hc-artifactd: local HTTP daemon and webhook dispatcher for verified standalone bundles.

serves verified bundles over stdlib ThreadingHTTPServer bound strictly to loopback by
default (127.0.0.1). every load and reload verifies signatures, digests, and runtime
compatibility before swapping the active bundle slot atomically, keeping the previous
verified bundle active on any failure.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import queue
import socket
import sys
import threading
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlparse
import urllib.error
import urllib.request

from hybrid_classifier.bundles.manifest import (
    BundleError,
    BundlePathError,
    ManifestError,
    NonFiniteFloatError,
    loads_strict_json,
)
from hybrid_classifier.bundles.onnx_inspect import OnnxInspectionError
from hybrid_classifier.bundles.signing import SignatureError, SignaturePolicy, TrustKeyring
from hybrid_classifier.bundles.transposition import (
    DECISIONS,
    LINEAR_HEAD_FILE,
    BundleScorer,
    BundleVerificationFailed,
    CanonicalDecision,
    ConsumerPolicy,
    LoadedBundle,
    TranspositionError,
    format_decision,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766
DEFAULT_MAX_BODY_BYTES = 1048576
DEFAULT_WEBHOOK_EVENTS = ("reject", "gray")
DEFAULT_WEBHOOK_TIMEOUT_S = 2.0
DEFAULT_WEBHOOK_MAX_QUEUE = 256

EXIT_VERIFY_ERROR = 3
EXIT_RUNTIME_ERROR = 4

DAEMON_DESCRIPTION = (
    "Run hc-artifactd, a local HTTP daemon for verified standalone bundles. "
    "binds strictly to 127.0.0.1 by default; non-loopback hosts require --allow-non-local. "
    "verifies manifest signatures, file digests, and runtime compatibility before serving. "
    "Endpoints: GET /health, GET /info, POST /score (single item or batch, enforces "
    "--max-body-bytes), POST /reload (atomic verified swap with rollback on failure, "
    "optional --reload-token guard). Optional webhook mode dispatches bounded, non-blocking "
    "HMAC-SHA256 signed events with raw input redacted by default. "
    "Exit codes: 0 clean shutdown, 3 bundle verification or trust error, 4 runtime or usage error."
)


def is_loopback_host(host: str) -> bool:
    """return true when host is a loopback address or localhost."""

    cleaned = host.strip().lower()
    if cleaned in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _make_bundle_id(loaded: LoadedBundle) -> str:
    manifest = loaded.manifest
    return f"{manifest.classifier}@{manifest.artifact_version}:{loaded.artifact_digest[:12]}"


def _validate_runtime_ready(scorer: BundleScorer, operating_profile: str) -> None:
    """verify profile and runtime assets are loadable before activating a bundle."""

    profiles = scorer.loaded.calibration.get("profiles") or {}
    if operating_profile not in profiles:
        raise TranspositionError(
            f"unknown operating profile {operating_profile!r}; bundle has {sorted(profiles)}"
        )
    if scorer.adapter.runtime_name == "blas_linear":
        head_path = scorer.loaded.bundle_dir / LINEAR_HEAD_FILE
        if not head_path.is_file():
            raise TranspositionError(f"bundle missing {LINEAR_HEAD_FILE}")
        head = loads_strict_json(head_path.read_bytes())
        if not isinstance(head, Mapping) or "type" not in head or "labels" not in head:
            raise TranspositionError(f"invalid {LINEAR_HEAD_FILE} schema")


@dataclass(frozen=True)
class ActiveBundleHandle:
    """immutable snapshot of one verified, active bundle handle."""

    bundle_dir: Path
    bundle_id: str
    scorer: BundleScorer
    loaded: LoadedBundle
    loaded_at: str
    provider: str
    runtime_used: str
    operating_profile: str
    generation: int

    def health_dict(self) -> dict[str, Any]:
        manifest = self.loaded.manifest
        return {
            "status": "ok",
            "bundle_id": self.bundle_id,
            "classifier": manifest.classifier,
            "artifact_version": manifest.artifact_version,
            "schema_version": manifest.schema_version,
            "artifact_digest": self.loaded.artifact_digest,
            "loaded_at": self.loaded_at,
            "provider": self.provider,
            "runtime_used": self.runtime_used,
            "generation": self.generation,
        }

    def info_dict(self, webhook_stats: Mapping[str, Any] | None = None) -> dict[str, Any]:
        manifest = self.loaded.manifest
        return {
            "bundle_id": self.bundle_id,
            "bundle_dir": str(self.bundle_dir),
            "loaded_at": self.loaded_at,
            "provider": self.provider,
            "runtime_used": self.runtime_used,
            "operating_profile": self.operating_profile,
            "generation": self.generation,
            "manifest": manifest.to_dict(),
            "stat_block": manifest.stat_block.to_dict(),
            "webhook": dict(webhook_stats) if webhook_stats is not None else {"enabled": False},
        }


class ArtifactDaemonState:
    """thread-safe active bundle holder with verify-before-load and atomic rollback."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        keyring: Any,
        policy: SignaturePolicy,
        consumer_policy: ConsumerPolicy,
        runtime: str | None = None,
        operating_profile: str = "balanced",
        providers: Mapping[str, Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._keyring = keyring
        self._policy = policy
        self._consumer_policy = consumer_policy
        self._runtime = runtime
        self._providers = providers
        self._generation = 0
        self._active = self._stage_bundle(
            Path(bundle_dir),
            operating_profile=operating_profile,
            next_generation=1,
        )
        self._generation = 1

    def _stage_bundle(
        self,
        bundle_dir: Path,
        *,
        operating_profile: str,
        next_generation: int,
    ) -> ActiveBundleHandle:
        scorer = BundleScorer.open(
            bundle_dir,
            self._keyring,
            policy=self._policy,
            consumer_policy=self._consumer_policy,
            runtime=self._runtime,
            providers=self._providers,
        )
        _validate_runtime_ready(scorer, operating_profile)
        loaded = scorer.loaded
        return ActiveBundleHandle(
            bundle_dir=loaded.bundle_dir,
            bundle_id=_make_bundle_id(loaded),
            scorer=scorer,
            loaded=loaded,
            loaded_at=_utc_now_iso(),
            provider=scorer.adapter.provider,
            runtime_used=scorer.adapter.runtime_name,
            operating_profile=operating_profile,
            generation=next_generation,
        )

    @property
    def active(self) -> ActiveBundleHandle:
        with self._lock:
            return self._active

    def reload(
        self,
        bundle_path: str | Path | None = None,
        *,
        operating_profile: str | None = None,
    ) -> dict[str, Any]:
        """verify and stage candidate bundle, then swap atomically; rollback on any error."""

        with self._lock:
            current = self._active
            target_dir = Path(bundle_path) if bundle_path else current.bundle_dir
            target_profile = operating_profile or current.operating_profile
            next_gen = self._generation + 1

        # stage outside lock so concurrent /score calls never stall during verification
        candidate = self._stage_bundle(
            target_dir,
            operating_profile=target_profile,
            next_generation=next_gen,
        )

        with self._lock:
            previous_id = self._active.bundle_id
            self._generation += 1
            final_handle = ActiveBundleHandle(
                bundle_dir=candidate.bundle_dir,
                bundle_id=candidate.bundle_id,
                scorer=candidate.scorer,
                loaded=candidate.loaded,
                loaded_at=candidate.loaded_at,
                provider=candidate.provider,
                runtime_used=candidate.runtime_used,
                operating_profile=candidate.operating_profile,
                generation=self._generation,
            )
            self._active = final_handle
            return {
                "status": "reloaded",
                "previous_bundle_id": previous_id,
                "bundle_id": final_handle.bundle_id,
                "artifact_version": final_handle.loaded.manifest.artifact_version,
                "schema_version": final_handle.loaded.manifest.schema_version,
                "provider": final_handle.provider,
                "runtime_used": final_handle.runtime_used,
                "operating_profile": final_handle.operating_profile,
                "loaded_at": final_handle.loaded_at,
                "generation": final_handle.generation,
            }


def compute_webhook_signature(secret: str, body: bytes) -> str:
    """compute HMAC-SHA256 hex signature header value for webhook delivery."""

    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _input_sha256(raw_input: Any) -> str:
    canonical = json.dumps(raw_input, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def parse_webhook_events(spec: str | Sequence[str]) -> tuple[str, ...]:
    """parse comma-separated or sequence webhook event filter."""

    if isinstance(spec, str):
        raw = [part.strip().lower() for part in spec.split(",") if part.strip()]
    else:
        raw = [str(part).strip().lower() for part in spec if str(part).strip()]
    if not raw:
        raise ValueError("webhook events must not be empty")
    invalid = [ev for ev in raw if ev not in DECISIONS]
    if invalid:
        raise ValueError(f"unknown webhook events {invalid}; choose from {DECISIONS}")
    seen: list[str] = []
    for ev in raw:
        if ev not in seen:
            seen.append(ev)
    return tuple(seen)


def _delivery_status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code)
    return int(code) if isinstance(code, int) and not isinstance(code, bool) else None


def _delivery_failure_reason(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return "http_error"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, urllib.error.URLError):
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return "timeout"
        return "connection_error"
    if isinstance(exc, ConnectionError):
        return "connection_error"
    return "delivery_error"


class WebhookDispatcher:
    """bounded, non-blocking webhook dispatcher with HMAC-SHA256 signing and input redaction."""

    def __init__(
        self,
        url: str,
        *,
        secret: str | None = None,
        events: Sequence[str] = DEFAULT_WEBHOOK_EVENTS,
        timeout_s: float = DEFAULT_WEBHOOK_TIMEOUT_S,
        max_queue: int = DEFAULT_WEBHOOK_MAX_QUEUE,
        redact_input: bool = True,
        sender: Callable[[str, bytes, dict[str, str], float], None] | None = None,
        start_worker: bool = True,
        dead_letter_path: str | Path | None = None,
    ) -> None:
        if max_queue < 1:
            raise ValueError("webhook max_queue must be >= 1")
        if timeout_s <= 0:
            raise ValueError("webhook timeout_s must be > 0")
        self.url = url
        self.secret = secret
        self.events = set(parse_webhook_events(events))
        self.timeout_s = float(timeout_s)
        self.max_queue = int(max_queue)
        self.redact_input = bool(redact_input)
        self._sender = sender or self._http_post
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self.max_queue)
        self._stats_lock = threading.Lock()
        self._enqueued = 0
        self._delivered = 0
        self._failed = 0
        self._dropped = 0
        self._closed = False
        self.dead_letter_path = Path(dead_letter_path) if dead_letter_path is not None else None
        self._dead_letter_lock = threading.Lock()
        self._dead_letter_errors = 0
        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(
                target=self._run_worker,
                name="hc-artifactd-webhook",
                daemon=True,
            )
            self._worker.start()

    @staticmethod
    def _http_post(url: str, body: bytes, headers: dict[str, str], timeout_s: float) -> None:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()

    def build_payload(
        self,
        decision: CanonicalDecision,
        handle: ActiveBundleHandle,
        raw_input: Any,
    ) -> dict[str, Any]:
        manifest = handle.loaded.manifest
        payload: dict[str, Any] = {
            "event": decision.decision,
            "decision": decision.decision,
            "calibrated_scores": dict(decision.calibrated_scores),
            "margins": dict(decision.margins),
            "band": dict(decision.label_decisions),
            "operating_profile": decision.operating_profile,
            "bundle_id": handle.bundle_id,
            "artifact_digest": decision.artifact_digest,
            "lineage": {
                "classifier": manifest.classifier,
                "artifact_version": manifest.artifact_version,
                "schema_version": manifest.schema_version,
                "runtime_used": decision.runtime_used,
                "provider": handle.provider,
            },
            "timestamp": _utc_now_iso(),
            "input_sha256": _input_sha256(raw_input),
            "input_redacted": self.redact_input,
        }
        if not self.redact_input:
            payload["input"] = raw_input
        return payload

    def emit(
        self,
        decision: CanonicalDecision,
        handle: ActiveBundleHandle,
        raw_input: Any,
    ) -> bool:
        """enqueue a webhook event if decision matches filter; drop newest on full queue."""

        if decision.decision not in self.events:
            return False
        with self._stats_lock:
            if self._closed:
                return False
        payload = self.build_payload(decision, handle, raw_input)
        try:
            self._queue.put_nowait(payload)
        except queue.Full:
            with self._stats_lock:
                self._dropped += 1
            self._write_dead_letter("queue_full", payload, status_code=None, attempts=0)
            return False
        with self._stats_lock:
            self._enqueued += 1
        return True

    def _deliver_one(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-HC-Event": str(payload.get("event", "")),
        }
        if self.secret:
            headers["X-HC-Signature"] = compute_webhook_signature(self.secret, body)
        try:
            self._sender(self.url, body, headers, self.timeout_s)
        except Exception as exc:
            with self._stats_lock:
                self._failed += 1
            self._write_dead_letter(
                _delivery_failure_reason(exc),
                payload,
                status_code=_delivery_status_code(exc),
                attempts=1,
            )
        else:
            with self._stats_lock:
                self._delivered += 1

    def _write_dead_letter(
        self,
        reason: str,
        payload: Mapping[str, Any],
        *,
        status_code: int | None,
        attempts: int,
    ) -> None:
        """append one redacted JSONL record; never raises into /score or the worker."""

        if self.dead_letter_path is None:
            return
        event = dict(payload)
        if self.redact_input:
            event.pop("input", None)
            event["input_redacted"] = True
        record = {
            "timestamp": _utc_now_iso(),
            "reason": reason,
            "status_code": status_code,
            "attempts": attempts,
            "event": event,
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str) + "\n"
        try:
            with self._dead_letter_lock:
                self.dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.dead_letter_path, "a", encoding="utf-8") as handle:
                    handle.write(line)
        except (OSError, ValueError, TypeError):
            with self._stats_lock:
                self._dead_letter_errors += 1

    def _run_worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._deliver_one(item)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 5.0) -> bool:
        """wait until queued events finish delivering (best effort for shutdown and tests)."""

        done = threading.Event()

        def _wait() -> None:
            self._queue.join()
            done.set()

        waiter = threading.Thread(target=_wait, daemon=True)
        waiter.start()
        return done.wait(timeout)

    def close(self, timeout: float = 5.0) -> None:
        with self._stats_lock:
            if self._closed:
                return
            self._closed = True
        if self._worker is not None:
            try:
                self._queue.put(None, timeout=timeout)
            except queue.Full:
                pass
            self._worker.join(timeout=timeout)

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "enabled": True,
                "dead_letter_path": str(self.dead_letter_path) if self.dead_letter_path is not None else None,
                "dead_letter_errors": self._dead_letter_errors,
                "url": self.url,
                "events": sorted(self.events),
                "max_queue": self.max_queue,
                "queued": self._queue.qsize(),
                "redact_input": self.redact_input,
                "enqueued": self._enqueued,
                "delivered": self._delivered,
                "failed": self._failed,
                "dropped": self._dropped,
            }


class ArtifactHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying verified bundle state, size cap, reload token, and webhooks."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        state: ArtifactDaemonState,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        reload_token: str | None = None,
        webhook: WebhookDispatcher | None = None,
    ) -> None:
        if max_body_bytes < 1:
            raise ValueError("max_body_bytes must be >= 1")
        self.state = state
        self.max_body_bytes = int(max_body_bytes)
        self.reload_token = reload_token
        self.webhook = webhook
        super().__init__(server_address, ArtifactRequestHandler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self.webhook is not None:
                self.webhook.close()


class _PayloadTooLarge(Exception):
    pass


class ArtifactRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for hc-artifactd."""

    server: ArtifactHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json")

    def _read_body_capped(self) -> bytes:
        max_bytes = self.server.max_body_bytes
        raw_len = self.headers.get("Content-Length")
        if raw_len is not None:
            try:
                content_length = int(raw_len)
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if content_length < 0:
                raise ValueError("negative Content-Length header")
            if content_length > max_bytes:
                raise _PayloadTooLarge(f"request body exceeds max_body_bytes ({max_bytes})")
            return self.rfile.read(content_length) if content_length > 0 else b""
        data = self.rfile.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise _PayloadTooLarge(f"request body exceeds max_body_bytes ({max_bytes})")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, self.server.state.active.health_dict())
            return
        if parsed.path == "/info":
            webhook_stats = self.server.webhook.stats() if self.server.webhook is not None else None
            self._send_json(200, self.server.state.active.info_dict(webhook_stats=webhook_stats))
            return
        self._send_json(404, {"error": f"unknown endpoint {parsed.path!r}"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/score":
            self._handle_score(parsed)
            return
        if parsed.path == "/reload":
            self._handle_reload()
            return
        self._send_json(404, {"error": f"unknown endpoint {parsed.path!r}"})

    def _handle_score(self, parsed: Any) -> None:
        query = parse_qs(parsed.query)
        fmt = (query.get("format", ["json"])[0] or "json").lower()
        if fmt not in ("json", "md", "markdown", "jsonl"):
            self._send_json(400, {"error": f"unknown format {fmt!r}; choose json, md, or jsonl"})
            return

        try:
            raw_body = self._read_body_capped()
        except _PayloadTooLarge as exc:
            self._send_json(413, {"error": str(exc), "max_body_bytes": self.server.max_body_bytes})
            return
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        if not raw_body.strip():
            self._send_json(400, {"error": 'empty request body; send {"features": [...]} or {"items": [...]}'})
            return

        try:
            payload = loads_strict_json(raw_body)
        except (BundleError, ValueError) as exc:
            self._send_json(400, {"error": f"invalid JSON body: {exc}"})
            return

        if not isinstance(payload, Mapping):
            self._send_json(400, {"error": "request body must be a JSON object"})
            return

        handle = self.server.state.active
        default_profile = str(payload.get("profile") or handle.operating_profile)
        default_label = payload.get("label")
        if default_label is not None and not isinstance(default_label, str):
            self._send_json(400, {"error": "label must be a string"})
            return

        is_batch = "items" in payload
        if is_batch and "features" in payload:
            self._send_json(400, {"error": "provide either 'features' or 'items', not both"})
            return

        try:
            decisions: list[CanonicalDecision] = []
            raw_inputs: list[Any] = []
            if is_batch:
                items = payload["items"]
                if not isinstance(items, list) or not items:
                    self._send_json(400, {"error": "'items' must be a non-empty JSON list"})
                    return
                for item in items:
                    item_profile = default_profile
                    item_label = default_label
                    if isinstance(item, Mapping):
                        if item.get("profile") is not None:
                            item_profile = str(item["profile"])
                        if item.get("label") is not None:
                            item_label = str(item["label"])
                    dec = handle.scorer.score(item, operating_profile=item_profile, label=item_label)
                    decisions.append(dec)
                    raw_inputs.append(item)
            else:
                if "features" not in payload:
                    self._send_json(400, {"error": "request object must contain 'features' or 'items'"})
                    return
                dec = handle.scorer.score(payload, operating_profile=default_profile, label=default_label)
                decisions.append(dec)
                raw_inputs.append(payload)
        except (BundleError, ValueError, TypeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        if self.server.webhook is not None:
            for dec, raw_item in zip(decisions, raw_inputs):
                self.server.webhook.emit(dec, handle, raw_item)

        if fmt == "json":
            if is_batch:
                self._send_json(200, [dec.to_dict() for dec in decisions])
            else:
                self._send_json(200, decisions[0].to_dict())
            return

        text = format_decision(decisions if is_batch or fmt == "jsonl" else decisions[0], fmt)
        content_type = "text/markdown; charset=utf-8" if fmt in ("md", "markdown") else "application/x-ndjson; charset=utf-8"
        self._send_bytes(200, text.encode("utf-8"), content_type)

    def _handle_reload(self) -> None:
        required_token = self.server.reload_token
        if required_token is not None:
            provided = self.headers.get("x-reload-token")
            if provided is None or provided == "":
                self._send_json(401, {"error": "missing x-reload-token header"})
                return
            if not hmac.compare_digest(provided, required_token):
                self._send_json(403, {"error": "invalid x-reload-token"})
                return

        try:
            raw_body = self._read_body_capped()
        except _PayloadTooLarge as exc:
            self._send_json(413, {"error": str(exc), "max_body_bytes": self.server.max_body_bytes})
            return
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        bundle_path: str | None = None
        operating_profile: str | None = None
        if raw_body.strip():
            try:
                body = loads_strict_json(raw_body)
            except (BundleError, ValueError) as exc:
                self._send_json(400, {"error": f"invalid JSON body: {exc}"})
                return
            if not isinstance(body, Mapping):
                self._send_json(400, {"error": "reload body must be a JSON object"})
                return
            if body.get("bundle_path") is not None:
                if not isinstance(body["bundle_path"], str) or not body["bundle_path"].strip():
                    self._send_json(400, {"error": "bundle_path must be a non-empty string"})
                    return
                bundle_path = body["bundle_path"]
            if body.get("operating_profile") is not None:
                operating_profile = str(body["operating_profile"])

        try:
            result = self.server.state.reload(bundle_path, operating_profile=operating_profile)
        except (BundleError, OSError, ValueError) as exc:
            self._send_json(
                422,
                {
                    "status": "rollback",
                    "error": str(exc),
                    "active_bundle_id": self.server.state.active.bundle_id,
                    "active_generation": self.server.state.active.generation,
                },
            )
            return
        self._send_json(200, result)


def create_artifact_server(
    bundle_dir: str | Path,
    *,
    keyring: Any,
    policy: SignaturePolicy,
    consumer_policy: ConsumerPolicy | None = None,
    runtime: str | None = None,
    operating_profile: str = "balanced",
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    allow_non_local: bool = False,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    reload_token: str | None = None,
    webhook: WebhookDispatcher | None = None,
    providers: Mapping[str, Any] | None = None,
) -> ArtifactHTTPServer:
    """verify bundle and build a bound ArtifactHTTPServer ready to serve."""

    if not is_loopback_host(host):
        if not allow_non_local:
            raise ValueError(
                f"refusing to bind non-loopback host {host!r}; pass --allow-non-local to override"
            )
        print(
            json.dumps(
                {
                    "warning": f"binding hc-artifactd to non-loopback host {host!r} because --allow-non-local was set",
                    "host": host,
                    "port": port,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )

    state = ArtifactDaemonState(
        bundle_dir,
        keyring=keyring,
        policy=policy,
        consumer_policy=consumer_policy or ConsumerPolicy(),
        runtime=runtime,
        operating_profile=operating_profile,
        providers=providers,
    )
    return ArtifactHTTPServer(
        (host, int(port)),
        state=state,
        max_body_bytes=max_body_bytes,
        reload_token=reload_token,
        webhook=webhook,
    )


def add_daemon_arguments(parser: argparse.ArgumentParser, *, bundle_positional: bool = True) -> None:
    """register hc-artifactd / hc bundle serve CLI flags on parser."""

    if bundle_positional:
        parser.add_argument("bundle", nargs="?", default=None, help="bundle directory (or pass --bundle).")
    parser.add_argument("--bundle", dest="bundle_opt", default=None, help="bundle directory.")
    parser.add_argument(
        "--pubkey-file",
        "--keyring",
        dest="pubkey_file",
        default=None,
        help='pinned trust keyring JSON ({"keys": [{"key_id", "alg", "pubkey_b64"}]}); required unless --allow-unsigned.',
    )
    parser.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="accept an unsigned bundle (default: reject unsigned bundles).",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"bind host (default {DEFAULT_HOST}; non-loopback requires --allow-non-local).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"bind port (default {DEFAULT_PORT}; 0 picks an ephemeral port).")
    parser.add_argument(
        "--allow-non-local",
        action="store_true",
        help="allow binding to a non-loopback host with a startup warning.",
    )
    parser.add_argument("--profile", default="balanced", help="default operating profile (default balanced).")
    parser.add_argument(
        "--require-provider",
        choices=["cpu", "gpu", "any"],
        default="cpu",
        help="consumer provider policy (default cpu; overrides manifest runtime_hint).",
    )
    parser.add_argument(
        "--runtime",
        default=None,
        help="force one runtime: blas_linear, onnxruntime-cpu, or onnxruntime-gpu.",
    )
    parser.add_argument(
        "--allowed-runtime",
        action="append",
        default=None,
        help="runtime allowed by consumer policy; repeatable.",
    )
    parser.add_argument(
        "--max-body-bytes",
        type=int,
        default=DEFAULT_MAX_BODY_BYTES,
        help=f"maximum HTTP POST body size in bytes (default {DEFAULT_MAX_BODY_BYTES}).",
    )
    parser.add_argument(
        "--reload-token",
        default=None,
        help="optional shared token required in x-reload-token for POST /reload (fallback env: HC_ARTIFACTD_RELOAD_TOKEN).",
    )
    parser.add_argument("--webhook-url", default=None, help="optional HTTP endpoint for non-blocking decision webhooks.")
    parser.add_argument(
        "--webhook-secret",
        default=None,
        help="optional HMAC-SHA256 secret for X-HC-Signature header (fallback env: HC_ARTIFACTD_WEBHOOK_SECRET).",
    )
    parser.add_argument(
        "--webhook-events",
        default=",".join(DEFAULT_WEBHOOK_EVENTS),
        help="comma-separated decision events to send to webhook (default reject,gray).",
    )
    parser.add_argument(
        "--webhook-timeout-s",
        type=float,
        default=DEFAULT_WEBHOOK_TIMEOUT_S,
        help=f"per-webhook HTTP POST timeout in seconds (default {DEFAULT_WEBHOOK_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--webhook-max-queue",
        type=int,
        default=DEFAULT_WEBHOOK_MAX_QUEUE,
        help=f"maximum bounded webhook queue size; drops newest on backpressure (default {DEFAULT_WEBHOOK_MAX_QUEUE}).",
    )
    parser.add_argument(
        "--webhook-redact-input",
        dest="webhook_redact_input",
        action="store_true",
        default=True,
        help="redact raw input payload from webhook events and send input_sha256 only (default: enabled).",
    )
    parser.add_argument(
        "--webhook-dead-letter",
        default=None,
        metavar="PATH",
        help=(
            "optional JSONL file that records webhook events dropped by a full queue or failed delivery "
            "(timestamp, reason, status_code, attempts, redacted event); parent directories are created."
        ),
    )
    parser.add_argument(
        "--no-webhook-redact-input",
        dest="webhook_redact_input",
        action="store_false",
        help="include raw input payload in webhook events (disables default redaction).",
    )


def _classify_daemon_error(exc: Exception) -> int:
    if isinstance(
        exc,
        (
            BundleVerificationFailed,
            ManifestError,
            SignatureError,
            OnnxInspectionError,
            BundlePathError,
            NonFiniteFloatError,
        ),
    ):
        return EXIT_VERIFY_ERROR
    if isinstance(exc, TranspositionError):
        return EXIT_RUNTIME_ERROR
    if isinstance(exc, BundleError):
        return EXIT_VERIFY_ERROR
    return EXIT_RUNTIME_ERROR


def run_daemon_from_args(args: argparse.Namespace) -> int:
    """run hc-artifactd using parsed CLI args."""

    pos_bundle = getattr(args, "bundle", None)
    opt_bundle = getattr(args, "bundle_opt", None)
    if pos_bundle and opt_bundle and pos_bundle != opt_bundle:
        print(json.dumps({"error": "pass bundle path either positionally or via --bundle, not both"}, sort_keys=True), file=sys.stderr)
        return EXIT_RUNTIME_ERROR
    bundle_path = opt_bundle or pos_bundle
    if not bundle_path:
        print(json.dumps({"error": "missing bundle directory; pass <bundle> or --bundle <dir>"}, sort_keys=True), file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    allow_unsigned = bool(getattr(args, "allow_unsigned", False))
    try:
        if args.pubkey_file:
            keyring: Any = TrustKeyring.from_file(args.pubkey_file)
        else:
            if not allow_unsigned:
                raise BundleError(
                    "no --pubkey-file/--keyring given; pass pinned public keys, or --allow-unsigned for unsigned bundles"
                )
            keyring = TrustKeyring([])
    except (BundleError, OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return EXIT_VERIFY_ERROR

    policy = SignaturePolicy(allow_unsigned=allow_unsigned)
    consumer = ConsumerPolicy(
        require_provider=args.require_provider,
        allowed_runtimes=tuple(args.allowed_runtime) if args.allowed_runtime else ConsumerPolicy().allowed_runtimes,
    )
    reload_token = args.reload_token if args.reload_token is not None else os.environ.get("HC_ARTIFACTD_RELOAD_TOKEN")
    webhook_secret = args.webhook_secret if args.webhook_secret is not None else os.environ.get("HC_ARTIFACTD_WEBHOOK_SECRET")

    webhook: WebhookDispatcher | None = None
    try:
        if args.webhook_url:
            webhook = WebhookDispatcher(
                args.webhook_url,
                secret=webhook_secret,
                events=parse_webhook_events(args.webhook_events),
                timeout_s=args.webhook_timeout_s,
                max_queue=args.webhook_max_queue,
                redact_input=bool(args.webhook_redact_input),
                dead_letter_path=getattr(args, "webhook_dead_letter", None),
            )
        server = create_artifact_server(
            bundle_path,
            keyring=keyring,
            policy=policy,
            consumer_policy=consumer,
            runtime=args.runtime,
            operating_profile=args.profile,
            host=args.host,
            port=args.port,
            allow_non_local=bool(args.allow_non_local),
            max_body_bytes=args.max_body_bytes,
            reload_token=reload_token,
            webhook=webhook,
        )
    except (BundleError, OSError, ValueError) as exc:
        if webhook is not None:
            webhook.close()
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return _classify_daemon_error(exc)

    host, port = server.server_address[:2]
    active = server.state.active
    print(
        json.dumps(
            {
                "status": "listening",
                "host": host,
                "port": port,
                "bundle_id": active.bundle_id,
                "provider": active.provider,
                "runtime_used": active.runtime_used,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_daemon_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hc-artifactd",
        description=DAEMON_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_daemon_arguments(parser, bundle_positional=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_daemon_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0
        if code == 0:
            return 0
        return EXIT_RUNTIME_ERROR
    return run_daemon_from_args(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
