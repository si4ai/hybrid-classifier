"""built-in outbound action adapters: webhook, callback, and jsonl log sink."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal
import urllib.error
import urllib.request

from hybrid_classifier.actions.protocol import (
    ActionReceipt,
    OutboundEvent,
    default_action_registry,
)

HttpTransport = Callable[[urllib.request.Request, float], tuple[int, bytes]]
WebhookAuthMode = Literal["hmac_sha256", "bearer", "stripe_v1"]
WEBHOOK_AUTH_MODES: tuple[WebhookAuthMode, ...] = ("bearer", "stripe_v1", "hmac_sha256")


def compute_hmac_signature(payload: bytes, secret: str) -> str:
    """compute a sha256 HMAC header value for webhook payload verification."""

    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_hmac_signature(payload: bytes, secret: str, signature: str) -> bool:
    """constant-time verification of an HMAC-SHA256 webhook signature header."""

    expected = compute_hmac_signature(payload, secret)
    return hmac.compare_digest(expected, signature)


def compute_stripe_signature(
    payload: bytes,
    secret: str,
    *,
    timestamp: int | None = None,
) -> str:
    """compute a timestamped v1 HMAC-SHA256 webhook signature (t=<unix>,v1=<hex>)."""

    ts = int(time.time()) if timestamp is None else int(timestamp)
    signed = f"{ts}.".encode("utf-8") + payload
    digest = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return f"t={ts},v1={digest}"


def verify_stripe_signature(
    payload: bytes,
    secret: str,
    signature: str,
    *,
    tolerance_s: int | None = None,
    now: int | None = None,
) -> bool:
    """constant-time verification of a t=<unix>,v1=<hex> webhook signature."""

    parts: dict[str, str] = {}
    for segment in signature.split(","):
        if "=" not in segment:
            return False
        k, v = segment.split("=", 1)
        parts[k.strip()] = v.strip()
    if "t" not in parts or "v1" not in parts:
        return False
    try:
        ts = int(parts["t"])
    except ValueError:
        return False
    if tolerance_s is not None:
        current = int(time.time()) if now is None else int(now)
        if abs(current - ts) > tolerance_s:
            return False
    expected = compute_stripe_signature(payload, secret, timestamp=ts)
    return hmac.compare_digest(expected, f"t={ts},v1={parts['v1']}")


def resolve_secret_from_env(env_var: str) -> str:
    """load a webhook secret from an environment variable without logging its value."""

    name = env_var.strip()
    if not name:
        raise ValueError("webhook secret env var name must be non-empty")
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise ValueError(
            f"webhook secret environment variable {name!r} is not set or empty"
        )
    return value


def _default_urlopen_transport(request: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
    with urllib.request.urlopen(request, timeout=timeout_s) as resp:
        status = int(getattr(resp, "status", resp.getcode()))
        body = resp.read()
        return status, body


@dataclass(frozen=True)
class WebhookActionAdapter:
    """HTTP POST JSON action adapter with timeout, retry cap, and auth/HMAC signing.

    supports three auth modes when a secret is provided via secret_env or signing_secret:
    - hmac_sha256: sets signature_header to sha256=<hex>
    - bearer: sets Authorization: Bearer <secret>
    - stripe_v1: sets signature_header to t=<unix>,v1=<hex>

    secrets loaded via secret_env are resolved from os.environ at request time and
    never stored in config files or repr output.
    """

    url: str
    adapter_id: str = "webhook"
    timeout_s: float = 5.0
    max_retries: int = 2
    signing_secret: str | None = field(default=None, repr=False)
    secret_env: str | None = None
    auth_mode: WebhookAuthMode = "hmac_sha256"
    signature_header: str = "X-HC-Signature-256"
    extra_headers: dict[str, str] = field(default_factory=dict)
    transport: HttpTransport | None = None

    def __post_init__(self) -> None:
        if not self.url or not self.url.strip():
            raise ValueError("WebhookActionAdapter.url must be non-empty")
        if self.timeout_s <= 0.0:
            raise ValueError("WebhookActionAdapter.timeout_s must be positive")
        if self.max_retries < 0:
            raise ValueError("WebhookActionAdapter.max_retries must be >= 0")
        if self.auth_mode not in WEBHOOK_AUTH_MODES:
            raise ValueError(
                f"WebhookActionAdapter.auth_mode must be one of {WEBHOOK_AUTH_MODES}, "
                f"got {self.auth_mode!r}"
            )
        if self.secret_env is not None and not self.secret_env.strip():
            raise ValueError("WebhookActionAdapter.secret_env must be non-empty when provided")

    def _resolve_secret(self) -> str | None:
        if self.secret_env is not None:
            return resolve_secret_from_env(self.secret_env)
        return self.signing_secret

    def _build_request(self, event: OutboundEvent) -> urllib.request.Request:
        payload = json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "hybrid-classifier-action/0.2",
            "X-HC-Event-Id": event.event_id,
        }
        event_type = getattr(event, "event_type", None)
        if event_type:
            headers["X-HC-Event-Type"] = str(event_type)
        for key, value in self.extra_headers.items():
            headers[key] = value
        secret = self._resolve_secret()
        if secret:
            if self.auth_mode == "bearer":
                headers["Authorization"] = f"Bearer {secret}"
            elif self.auth_mode == "stripe_v1":
                headers[self.signature_header] = compute_stripe_signature(payload, secret)
            else:
                headers[self.signature_header] = compute_hmac_signature(payload, secret)
        return urllib.request.Request(
            self.url,
            data=payload,
            headers=headers,
            method="POST",
        )

    def dispatch(self, event: OutboundEvent) -> ActionReceipt:
        send = self.transport or _default_urlopen_transport
        req = self._build_request(event)
        max_attempts = 1 + self.max_retries
        last_status: int | None = None
        last_error = ""

        for attempt in range(1, max_attempts + 1):
            try:
                status, _body = send(req, self.timeout_s)
                last_status = int(status)
                if 200 <= last_status < 300:
                    return ActionReceipt(
                        event_id=event.event_id,
                        adapter_id=self.adapter_id,
                        dispatched=True,
                        status="delivered",
                        http_status=last_status,
                        attempts=attempt,
                        reason="ok",
                    )
                last_error = f"http_{last_status}"
                if 400 <= last_status < 500:
                    break
            except urllib.error.HTTPError as exc:
                last_status = int(exc.code)
                last_error = f"http_{exc.code}: {exc.reason}"
                if 400 <= last_status < 500:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        return ActionReceipt(
            event_id=event.event_id,
            adapter_id=self.adapter_id,
            dispatched=False,
            status="failed",
            http_status=last_status,
            attempts=attempt,
            reason="delivery_failed",
            error=last_error,
        )


def add_webhook_cli_args(parser: argparse.ArgumentParser) -> None:
    """register --webhook-url, --webhook-secret-env, and --webhook-auth-mode on a CLI parser."""

    parser.add_argument(
        "--webhook-url",
        default=None,
        help="optional HTTP webhook endpoint for loop lifecycle notifications.",
    )
    parser.add_argument(
        "--webhook-secret-env",
        default=None,
        help="environment variable name holding the webhook auth secret (never pass raw secrets in CLI args or config).",
    )
    parser.add_argument(
        "--webhook-auth-mode",
        default="bearer",
        choices=list(WEBHOOK_AUTH_MODES),
        help="webhook auth header format when --webhook-secret-env is set: bearer, stripe_v1, or hmac_sha256 (default bearer).",
    )


def build_webhook_adapter_from_args(args: argparse.Namespace) -> WebhookActionAdapter | None:
    """construct and validate a WebhookActionAdapter from parsed CLI arguments."""

    url = getattr(args, "webhook_url", None)
    secret_env = getattr(args, "webhook_secret_env", None)
    auth_mode = getattr(args, "webhook_auth_mode", "bearer") or "bearer"
    if not url:
        if secret_env:
            raise ValueError("--webhook-secret-env requires --webhook-url")
        return None
    if secret_env:
        # fail fast if the named environment variable is missing or empty.
        resolve_secret_from_env(secret_env)
    return WebhookActionAdapter(
        url=str(url),
        secret_env=str(secret_env) if secret_env else None,
        auth_mode=auth_mode,
    )


@dataclass(frozen=True)
class CallbackActionAdapter:
    """in-process Python callable action adapter."""

    callback: Callable[[OutboundEvent], Any]
    adapter_id: str = "callback"

    def dispatch(self, event: OutboundEvent) -> ActionReceipt:
        try:
            self.callback(event)
            return ActionReceipt(
                event_id=event.event_id,
                adapter_id=self.adapter_id,
                dispatched=True,
                status="delivered",
                attempts=1,
                reason="ok",
            )
        except Exception as exc:
            return ActionReceipt(
                event_id=event.event_id,
                adapter_id=self.adapter_id,
                dispatched=False,
                status="failed",
                attempts=1,
                reason="callback_error",
                error=f"{type(exc).__name__}: {exc}",
            )


class LogActionAdapter:
    """thread-safe JSONL audit sink recording dispatched outbound event payloads."""

    def __init__(self, path: str | Path, *, adapter_id: str = "log") -> None:
        self.path = Path(path)
        self.adapter_id = adapter_id
        self._lock = threading.Lock()

    def dispatch(self, event: OutboundEvent) -> ActionReceipt:
        line = json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":"))
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
            return ActionReceipt(
                event_id=event.event_id,
                adapter_id=self.adapter_id,
                dispatched=True,
                status="delivered",
                attempts=1,
                reason="ok",
            )
        except OSError as exc:
            return ActionReceipt(
                event_id=event.event_id,
                adapter_id=self.adapter_id,
                dispatched=False,
                status="failed",
                attempts=1,
                reason="io_error",
                error=f"{type(exc).__name__}: {exc}",
            )


_registry = default_action_registry()
_registry.register("webhook", WebhookActionAdapter)
_registry.register("callback", CallbackActionAdapter)
_registry.register("log", LogActionAdapter)
