"""built-in outbound action adapters: webhook, callback, and jsonl log sink."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from pathlib import Path
import threading
from typing import Any, Callable
import urllib.error
import urllib.request

from hybrid_classifier.actions.protocol import (
    ActionEvent,
    ActionReceipt,
    default_action_registry,
)

HttpTransport = Callable[[urllib.request.Request, float], tuple[int, bytes]]


def compute_hmac_signature(payload: bytes, secret: str) -> str:
    """compute a sha256 HMAC header value for webhook payload verification."""

    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_hmac_signature(payload: bytes, secret: str, signature: str) -> bool:
    """constant-time verification of an HMAC-SHA256 webhook signature header."""

    expected = compute_hmac_signature(payload, secret)
    return hmac.compare_digest(expected, signature)


def _default_urlopen_transport(request: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
    with urllib.request.urlopen(request, timeout=timeout_s) as resp:
        status = int(getattr(resp, "status", resp.getcode()))
        body = resp.read()
        return status, body


@dataclass(frozen=True)
class WebhookActionAdapter:
    """HTTP POST JSON action adapter with timeout, retry cap, and optional HMAC signing."""

    url: str
    adapter_id: str = "webhook"
    timeout_s: float = 5.0
    max_retries: int = 2
    signing_secret: str | None = None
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

    def _build_request(self, event: ActionEvent) -> urllib.request.Request:
        payload = json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "hybrid-classifier-action/0.1",
            "X-HC-Event-Id": event.event_id,
        }
        for key, value in self.extra_headers.items():
            headers[key] = value
        if self.signing_secret:
            headers[self.signature_header] = compute_hmac_signature(payload, self.signing_secret)
        return urllib.request.Request(
            self.url,
            data=payload,
            headers=headers,
            method="POST",
        )

    def dispatch(self, event: ActionEvent) -> ActionReceipt:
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


@dataclass(frozen=True)
class CallbackActionAdapter:
    """in-process Python callable action adapter."""

    callback: Callable[[ActionEvent], Any]
    adapter_id: str = "callback"

    def dispatch(self, event: ActionEvent) -> ActionReceipt:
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
    """thread-safe JSONL audit sink recording dispatched ActionEvent payloads."""

    def __init__(self, path: str | Path, *, adapter_id: str = "log") -> None:
        self.path = Path(path)
        self.adapter_id = adapter_id
        self._lock = threading.Lock()

    def dispatch(self, event: ActionEvent) -> ActionReceipt:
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
