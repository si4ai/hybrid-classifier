"""tests for outbound action adapters, ActionGate precision filtering, and webhooks."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request
import pytest

from hybrid_classifier.actions import (
    ActionAdapter,
    ActionEvent,
    ActionGate,
    ActionReceipt,
    CallbackActionAdapter,
    LogActionAdapter,
    WebhookActionAdapter,
    compute_hmac_signature,
    get_action_adapter,
    list_action_adapters,
    verify_hmac_signature,
)
from hybrid_classifier.models import JudgeVerdict, Prediction, ProfileDecision


def _make_prediction(
    *,
    item_id: str = "item-1",
    profile: str = "precision",
    scores: dict[str, float] | None = None,
    accepted: tuple[str, ...] = (),
    gray: tuple[str, ...] = (),
    verdict: JudgeVerdict | None = None,
) -> Prediction:
    scores = scores or {"alert": 0.92, "benign": 0.08}
    decisions = {}
    for lbl in scores:
        if lbl in accepted:
            decisions[lbl] = "accept"
        elif lbl in gray:
            decisions[lbl] = "gray"
        else:
            decisions[lbl] = "reject"
    return Prediction(
        classifier="triage",
        item_id=item_id,
        scores=scores,
        by_profile={
            profile: ProfileDecision(
                profile=profile,
                preset="precision",
                accepted_labels=accepted,
                decisions=decisions,
                gray_labels=gray,
                escalated=verdict is not None,
                verdict=verdict,
            )
        },
        artifact_version="v1",
    )


def test_action_registry_and_protocol_conformance(tmp_path: Path) -> None:
    assert list_action_adapters() == ("callback", "log", "webhook")
    cb = get_action_adapter("callback", callback=lambda ev: None)
    lg = get_action_adapter("log", path=tmp_path / "actions.jsonl")
    wh = get_action_adapter("webhook", url="http://127.0.0.1:9/hook")

    for adapter in (cb, lg, wh):
        assert isinstance(adapter, ActionAdapter)


def test_action_gate_precision_filtering_local_gray_rejected_and_judge() -> None:
    received: list[ActionEvent] = []
    adapter = CallbackActionAdapter(callback=received.append)
    gate = ActionGate(min_confidence=0.80, allow_gray=False)

    # 1. high-confidence local accept -> dispatched
    p_accept = _make_prediction(item_id="i-acc", scores={"alert": 0.91}, accepted=("alert",))
    r_acc = gate.dispatch(p_accept, adapter)
    assert r_acc.dispatched is True
    assert r_acc.status == "delivered"
    assert received[-1].source == "local"
    assert received[-1].confidence == pytest.approx(0.91)

    # 2. low-confidence local accept -> skipped (precision bias)
    p_low = _make_prediction(item_id="i-low", scores={"alert": 0.65}, accepted=("alert",))
    r_low = gate.dispatch(p_low, adapter)
    assert r_low.dispatched is False
    assert r_low.status == "skipped"
    assert r_low.reason == "below_min_confidence"

    # 3. unresolved gray-zone item -> skipped by default
    p_gray = _make_prediction(item_id="i-gray", scores={"alert": 0.85}, accepted=(), gray=("alert",))
    r_gray = gate.dispatch(p_gray, adapter)
    assert r_gray.dispatched is False
    assert r_gray.status == "skipped"
    assert r_gray.reason == "unresolved_gray_zone"

    # 4. gray-zone item allowed only when allow_gray=True
    recall_gate = ActionGate(min_confidence=0.50, allow_gray=True)
    r_gray_allow = recall_gate.dispatch(p_gray, adapter)
    assert r_gray_allow.dispatched is True
    assert received[-1].source == "gray_override"

    # 5. rejected item (no accepted labels) -> skipped
    p_rej = _make_prediction(item_id="i-rej", scores={"alert": 0.12}, accepted=())
    r_rej = gate.dispatch(p_rej, adapter)
    assert r_rej.dispatched is False
    assert r_rej.reason == "no_accepted_labels"

    # 6. judge-resolved gray-zone item meeting min_confidence -> dispatched
    verdict = JudgeVerdict(
        item_id="i-judge",
        accepted_labels=("alert",),
        rejected_labels=(),
        judge_id="test-judge",
        confidence=0.95,
    )
    p_judge = _make_prediction(
        item_id="i-judge",
        scores={"alert": 0.55},
        accepted=("alert",),
        gray=("alert",),
        verdict=verdict,
    )
    r_judge = gate.dispatch(p_judge, adapter)
    assert r_judge.dispatched is True
    assert received[-1].source == "judge"
    assert received[-1].confidence == pytest.approx(0.95)

    # 7. label allowlist filtering
    filtered_gate = ActionGate(min_confidence=0.80, allowed_labels=("critical",))
    r_filt = filtered_gate.dispatch(p_accept, adapter)
    assert r_filt.dispatched is False
    assert r_filt.reason == "label_filtered"


def test_webhook_adapter_with_local_http_server_and_hmac() -> None:
    captured: list[tuple[dict[str, str], bytes]] = []
    secret = "test-webhook-secret-key"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            captured.append(({k.lower(): v for k, v in self.headers.items()}, body))
            self.send_response(202)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = WebhookActionAdapter(
            url=f"http://127.0.0.1:{port}/events",
            timeout_s=3.0,
            max_retries=1,
            signing_secret=secret,
            extra_headers={"X-Custom-Desk": "triage"},
        )
        gate = ActionGate(min_confidence=0.80)
        pred = _make_prediction(item_id="srv-1", scores={"alert": 0.94}, accepted=("alert",))
        receipt = gate.dispatch(pred, adapter, metadata={"ticket": "T-1"})

        assert receipt.dispatched is True
        assert receipt.status == "delivered"
        assert receipt.http_status == 202
        assert receipt.attempts == 1
        assert len(captured) == 1

        headers, body = captured[0]
        sig = headers.get("x-hc-signature-256", "")
        assert sig == compute_hmac_signature(body, secret)
        assert verify_hmac_signature(body, secret, sig) is True
        assert verify_hmac_signature(body, "wrong-secret", sig) is False
        assert headers.get("x-custom-desk") == "triage"

        decoded = json.loads(body.decode("utf-8"))
        assert decoded["item_id"] == "srv-1"
        assert decoded["accepted_labels"] == ["alert"]
        assert decoded["metadata"] == {"ticket": "T-1"}
    finally:
        server.shutdown()
        server.server_close()


def test_webhook_adapter_retries_transient_errors_and_stops_on_4xx() -> None:
    event = ActionEvent(
        event_id="",
        classifier="triage",
        item_id="retry-1",
        profile="precision",
        preset="precision",
        accepted_labels=("alert",),
        scores={"alert": 0.95},
        confidence=0.95,
        source="local",
    )

    # transient timeout then 200 OK
    calls = {"n": 0}

    def flaky_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("simulated timeout")
        return 200, b"ok"

    ok_adapter = WebhookActionAdapter(
        url="https://example.invalid/hook",
        max_retries=2,
        transport=flaky_transport,
    )
    r_ok = ok_adapter.dispatch(event)
    assert r_ok.dispatched is True
    assert r_ok.attempts == 3
    assert r_ok.http_status == 200

    # 400 client error must not retry
    bad_calls = {"n": 0}

    def bad_request_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
        bad_calls["n"] += 1
        return 400, b"bad request"

    bad_adapter = WebhookActionAdapter(
        url="https://example.invalid/hook",
        max_retries=3,
        transport=bad_request_transport,
    )
    r_bad = bad_adapter.dispatch(event)
    assert r_bad.dispatched is False
    assert r_bad.status == "failed"
    assert r_bad.http_status == 400
    assert r_bad.attempts == 1
    assert bad_calls["n"] == 1

    # exhausted retries on URLError
    def down_transport(req: urllib.request.Request, timeout_s: float) -> tuple[int, bytes]:
        raise urllib.error.URLError("connection refused")

    down_adapter = WebhookActionAdapter(
        url="https://example.invalid/hook",
        max_retries=1,
        transport=down_transport,
    )
    r_down = down_adapter.dispatch(event)
    assert r_down.dispatched is False
    assert r_down.status == "failed"
    assert r_down.attempts == 2
    assert "URLError" in r_down.error


def test_callback_and_log_adapters_and_strict_protocol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HC_STRICT_PROTOCOL", "1")
    gate = ActionGate(min_confidence=0.80)
    pred = _make_prediction(item_id="log-1", scores={"alert": 0.96}, accepted=("alert",))

    # LogActionAdapter writes valid JSONL
    log_path = tmp_path / "audit" / "events.jsonl"
    log_adapter = LogActionAdapter(log_path)
    receipt = gate.dispatch(pred, log_adapter)
    assert receipt.dispatched is True
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["item_id"] == "log-1"
    assert row["confidence"] == pytest.approx(0.96)

    # CallbackActionAdapter catches exceptions into failed receipt
    def boom(ev: ActionEvent) -> None:
        raise RuntimeError("handler boom")

    cb_err = CallbackActionAdapter(callback=boom)
    r_err = gate.dispatch(pred, cb_err)
    assert r_err.dispatched is False
    assert r_err.status == "failed"
    assert "handler boom" in r_err.error

    # HC_STRICT_PROTOCOL=1 rejects non-conforming adapter
    with pytest.raises(TypeError):
        gate.dispatch(pred, object())  # type: ignore[arg-type]
