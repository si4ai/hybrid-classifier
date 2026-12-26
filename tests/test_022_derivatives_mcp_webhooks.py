"""tests for 0.2.2 cards: derivatives CLI/MCP, MCP flag parity, and webhook wakes."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import shutil
import threading
import time
import urllib.request

import pytest

from hybrid_classifier.actions import (
    BatchTriggerEvent,
    GrayZoneBatchGate,
    LoopLifecycleEvent,
    WebhookActionAdapter,
    compute_stripe_signature,
    verify_stripe_signature,
)
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.loop.derivatives import (
    CycleMetricPoint,
    compute_cycle_progress,
    evaluate_cycle_gate,
)
from hybrid_classifier.mcp.tools import TOOLS, ToolRegistry

ROOT = Path(__file__).resolve().parents[1]


class _CaptureServer:
    """minimal local HTTP server capturing POST payloads and headers for webhook tests."""

    def __init__(self) -> None:
        self.requests: list[tuple[dict[str, str], bytes]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                headers = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append((headers, body))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/hook"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _CaptureServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


# --- card 1668: derivatives hardening, CLI, and MCP -------------------------


def test_derivatives_gray_zone_sorting_and_split_validation() -> None:
    # unsorted input is sorted by cycle and surfaces gray_zone_rate + delta_gray_zone_rate.
    pts = [
        CycleMetricPoint(2, "micro_f1", 0.78, 0.5, 1, "eh1", train_metric=0.84, gray_zone_rate=0.14),
        CycleMetricPoint(1, "micro_f1", 0.70, 0.5, 1, "eh1", train_metric=0.76, gray_zone_rate=0.20),
    ]
    progress = compute_cycle_progress(pts)
    assert [p.cycle for p in progress] == [1, 2]
    assert progress[0].gray_zone_rate == pytest.approx(0.20)
    assert progress[0].delta_gray_zone_rate is None
    assert progress[1].gray_zone_rate == pytest.approx(0.14)
    assert progress[1].delta_gray_zone_rate == pytest.approx(-0.06)

    # sort_by_cycle=False rejects out-of-order cycles.
    with pytest.raises(ValueError, match="not strictly ordered"):
        compute_cycle_progress(pts, sort_by_cycle=False)

    # duplicate cycle numbers are always rejected.
    dup = [
        CycleMetricPoint(1, "micro_f1", 0.70, 0.5, 1, "eh1"),
        CycleMetricPoint(1, "micro_f1", 0.75, 0.5, 1, "eh1"),
    ]
    with pytest.raises(ValueError, match="duplicate cycle number"):
        compute_cycle_progress(dup)

    # diverging eval_hash or dataset_version raises unless allow_split_drift=True.
    drift_hash = [
        CycleMetricPoint(1, "micro_f1", 0.70, 0.5, 1, "eh1"),
        CycleMetricPoint(2, "micro_f1", 0.75, 0.5, 1, "eh2"),
    ]
    with pytest.raises(ValueError, match="inconsistent eval_hash"):
        compute_cycle_progress(drift_hash)
    assert len(compute_cycle_progress(drift_hash, allow_split_drift=True)) == 2

    drift_ver = [
        CycleMetricPoint(1, "micro_f1", 0.70, 0.5, 1, "eh1"),
        CycleMetricPoint(2, "micro_f1", 0.75, 0.5, 2, "eh1"),
    ]
    with pytest.raises(ValueError, match="inconsistent dataset_version"):
        compute_cycle_progress(drift_ver)
    assert len(compute_cycle_progress(drift_ver, allow_split_drift=True)) == 2


def test_gate_defaults_to_single_flat_cycle_pause_and_configurable() -> None:
    pts = [
        CycleMetricPoint(1, "micro_f1", 0.70, 0.5, 1, "eh1", gray_zone_rate=0.10, min_class_support=20),
        CycleMetricPoint(2, "micro_f1", 0.70, 0.5, 1, "eh1", gray_zone_rate=0.10, min_class_support=20),
    ]
    # default max_flat_cycles=1 pauses immediately on a single flat delta <= 0.
    d1 = evaluate_cycle_gate(pts, target_metric=0.85)
    assert d1.action == "paused_for_debug"
    assert any("1 consecutive cycle" in r for r in d1.reasons)

    # configurable max_flat_cycles=2 continues after 1 flat cycle, pauses after 2.
    d2 = evaluate_cycle_gate(pts, target_metric=0.85, max_flat_cycles=2)
    assert d2.action == "continue"
    pts3 = pts + [CycleMetricPoint(3, "micro_f1", 0.70, 0.5, 1, "eh1", gray_zone_rate=0.10, min_class_support=20)]
    d3 = evaluate_cycle_gate(pts3, target_metric=0.85, max_flat_cycles=2)
    assert d3.action == "paused_for_debug"
    assert any("2 consecutive cycles" in r for r in d3.reasons)

    # gray_zone_rate ceiling pauses when exceeded.
    d_gray = evaluate_cycle_gate(pts[:1], target_metric=0.60, max_gray_zone_rate=0.05)
    assert d_gray.action == "paused_for_debug"
    assert any("gray_zone_rate" in r for r in d_gray.reasons)


def test_derivatives_gate_and_profiles_cli_and_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hist_path = tmp_path / "history.json"
    hist_path.write_text(
        json.dumps(
            [
                {
                    "cycle": 1,
                    "metric_name": "micro_f1",
                    "metric_value": 0.70,
                    "compute_hours": 0.5,
                    "dataset_version": 1,
                    "eval_hash": "eh1",
                    "gray_zone_rate": 0.22,
                    "min_class_support": 15,
                },
                {
                    "cycle": 2,
                    "metric_name": "micro_f1",
                    "metric_value": 0.70,
                    "compute_hours": 0.5,
                    "dataset_version": 1,
                    "eval_hash": "eh1",
                    "gray_zone_rate": 0.18,
                    "min_class_support": 15,
                },
            ]
        ),
        encoding="utf-8",
    )

    assert cli_main(["loop", "derivatives", "--input", str(hist_path), "--json"]) == 0
    deriv_out = json.loads(capsys.readouterr().out)
    assert deriv_out["count"] == 2
    assert deriv_out["latest"]["delta_gray_zone_rate"] == pytest.approx(-0.04)

    assert cli_main(["loop", "gate", "--input", str(hist_path), "--target-metric", "0.85", "--json"]) == 0
    gate_out = json.loads(capsys.readouterr().out)
    assert gate_out["action"] == "paused_for_debug"

    scores_path = tmp_path / "scores.jsonl"
    scores_path.write_text(
        "\n".join(
            json.dumps({"score": s, "gold": g})
            for s, g in [(0.92, 1), (0.72, 1), (0.50, 1), (0.35, 0), (0.15, 0)]
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_main(["loop", "profiles", "--input", str(scores_path), "--profile", "recall", "--json"]) == 0
    prof_out = json.loads(capsys.readouterr().out)
    assert prof_out["active_profile"] == "recall"
    assert set(prof_out["profiles"]) == {"recall", "balanced", "precision"}

    # MCP round-trips through ToolRegistry.
    reg = ToolRegistry()
    r_deriv = reg.call("hc_loop_derivatives", {"input": str(hist_path)})
    assert not r_deriv["isError"]
    assert r_deriv["structuredContent"]["count"] == 2

    r_gate = reg.call("hc_loop_gate", {"input": str(hist_path), "target_metric": 0.85})
    assert not r_gate["isError"]
    assert r_gate["structuredContent"]["action"] == "paused_for_debug"

    r_prof = reg.call("hc_loop_profiles", {"input": str(scores_path), "profile": "precision"})
    assert not r_prof["isError"]
    assert r_prof["structuredContent"]["active_profile"] == "precision"


# --- card 1669: MCP flag parity ---------------------------------------------


def test_mcp_tool_flag_parity_argv_builders() -> None:
    by_name = {spec.name: spec for spec in TOOLS}

    search_argv = by_name["hc_search"].build_argv(
        {
            "config": "cfg.toml",
            "classifier": "rco_concepts",
            "input": "train.jsonl",
            "val": "val.jsonl",
            "val_fraction": 0.15,
            "calibration": "platt",
            "profile": "recall",
            "top_misses": 5,
            "webhook_url": "https://example.invalid/hook",
            "webhook_secret_env": "HC_HOOK_SECRET",
            "webhook_auth_mode": "bearer",
        }
    )[0]
    for flag, val in [
        ("--val", "val.jsonl"),
        ("--val-fraction", "0.15"),
        ("--calibration", "platt"),
        ("--profile", "recall"),
        ("--top-misses", "5"),
        ("--webhook-url", "https://example.invalid/hook"),
        ("--webhook-secret-env", "HC_HOOK_SECRET"),
        ("--webhook-auth-mode", "bearer"),
    ]:
        idx = search_argv.index(flag)
        assert search_argv[idx + 1] == val

    loop_argv = by_name["hc_loop"].build_argv(
        {
            "config": "cfg.toml",
            "classifier": "rco_concepts",
            "input": "train.jsonl",
            "val": "val.jsonl",
            "val_fraction": 0.2,
            "calibration": "temperature",
            "top_misses": 3,
            "webhook_url": "https://example.invalid/hook",
            "webhook_secret_env": "HC_HOOK_SECRET",
            "webhook_auth_mode": "stripe_v1",
        }
    )[0]
    for flag, val in [
        ("--val", "val.jsonl"),
        ("--val-fraction", "0.2"),
        ("--calibration", "temperature"),
        ("--top-misses", "3"),
        ("--webhook-url", "https://example.invalid/hook"),
        ("--webhook-secret-env", "HC_HOOK_SECRET"),
        ("--webhook-auth-mode", "stripe_v1"),
    ]:
        idx = loop_argv.index(flag)
        assert loop_argv[idx + 1] == val

    collate_argv = by_name["hc_collate"].build_argv(
        {"inputs": ["a.json"], "format": "markdown"}
    )[0]
    assert collate_argv[collate_argv.index("--format") + 1] == "markdown"


def test_mcp_collate_markdown_format_end_to_end(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "envelope": {
                    "env_id": "test-host",
                    "run_id": "r1",
                    "config_hash": "cfg-1",
                    "host_class": "workstation",
                },
                "records": [],
                "trials": [],
            }
        ),
        encoding="utf-8",
    )
    reg = ToolRegistry()
    resp = reg.call("hc_collate", {"inputs": [str(bundle)], "format": "markdown"})
    assert not resp["isError"]
    assert isinstance(resp["structuredContent"]["result"], str)


# --- card 1671: webhook lifecycle, batch triggers, auth, and CLI wiring -----


def test_webhook_bearer_and_stripe_signatures_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "super-secret-token-value"
    monkeypatch.setenv("HC_TEST_WEBHOOK_SECRET", secret)

    captured: list[urllib.request.Request] = []

    def _transport(req: urllib.request.Request, _timeout: float) -> tuple[int, bytes]:
        captured.append(req)
        return 200, b"ok"

    ev = LoopLifecycleEvent(
        event_type="candidate_ready",
        classifier="mill_wake",
        cycle=2,
        test_micro_f1=0.88,
        delta=0.05,
        split_hash="split-abc",
        artifact_path="/tmp/cand.json",
    )

    bearer_adapter = WebhookActionAdapter(
        url="https://example.invalid/hook",
        secret_env="HC_TEST_WEBHOOK_SECRET",
        auth_mode="bearer",
        transport=_transport,
    )
    assert secret not in repr(bearer_adapter)
    receipt_b = bearer_adapter.dispatch(ev)
    assert receipt_b.dispatched is True
    assert captured[-1].get_header("Authorization") == f"Bearer {secret}"
    assert captured[-1].get_header("X-hc-event-type") == "candidate_ready"
    payload_b = json.loads(captured[-1].data.decode("utf-8"))
    assert payload_b["event_kind"] == "loop_lifecycle"
    assert payload_b["test_micro_f1"] == pytest.approx(0.88)
    assert payload_b["split_hash"] == "split-abc"
    assert payload_b["artifact_path"] == "/tmp/cand.json"

    stripe_adapter = WebhookActionAdapter(
        url="https://example.invalid/hook",
        secret_env="HC_TEST_WEBHOOK_SECRET",
        auth_mode="stripe_v1",
        transport=_transport,
    )
    receipt_s = stripe_adapter.dispatch(ev)
    assert receipt_s.dispatched is True
    sig = captured[-1].get_header("X-hc-signature-256")
    assert sig is not None and sig.startswith("t=") and ",v1=" in sig
    assert verify_stripe_signature(captured[-1].data, secret, sig, tolerance_s=60)
    assert not verify_stripe_signature(captured[-1].data, "wrong", sig)
    old_sig = compute_stripe_signature(captured[-1].data, secret, timestamp=int(time.time()) - 600)
    assert not verify_stripe_signature(captured[-1].data, secret, old_sig, tolerance_s=60)

    # missing env var raises ValueError without leaking anything.
    monkeypatch.delenv("HC_TEST_WEBHOOK_SECRET", raising=False)
    with pytest.raises(ValueError, match="HC_TEST_WEBHOOK_SECRET"):
        bearer_adapter.dispatch(ev)


def test_gray_zone_batch_gate_fires_once_on_count_or_rate(tmp_path: Path) -> None:
    log_path = tmp_path / "escalations.jsonl"
    rows = [
        {"item_id": f"i{k}", "gray_labels": ["wake"] if k < 3 else [], "escalated": k < 3}
        for k in range(5)
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    dispatched: list[BatchTriggerEvent] = []

    class _Sink:
        adapter_id = "sink"

        def dispatch(self, event: object) -> object:
            from hybrid_classifier.actions import ActionReceipt

            assert isinstance(event, BatchTriggerEvent)
            dispatched.append(event)
            return ActionReceipt(event_id=event.event_id, adapter_id="sink", dispatched=True, status="delivered", attempts=1)

    # below count threshold -> skipped.
    gate_skip = GrayZoneBatchGate(min_gray_count=5)
    r_skip = gate_skip.dispatch_escalation_jsonl("mill_wake", log_path, _Sink())
    assert r_skip.status == "skipped"
    assert len(dispatched) == 0

    # count threshold met (3 gray items) -> fires exactly once as gray_zone_batch.
    gate_count = GrayZoneBatchGate(min_gray_count=3)
    r_count = gate_count.dispatch_escalation_jsonl("mill_wake", log_path, _Sink())
    assert r_count.dispatched is True
    assert len(dispatched) == 1
    assert dispatched[0].event_type == "gray_zone_batch"
    assert dispatched[0].gray_zone_count == 3
    assert dispatched[0].total_count == 5

    # rate threshold met (3/5 = 0.60 >= 0.50) -> fires once as drift_alert.
    gate_rate = GrayZoneBatchGate(min_gray_count=None, max_gray_zone_rate=0.50, min_total_items=4)
    r_rate = gate_rate.dispatch_escalation_jsonl("mill_wake", log_path, _Sink())
    assert r_rate.dispatched is True
    assert len(dispatched) == 2
    assert dispatched[1].event_type == "drift_alert"
    assert dispatched[1].gray_zone_rate == pytest.approx(0.60)


def test_cli_search_and_loop_webhook_wiring_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HC_CLI_WEBHOOK_TOKEN", "cli-bearer-secret")

    with _CaptureServer() as srv:
        code_search = cli_main(
            [
                "search",
                "--config",
                "examples/hybrid-classifier.toml",
                "--classifier",
                "rco_concepts",
                "--input",
                "examples/rco_concepts.labeled.jsonl",
                "--trials",
                "2",
                "--workers",
                "1",
                "--webhook-url",
                srv.url,
                "--webhook-secret-env",
                "HC_CLI_WEBHOOK_TOKEN",
                "--webhook-auth-mode",
                "bearer",
                "--json",
            ]
        )
        assert code_search == 0
        search_out = json.loads(capsys.readouterr().out)
        assert search_out["webhook_receipt"]["dispatched"] is True

        code_loop = cli_main(
            [
                "loop",
                "run",
                "--config",
                "examples/hybrid-classifier.toml",
                "--classifier",
                "rco_concepts",
                "--input",
                "examples/rco_concepts.labeled.jsonl",
                "--webhook-url",
                srv.url,
                "--webhook-secret-env",
                "HC_CLI_WEBHOOK_TOKEN",
                "--webhook-auth-mode",
                "stripe_v1",
                "--json",
            ]
        )
        assert code_loop == 0
        loop_out = json.loads(capsys.readouterr().out)
        assert loop_out["webhook_receipt"]["dispatched"] is True

        assert len(srv.requests) == 2
        headers_0, body_0 = srv.requests[0]
        assert headers_0["authorization"] == "Bearer cli-bearer-secret"
        assert json.loads(body_0.decode("utf-8"))["event_kind"] == "loop_lifecycle"

        headers_1, body_1 = srv.requests[1]
        assert verify_stripe_signature(
            body_1,
            "cli-bearer-secret",
            headers_1["x-hc-signature-256"],
            tolerance_s=60,
        )
        assert json.loads(body_1.decode("utf-8"))["event_kind"] == "loop_lifecycle"
