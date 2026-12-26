"""protocol A budget ledger unit, fault-injection, and runtime instrumentation tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from hybrid_classifier.config.loader import load_config_dict
from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.judge.ledger import (
    AlreadyDispatched,
    AlreadyTerminal,
    BudgetDenied,
    DispatchedLease,
    LeaseLost,
    LeaseToken,
    SqliteBudgetLedger,
)
from hybrid_classifier.judges.openai_compatible import OpenAICompatibleJudge
from hybrid_classifier.models import Item, JudgeRequest, OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.encoder_cache import EncoderCache
from hybrid_classifier.runtime.scorer import SinglePassScorer, compute_eval_metrics
from hybrid_classifier.telemetry.trace import TransitionTracer
from hybrid_classifier.telemetry.violations import UnrecordedJudgeCallError
from tests.support.trace_validator import validate_protocol_a_traces


def _worker_replay_dispatch(db_path: str, call_id: str, attempt: int, out_queue: Any) -> None:
    ledger = SqliteBudgetLedger(db_path, classifier="demo", cap_calls=10, cap_tokens=10_000)
    res = ledger.reserve(call_id, attempt, 100)
    if isinstance(res, AlreadyDispatched):
        out_queue.put(("reserve_already_dispatched", 0))
        return
    if isinstance(res, AlreadyTerminal):
        out_queue.put(("reserve_terminal", 0))
        return
    assert isinstance(res, LeaseToken)
    claimed = ledger.mark_dispatched(res.reservation_id)
    if isinstance(claimed, DispatchedLease):
        out_queue.put(("dispatched", 1))
    elif isinstance(claimed, AlreadyDispatched):
        out_queue.put(("mark_already_dispatched", 0))
    else:
        out_queue.put(("lease_lost", 0))


def _worker_sigkill_holder(db_path: str, call_id: str, mark_disp: bool, ready_file: str) -> None:
    ledger = SqliteBudgetLedger(
        db_path, classifier="demo", cap_calls=5, cap_tokens=1000, lease_ttl_s=0.6
    )
    tok = ledger.reserve(call_id, 1, 200)
    assert isinstance(tok, LeaseToken)
    if mark_disp:
        dl = ledger.mark_dispatched(tok.reservation_id)
        assert isinstance(dl, DispatchedLease)
    Path(ready_file).write_text("ready", encoding="utf-8")
    while True:
        time.sleep(0.5)


def test_config_fails_loudly_when_token_cap_without_max_tokens() -> None:
    with pytest.raises(ValueError, match="judge.max_tokens"):
        load_config_dict(
            {
                "classifiers": {
                    "demo": {
                        "labels": ["a"],
                        "default_profile": "balanced",
                        "active_profiles": ["balanced"],
                        "judge": {
                            "adapter": "openai_compatible",
                            "mode": "sync",
                            "max_tokens_per_window": 1000,
                        },
                    }
                }
            }
        )

    cfg = load_config_dict(
        {
            "classifiers": {
                "demo": {
                    "labels": ["a"],
                    "default_profile": "balanced",
                    "active_profiles": ["balanced"],
                    "judge": {
                        "adapter": "openai_compatible",
                        "mode": "sync",
                        "max_tokens_per_window": 1000,
                        "max_tokens": 128,
                    },
                }
            }
        }
    )
    assert cfg.classifiers["demo"].judge.max_tokens == 128


def test_disjoint_totals_with_unknown_tokens_and_expired_unknown(tmp_path: Path) -> None:
    """SPIN follow-up #2: settled tokens_known=0 and expired_unknown are never double-counted."""

    trace_dir = tmp_path / "traces"
    tracer = TransitionTracer(trace_dir)
    ledger = SqliteBudgetLedger(
        tmp_path / "ledger.sqlite3",
        classifier="demo",
        cap_calls=10,
        cap_tokens=1000,
        lease_ttl_s=1.0,
        tracer=tracer,
    )

    # Row 1: settled with known tokens = 40
    t1 = ledger.reserve("c1", 1, 100, now=10.0)
    assert isinstance(t1, LeaseToken)
    d1 = ledger.mark_dispatched(t1.reservation_id, now=10.1)
    assert isinstance(d1, DispatchedLease)
    ledger.settle_success("c1", 1, 40, now=10.2)

    # Row 2: settled success with tokens_known = 0 (charge = reserved = 120)
    t2 = ledger.reserve("c2", 1, 120, now=10.0)
    assert isinstance(t2, LeaseToken)
    d2 = ledger.mark_dispatched(t2.reservation_id, now=10.1)
    assert isinstance(d2, DispatchedLease)
    ledger.settle_success("c2", 1, None, now=10.2)

    # Row 3: settled post-send error (http_5xx) with tokens_known = 0 (charge = reserved = 150)
    t3 = ledger.reserve("c3", 1, 150, now=10.0)
    assert isinstance(t3, LeaseToken)
    d3 = ledger.mark_dispatched(t3.reservation_id, now=10.1)
    assert isinstance(d3, DispatchedLease)
    ledger.settle_error("c3", 1, "http_5xx", None, now=10.2)

    # Row 4: settled http_4xx (actual_tokens = 0, tokens_known = 1, counts as 1 call)
    t4 = ledger.reserve("c4", 1, 90, now=10.0)
    assert isinstance(t4, LeaseToken)
    d4 = ledger.mark_dispatched(t4.reservation_id, now=10.1)
    assert isinstance(d4, DispatchedLease)
    ledger.settle_error("c4", 1, "http_4xx", 0, now=10.2)

    # Row 5: dispatched then expired -> expired_unknown (charge = reserved = 200)
    t5 = ledger.reserve("c5", 1, 200, now=10.0)
    assert isinstance(t5, LeaseToken)
    d5 = ledger.mark_dispatched(t5.reservation_id, now=10.1)
    assert isinstance(d5, DispatchedLease)
    assert ledger.expire_leases(now=12.0) == 1

    # Row 6: pre-send connect error -> released (charge 0, not in spent_calls)
    t6 = ledger.reserve("c6", 1, 80, now=12.1)
    assert isinstance(t6, LeaseToken)
    ledger.settle_error("c6", 1, "connect_error", now=12.2)

    # Row 7: active reserved (charge = 70)
    t7 = ledger.reserve("c7", 1, 70, now=12.3)
    assert isinstance(t7, LeaseToken)

    s = ledger.summary(now=12.4)
    # Disjoint checks:
    assert s.spent_known == 40
    assert s.unknown_charges == 120 + 150 + 200
    assert s.active_reserved == 70
    assert s.spent_calls == 5  # c1, c2, c3, c4, c5 (NOT c6 released, NOT double-counted)
    assert s.active_reserved_calls == 1  # c7
    assert s.unknown_token_count == 3  # c2, c3, c5
    assert s.expired_lease_cleanup_count == 1
    assert s.cap_check_ok is True

    tracer.close()
    replayed = validate_protocol_a_traces([trace_dir], cap_calls=10, cap_tokens=1000)
    assert replayed.totals()["spent_known"] == s.spent_known
    assert replayed.totals()["unknown_charges"] == s.unknown_charges
    assert replayed.totals()["spent_calls"] == s.spent_calls


def test_concurrent_t1_t2_replay_single_dispatch_threads_and_processes(tmp_path: Path) -> None:
    """SPIN follow-up #1: concurrent T1/T2 replay allows <= 1 send and returns AlreadyDispatched."""

    db_path = tmp_path / "ledger.sqlite3"
    ledger = SqliteBudgetLedger(db_path, classifier="demo", cap_calls=10, cap_tokens=10_000)

    # Thread-level race on same (call_id, attempt)
    def thread_attempt() -> tuple[str, int]:
        res = ledger.reserve("same-call-threads", 1, 100)
        if isinstance(res, AlreadyDispatched):
            return ("reserve_already_dispatched", 0)
        assert isinstance(res, LeaseToken)
        claimed = ledger.mark_dispatched(res.reservation_id)
        if isinstance(claimed, DispatchedLease):
            return ("dispatched", 1)
        assert isinstance(claimed, AlreadyDispatched)
        return ("mark_already_dispatched", 0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: thread_attempt(), range(16)))
    assert sum(sends for _, sends in results) == 1
    assert isinstance(ledger.reserve("same-call-threads", 1, 100), AlreadyDispatched)

    # Process-level race on same (call_id, attempt)
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_replay_dispatch, args=(str(db_path), "same-call-procs", 1, q))
        for _ in range(6)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=15)
        assert p.exitcode == 0

    proc_results = [q.get(timeout=5) for _ in range(6)]
    assert sum(sends for _, sends in proc_results) == 1
    assert isinstance(ledger.reserve("same-call-procs", 1, 100), AlreadyDispatched)


def test_sigkill_reserved_vs_dispatched_and_late_settle(tmp_path: Path) -> None:
    """SIGKILL in reserved expires to charge 0; SIGKILL in dispatched expires to expired_unknown."""

    db_path = tmp_path / "ledger.sqlite3"
    ctx = multiprocessing.get_context("spawn")

    ready_r = tmp_path / "ready_reserved"
    ready_d = tmp_path / "ready_dispatched"
    p_r = ctx.Process(
        target=_worker_sigkill_holder, args=(str(db_path), "kill-reserved", False, str(ready_r))
    )
    p_d = ctx.Process(
        target=_worker_sigkill_holder, args=(str(db_path), "kill-dispatched", True, str(ready_d))
    )
    p_r.start()
    p_d.start()
    deadline = time.monotonic() + 15.0
    while not (ready_r.exists() and ready_d.exists()):
        assert p_r.is_alive(), f"reserved worker exited early with code {p_r.exitcode}"
        assert p_d.is_alive(), f"dispatched worker exited early with code {p_d.exitcode}"
        assert time.monotonic() < deadline, "timed out waiting for SIGKILL test workers"
        time.sleep(0.02)
    os.kill(p_r.pid, signal.SIGKILL)
    os.kill(p_d.pid, signal.SIGKILL)
    p_r.join(timeout=5)
    p_d.join(timeout=5)

    time.sleep(0.70)
    ledger = SqliteBudgetLedger(
        db_path, classifier="demo", cap_calls=5, cap_tokens=1000, lease_ttl_s=0.6
    )
    reaped = ledger.expire_leases()
    assert reaped == 2

    rows = {r.call_id: r for r in ledger.list_rows()}
    assert rows["kill-reserved"].status == "expired"
    assert rows["kill-reserved"].charge_tokens == 0
    assert rows["kill-dispatched"].status == "expired_unknown"
    assert rows["kill-dispatched"].charge_tokens == 200

    # Late settle on expired_unknown succeeds and reconciles to actual tokens
    settled = ledger.settle_success("kill-dispatched", 1, 130)
    assert settled.status == "settled"
    assert settled.charge_tokens == 130
    assert settled.tokens_known == 1

    # Late settle on expired is refused and logged as protocol_violation:settle_after_expiry
    refused = ledger.settle_success("kill-reserved", 1, 50)
    assert refused.status == "expired"
    assert ledger.summary().protocol_violations.get("protocol_violation:settle_after_expiry", 0) >= 1


def test_overage_anomaly_and_direct_adapter_refusal(tmp_path: Path) -> None:
    ledger = SqliteBudgetLedger(
        tmp_path / "ledger.sqlite3", classifier="demo", cap_calls=5, cap_tokens=100
    )
    tok = ledger.reserve("ov-1", 1, 50)
    assert isinstance(tok, LeaseToken)

    judge = OpenAICompatibleJudge(
        "https://example.invalid/v1/chat/completions",
        "m",
        max_tokens=32,
        transport=lambda req, t: b"{}",
    )
    req = JudgeRequest("demo", "i1", "hi", ("a",), {"a": 0.5}, ("balanced",))

    # Un-claimed LeaseToken MUST be refused (not a DispatchedLease).
    with pytest.raises(UnrecordedJudgeCallError):
        judge.send(req, lease=tok, ledger=ledger)  # type: ignore[arg-type]

    dl = ledger.mark_dispatched(tok.reservation_id)
    assert isinstance(dl, DispatchedLease)
    row = ledger.settle_success("ov-1", 1, 80)  # actual 80 > reserved 50
    assert row.overage_anomaly == 1
    assert row.charge_tokens == 80
    s = ledger.summary()
    assert s.overage_anomaly_count == 1
    assert s.overage_tokens == 30
    assert s.cap_check_ok is True


def test_unescalated_budget_honest_accounting_and_cli_budget_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """unescalated:budget items are excluded from resolved_locally_pct and budget status works."""

    cache = EncoderCache()
    enc = HashProjectionEncoder(dims=16)
    key = (enc.encoder_id, enc.revision, enc.device, enc.dtype)
    cache.acquire(key, lambda: enc)
    head = LinearLogisticHead(epochs=5)
    head.fit([[1.0] * 16, [0.0] * 16], [["a"], []], ["a"])

    # Wide gray band [0.0, 1.0] forces every item into gray zone.
    prof = OperatingProfile(
        name="balanced",
        preset="balanced",
        default_band=ThresholdBand(0.0, 1.0),
        gray_fallback="undecided",
    )
    ledger = SqliteBudgetLedger(
        tmp_path / "state" / "demo" / "judge_budget.sqlite3",
        classifier="demo",
        cap_calls=1,
        cap_tokens=10_000,
    )

    def ok_transport(req: urllib.request.Request, timeout: float) -> bytes:
        return json.dumps(
            {
                "usage": {"total_tokens": 25},
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"accepted_labels": ["a"], "rejected_labels": [], "confidence": 0.9}
                            )
                        }
                    }
                ],
            }
        ).encode("utf-8")

    judge = OpenAICompatibleJudge(
        "https://example.invalid/v1/chat/completions",
        "judge-m",
        max_tokens=32,
        transport=ok_transport,
    )
    scorer = SinglePassScorer(
        classifier="demo",
        encoder_key=key,
        encoder_cache=cache,
        head=head,
        profiles={"balanced": prof},
        default_profile="balanced",
        judge=judge,
        ledger=ledger,
        escalation_mode="sync",
        max_tokens=32,
    )
    items = [Item(id="i1", text="one"), Item(id="i2", text="two"), Item(id="i3", text="three")]
    preds = scorer.score_items(items, profiles=["balanced"], allow_judge=True)

    assert preds[0].escalations[0].escalation_status == "judged"
    assert preds[1].escalations[0].escalation_status == "unescalated:budget"
    assert preds[2].escalations[0].escalation_status == "unescalated:budget"

    metrics = compute_eval_metrics(
        classifier="demo",
        profile="balanced",
        labels=("a",),
        predictions=preds,
        gold_labels=[["a"], ["a"], []],
    )
    assert metrics.budget_unescalated_count == 2
    assert metrics.resolved_locally_pct == 0.0

    reconcile = ledger.reconcile_dispatches()
    assert reconcile["ok"] is True
    assert reconcile["observed_count"] == 1

    # Test hc budget status CLI + HC_STRICT_PROTOCOL=1
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{tmp_path / 'artifacts'}"
state_dir = "{tmp_path / 'state'}"

[classifiers.demo]
labels = ["a"]
default_profile = "balanced"
active_profiles = ["balanced"]

[classifiers.demo.judge]
adapter = "noop"
mode = "off"
max_calls_per_run = 1
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hybrid_classifier.cli.main",
            "budget",
            "status",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["spent_known"] == 25
    assert payload["spent_calls"] == 1
    assert payload["cap_check_ok"] is True

    # Inject a protocol violation and confirm HC_STRICT_PROTOCOL=1 exits non-zero.
    ledger.record_violation("conflicting_settle")
    env = dict(os.environ)
    env["HC_STRICT_PROTOCOL"] = "1"
    strict_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hybrid_classifier.cli.main",
            "budget",
            "status",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--json",
        ],
        text=True,
        capture_output=True,
        env=env,
    )
    assert strict_proc.returncode == 2
