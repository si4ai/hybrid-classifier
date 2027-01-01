"""multi-process stress tests with trace replay and post-stress state equality (A & B)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
from pathlib import Path
import random
import time
import urllib.request

from hybrid_classifier.config import BUILTIN_PRESETS, load_config_dict
from hybrid_classifier.daemon.server import DaemonRunner, build_server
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
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.models import Item, OperatingProfile
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.telemetry.trace import TransitionTracer
from tests.support.trace_validator import (
    validate_protocol_a_traces,
    validate_protocol_b_traces,
)


def _a_stress_1_worker(
    db_path: str, trace_dir: str, cap_calls: int, cap_tokens: int, wid: int, threads: int
) -> None:
    tracer = TransitionTracer(trace_dir, run_id=f"a1-{wid}")
    ledger = SqliteBudgetLedger(
        db_path,
        classifier="stress_a",
        cap_calls=cap_calls,
        cap_tokens=cap_tokens,
        lease_ttl_s=30.0,
        tracer=tracer,
    )

    def run_thread(tid: int) -> None:
        for i in range(3):
            cid = f"w{wid}-t{tid}-i{i}"
            res = ledger.reserve(cid, 1, 100)
            if isinstance(res, LeaseToken):
                claimed = ledger.mark_dispatched(res.reservation_id)
                if isinstance(claimed, DispatchedLease):
                    ledger.record_adapter_dispatch(claimed, actor=f"w{wid}-t{tid}")
                    ledger.settle_success(cid, 1, 60)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futs = [pool.submit(run_thread, tid) for tid in range(threads)]
        for f in futs:
            f.result()
    tracer.close()


def _a_stress_2_worker(
    db_path: str, trace_dir: str, cap_calls: int, cap_tokens: int, wid: int
) -> None:
    rng = random.Random(1000 + wid)
    tracer = TransitionTracer(trace_dir, run_id=f"a2-{wid}")
    ledger = SqliteBudgetLedger(
        db_path,
        classifier="stress_a2",
        cap_calls=cap_calls,
        cap_tokens=cap_tokens,
        lease_ttl_s=30.0,
        tracer=tracer,
    )
    for i in range(6):
        cid = f"call-{wid}-{i}"
        for attempt in (1, 2):
            res = ledger.reserve(cid, attempt, 80)
            if rng.random() < 0.15:
                # Replay reserve on same (call_id, attempt).
                _ = ledger.reserve(cid, attempt, 80)
            if isinstance(res, (BudgetDenied, AlreadyDispatched, AlreadyTerminal)):
                break
            assert isinstance(res, LeaseToken)
            mode = rng.choice(["ok_known", "ok_unknown", "pre_err", "post_5xx", "release"])
            if mode == "pre_err":
                ledger.settle_error(cid, attempt, "connect_error")
                continue
            if mode == "release":
                ledger.release_unsent(res.reservation_id)
                break
            claimed = ledger.mark_dispatched(res.reservation_id)
            if isinstance(claimed, (AlreadyDispatched, LeaseLost)):
                break
            ledger.record_adapter_dispatch(claimed, actor=f"w{wid}")
            if mode == "ok_known":
                ledger.settle_success(cid, attempt, 50)
                if rng.random() < 0.2:
                    ledger.settle_success(cid, attempt, 50)
                break
            if mode == "ok_unknown":
                ledger.settle_success(cid, attempt, None)
                break
            # post_5xx -> retry on attempt 2
            ledger.settle_error(cid, attempt, "http_5xx", None)
    tracer.close()


def _fit_head(label: str, dims: int = 128) -> LinearLogisticHead:
    head = LinearLogisticHead(epochs=6)
    v1 = [1.0] + [0.0] * (dims - 1)
    v2 = [0.0, 1.0] + [0.0] * (dims - 2)
    head.fit([v1, v2], [[label], []], [label])
    return head


def _profiles() -> dict[str, OperatingProfile]:
    return {
        "balanced": OperatingProfile(
            name="balanced",
            preset="balanced",
            default_band=BUILTIN_PRESETS["balanced"].default_band,
        )
    }


def _b_writer_worker(
    art_dir: str, state_dir: str, trace_dir: str, classifier: str, wid: int, rounds: int
) -> None:
    tracer = TransitionTracer(trace_dir, run_id=f"b-{wid}")
    store = ArtifactStore(art_dir, classifier)
    lock = ClassifierLock(state_dir, classifier)
    prom = PromotionStore(store, lock=lock, tracer=tracer)

    for i in range(rounds):
        head = _fit_head("a")
        if i % 3 == 1:
            # Stage a gate-rejected candidate (never becomes current).
            prom.save_candidate(
                head,
                _profiles(),
                manifest_extra={"gate": {"promote": False}},
            )
        else:
            v = prom.save_candidate(
                head,
                _profiles(),
                manifest_extra={"gate": {"promote": True}},
            )
            prom.promote(v)
        if i % 3 == 2:
            try:
                prom.rollback()
            except RuntimeError:
                pass
    tracer.close()


def test_a_stress_1_parallel_processes_tight_caps_and_state_equality(tmp_path: Path) -> None:
    """A-stress-1: N=8 processes x T=2 threads against cap_calls=5 and tight cap_tokens."""

    db_path = tmp_path / "judge_budget.sqlite3"
    trace_dir = tmp_path / "traces"
    cap_calls = 5
    cap_tokens = 450

    # Initialize DB once before spawning workers.
    SqliteBudgetLedger(db_path, classifier="stress_a", cap_calls=cap_calls, cap_tokens=cap_tokens)

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_a_stress_1_worker,
            args=(str(db_path), str(trace_dir), cap_calls, cap_tokens, wid, 2),
        )
        for wid in range(8)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    replayed = validate_protocol_a_traces([trace_dir], cap_calls=cap_calls, cap_tokens=cap_tokens)
    ledger = SqliteBudgetLedger(
        db_path, classifier="stress_a", cap_calls=cap_calls, cap_tokens=cap_tokens
    )
    db_rows = {
        (r.window_id, r.call_id, r.attempt): (
            r.status,
            r.reserved_tokens,
            r.actual_tokens,
            r.tokens_known,
            r.charge_tokens,
            r.overage_anomaly,
        )
        for r in ledger.list_rows()
    }
    replayed_rows = {
        k: (
            v.status,
            v.reserved_tokens,
            v.actual_tokens,
            v.tokens_known,
            v.charge_tokens,
            v.overage_anomaly,
        )
        for k, v in replayed.rows.items()
    }
    assert db_rows == replayed_rows
    summary = ledger.summary()
    assert summary.cap_check_ok is True
    assert summary.spent_calls + summary.active_reserved_calls <= cap_calls
    assert summary.spent_known + summary.unknown_charges + summary.active_reserved <= cap_tokens


def test_a_stress_2_mixed_outcomes_replays_and_state_equality(tmp_path: Path) -> None:
    """A-stress-2: mixed reserve/settle/retry with replays across processes."""

    db_path = tmp_path / "judge_budget.sqlite3"
    trace_dir = tmp_path / "traces"
    cap_calls = 20
    cap_tokens = 2000
    SqliteBudgetLedger(db_path, classifier="stress_a2", cap_calls=cap_calls, cap_tokens=cap_tokens)

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_a_stress_2_worker,
            args=(str(db_path), str(trace_dir), cap_calls, cap_tokens, wid),
        )
        for wid in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    replayed = validate_protocol_a_traces([trace_dir], cap_calls=cap_calls, cap_tokens=cap_tokens)
    ledger = SqliteBudgetLedger(
        db_path, classifier="stress_a2", cap_calls=cap_calls, cap_tokens=cap_tokens
    )
    db_rows = {
        (r.window_id, r.call_id, r.attempt): (r.status, r.charge_tokens, r.tokens_known)
        for r in ledger.list_rows()
    }
    replayed_rows = {
        k: (v.status, v.charge_tokens, v.tokens_known) for k, v in replayed.rows.items()
    }
    assert db_rows == replayed_rows
    assert ledger.summary().cap_check_ok is True


def test_b_stress_1_serve_under_load_with_cross_process_promote_reject_rollback(
    tmp_path: Path,
) -> None:
    """B-stress-1: hc serve observes cross-process promotions lock-free and never serves rejected."""

    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    trace_dir = tmp_path / "traces"

    cfg = load_config_dict(
        {
            "runtime": {"artifact_dir": str(art_dir), "state_dir": str(state_dir)},
            "classifiers": {
                "demo": {
                    "labels": ["a"],
                    "default_profile": "balanced",
                    "active_profiles": ["balanced"],
                }
            },
        }
    )
    catalog = ClassifierCatalog(cfg)
    v1 = catalog.train(
        "demo",
        [Item(id="1", text="alpha"), Item(id="2", text="beta")],
        [["a"], []],
    )
    assert v1 == "v0001"

    server = build_server(catalog, host="127.0.0.1", port=0, preload=True)
    observed_versions: set[str] = set()

    with DaemonRunner(server) as runner:
        ctx = multiprocessing.get_context("spawn")
        writer = ctx.Process(
            target=_b_writer_worker,
            args=(str(art_dir), str(state_dir), str(trace_dir), "demo", 0, 6),
        )
        writer.start()

        def call_classify() -> str:
            req = urllib.request.Request(
                f"{runner.url}/classify",
                data=json.dumps({"classifier_id": "demo", "items": ["alpha", "beta"]}).encode(
                    "utf-8"
                ),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            vers = {p["artifact_version"] for p in data["predictions"]}
            assert len(vers) == 1, f"torn version within single response: {vers}"
            return next(iter(vers))

        while writer.is_alive():
            observed_versions.add(call_classify())
        writer.join(timeout=30)
        assert writer.exitcode == 0
        # Final call after writer finishes must observe the latest cross-process current.
        final_ver = call_classify()
        observed_versions.add(final_ver)

        # Verify /metrics reports clean promotion checks and zero violations.
        with urllib.request.urlopen(f"{runner.url}/metrics", timeout=5.0) as mresp:
            metrics = json.loads(mresp.read().decode("utf-8"))
        assert metrics["promotion_checks"]["demo"]["current_promoted_ok"] is True
        assert metrics["protocol_violations"] == {}

    store = ArtifactStore(art_dir, "demo")
    prom = PromotionStore(store)
    promoted = prom.promoted_versions()
    assert observed_versions.issubset(promoted)
    assert final_ver == store.read_current_target()
    assert len(observed_versions) >= 2


def test_b_stress_2_concurrent_writers_trace_and_disk_state_equality(tmp_path: Path) -> None:
    """B-stress-2: two concurrent writer processes -> trace validator state == on-disk state."""

    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    trace_dir = tmp_path / "traces"

    init_tracer = TransitionTracer(trace_dir, run_id="init")
    store = ArtifactStore(art_dir, "demo")
    lock = ClassifierLock(state_dir, "demo")
    prom = PromotionStore(store, lock=lock, tracer=init_tracer)
    prom.train_publish(_fit_head("a"), _profiles())
    init_tracer.close()

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_b_writer_worker,
            args=(str(art_dir), str(state_dir), str(trace_dir), "demo", wid, 5),
        )
        for wid in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    replayed = validate_protocol_b_traces([trace_dir])
    on_disk_current = store.read_current_target()
    on_disk_history = prom.history()
    assert on_disk_current == replayed.current
    assert on_disk_history == replayed.history
    assert prom.current_promoted_check() is True
