"""concurrency, protocol conformance, and unit tests for the three-layer hc loop."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time

import pytest

from hybrid_classifier.loop.allocator import (
    ALL_STRATEGIES,
    EXPLOIT_STRATEGIES,
    RegimeSnapshot,
    StrategyAllocator,
)
from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.loop.derivatives import (
    CycleMetricPoint,
    compute_cycle_progress,
    evaluate_cycle_gate,
    evaluate_profiles_single_pass,
    resolve_profile_thresholds,
)
from hybrid_classifier.loop.governor import (
    ResourceGovernor,
    ResourceLimits,
    unique_bundle_id,
)
from hybrid_classifier.loop.scheduler import ClassifierJobSpec, MultiClassifierScheduler
from hybrid_classifier.loop.tracks import (
    AtomicPointerStore,
    DatasetSnapshot,
    PointerConflictError,
    StaleBundleError,
    build_dataset_snapshot,
)
from hybrid_classifier.models import Item, ThresholdBand
from hybrid_classifier.monitor.system_monitor import ResourceSnapshot
from hybrid_classifier.search.protocol import (
    SearchSpace,
    TrialResult,
    default_search_registry,
)


def _make_rows(prefix: str, count: int) -> list[LabeledRow]:
    return [
        LabeledRow(
            item=Item(id=f"{prefix}-{i}", text=f"sample text {prefix} {i}"),
            labels=("pos",) if i % 2 == 0 else ("neg",),
        )
        for i in range(count)
    ]


def _fake_snapshot(
    *,
    cpu: float = 20.0,
    ram_used: float = 2000.0,
    ram_total: float = 16000.0,
    disk_free_gb: float = 50.0,
    vram_used: float | None = None,
    vram_total: float | None = None,
    bottleneck: str = "none",
) -> ResourceSnapshot:
    return ResourceSnapshot(
        stage="train",
        classifier="demo",
        cpu_percent=cpu,
        ram_used_mb=ram_used,
        ram_total_mb=ram_total,
        disk_free_gb=disk_free_gb,
        open_fds=10,
        fd_limit=1024,
        gpu_util_percent=None,
        gpu_vram_used_mb=vram_used,
        gpu_vram_total_mb=vram_total,
        bottleneck=bottleneck,
    )


def test_immutable_dataset_snapshots_and_stale_bundle_rejection(tmp_path: Path) -> None:
    store = AtomicPointerStore(tmp_path, "rco_concepts")
    snap1 = build_dataset_snapshot(
        1,
        train_rows=_make_rows("t1", 6),
        val_rows=_make_rows("v1", 2),
        eval_rows=_make_rows("e1", 4),
    )
    st1 = store.publish_snapshot(snap1)
    assert st1.active_dataset_version == 1
    assert st1.active_eval_hash == snap1.eval_hash
    assert store.load_snapshot(1).train_hash == snap1.train_hash

    # attempting to overwrite dataset_v1 must fail.
    with pytest.raises(ValueError, match="expected next immutable dataset_version=2"):
        store.publish_snapshot(snap1)

    # track b appends into dataset_v2 without mutating dataset_v1.
    snap2 = build_dataset_snapshot(
        2,
        train_rows=_make_rows("t2", 10),
        val_rows=_make_rows("v2", 3),
        eval_rows=_make_rows("e1", 4),
    )
    st2 = store.publish_snapshot(snap2)
    assert st2.active_dataset_version == 2
    assert store.load_snapshot(1).row_counts["train"] == 6
    assert store.load_snapshot(2).row_counts["train"] == 10

    # stale bundle from dataset_v1 is rejected by track c.
    with pytest.raises(StaleBundleError):
        store.promote_to_shadow(
            "m-v1",
            dataset_version=1,
            eval_hash=snap1.eval_hash,
            expected_generation=st2.pointer_generation,
        )

    # wrong eval_hash for dataset_v2 is also rejected.
    with pytest.raises(StaleBundleError):
        store.promote_to_shadow(
            "m-bad-hash",
            dataset_version=2,
            eval_hash="deadbeef" * 8,
            expected_generation=st2.pointer_generation,
        )

    # fresh bundle matching (dataset_v2, snap2.eval_hash) promotes cleanly.
    st3 = store.promote_to_shadow(
        "m-v2",
        dataset_version=2,
        eval_hash=snap2.eval_hash,
        expected_generation=st2.pointer_generation,
    )
    assert st3.v_shadow == "m-v2"
    assert st3.pointer_generation == st2.pointer_generation + 1


def test_track_c_only_pause_leaves_tracks_a_and_b_active(tmp_path: Path) -> None:
    store = AtomicPointerStore(tmp_path, "mill_wake")
    snap1 = build_dataset_snapshot(1, train_rows=_make_rows("t1", 4), eval_rows=_make_rows("e1", 4))
    st1 = store.publish_snapshot(snap1)
    st2 = store.promote_to_shadow(
        "m-1",
        dataset_version=1,
        eval_hash=snap1.eval_hash,
        expected_generation=st1.pointer_generation,
    )
    st3 = store.promote_shadow_to_live(expected_generation=st2.pointer_generation)
    assert st3.v_live == "m-1"

    paused = store.set_track_c_state("paused_for_debug", reason="flat metric on cycle 3")
    assert paused.track_c_state == "paused_for_debug"

    # track a serving reads remain unblocked.
    serving = store.read_serving_pointers()
    assert serving.v_live == "m-1"

    # track b collection continues publishing dataset_v2 while track c is paused.
    snap2 = build_dataset_snapshot(2, train_rows=_make_rows("t2", 8), eval_rows=_make_rows("e1", 4))
    st4 = store.publish_snapshot(snap2)
    assert st4.active_dataset_version == 2
    assert st4.track_c_state == "paused_for_debug"

    # track c cannot stage or promote while paused_for_debug.
    with pytest.raises(RuntimeError, match="paused_for_debug"):
        store.promote_to_shadow(
            "m-2",
            dataset_version=2,
            eval_hash=snap2.eval_hash,
            expected_generation=st4.pointer_generation,
        )

    # resuming track c unblocks promotion.
    resumed = store.resume_track_c(reason="label bug fixed")
    assert resumed.track_c_state == "idle"
    promoted = store.promote_to_shadow(
        "m-2",
        dataset_version=2,
        eval_hash=snap2.eval_hash,
        expected_generation=resumed.pointer_generation,
    )
    assert promoted.v_shadow == "m-2"


def test_cas_rollback_vs_concurrent_promotion_race(tmp_path: Path) -> None:
    store = AtomicPointerStore(tmp_path, "rco_suspects")
    snap1 = build_dataset_snapshot(1, train_rows=_make_rows("t1", 4), eval_rows=_make_rows("e1", 4))
    st = store.publish_snapshot(snap1)
    st = store.promote_to_shadow(
        "v1", dataset_version=1, eval_hash=snap1.eval_hash, expected_generation=st.pointer_generation
    )
    st = store.promote_shadow_to_live(expected_generation=st.pointer_generation)
    st = store.promote_to_shadow(
        "v2", dataset_version=1, eval_hash=snap1.eval_hash, expected_generation=st.pointer_generation
    )
    st = store.promote_shadow_to_live(expected_generation=st.pointer_generation)
    st = store.promote_to_shadow(
        "v3", dataset_version=1, eval_hash=snap1.eval_hash, expected_generation=st.pointer_generation
    )
    assert st.v_live == "v2"
    assert st.previous_live == "v1"
    assert st.v_shadow == "v3"

    # both rollback and shadow->live promotion observe the same pointer_generation and race.
    shared_gen = st.pointer_generation
    barrier = threading.Barrier(2)
    outcomes: dict[str, str] = {}

    def do_rollback() -> None:
        barrier.wait()
        try:
            store.rollback_live(expected_generation=shared_gen)
            outcomes["rollback"] = "ok"
        except PointerConflictError:
            outcomes["rollback"] = "conflict"

    def do_promote() -> None:
        barrier.wait()
        try:
            store.promote_shadow_to_live(expected_generation=shared_gen, expected_shadow="v3")
            outcomes["promote"] = "ok"
        except PointerConflictError:
            outcomes["promote"] = "conflict"

    t1 = threading.Thread(target=do_rollback)
    t2 = threading.Thread(target=do_promote)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # exactly one winner and one cas conflict; never a lost update or torn state.
    assert sorted(outcomes.values()) == ["conflict", "ok"]
    final_state = store.read()
    assert final_state.pointer_generation == shared_gen + 1
    if outcomes["rollback"] == "ok":
        assert final_state.v_live == "v1"
        assert final_state.v_shadow is None
    else:
        assert final_state.v_live == "v3"
        assert final_state.previous_live == "v2"


def test_multithreaded_lock_free_track_a_readers_never_see_torn_pointer_swap(
    tmp_path: Path,
) -> None:
    store = AtomicPointerStore(tmp_path, "mill_topics")
    snap1 = build_dataset_snapshot(1, train_rows=_make_rows("t1", 4), eval_rows=_make_rows("e1", 4))
    st = store.publish_snapshot(snap1)
    st = store.promote_to_shadow(
        "v0", dataset_version=1, eval_hash=snap1.eval_hash, expected_generation=st.pointer_generation
    )
    st = store.promote_shadow_to_live(expected_generation=st.pointer_generation)

    stop = threading.Event()
    errors: list[Exception] = []
    valid_versions = {None, *(f"v{i}" for i in range(25))}

    def reader() -> None:
        last_gen = 0
        while not stop.is_set():
            try:
                sp = store.read_serving_pointers()
                assert sp.pointer_generation >= last_gen
                assert sp.v_live in valid_versions
                assert sp.v_shadow in valid_versions
                last_gen = sp.pointer_generation
            except Exception as exc:  # pragma: no cover - assertion failure capture
                errors.append(exc)
                return

    readers = [threading.Thread(target=reader) for _ in range(4)]
    for r in readers:
        r.start()
    try:
        cur = st
        for i in range(1, 20):
            cur = store.promote_to_shadow(
                f"v{i}",
                dataset_version=1,
                eval_hash=snap1.eval_hash,
                expected_generation=cur.pointer_generation,
            )
            cur = store.promote_shadow_to_live(expected_generation=cur.pointer_generation)
    finally:
        stop.set()
        for r in readers:
            r.join()

    assert not errors
    assert store.read().v_live == "v19"


def test_cycle_derivatives_and_gate_decisions() -> None:
    pts = [
        CycleMetricPoint(1, "micro_f1", 0.70, 0.5, 1, "eh1", train_metric=0.76, min_class_support=20),
        CycleMetricPoint(2, "micro_f1", 0.78, 0.5, 1, "eh1", train_metric=0.82, min_class_support=20),
        CycleMetricPoint(3, "micro_f1", 0.82, 0.5, 1, "eh1", train_metric=0.85, min_class_support=20),
    ]
    progress = compute_cycle_progress(pts)
    assert progress[0].delta_metric is None
    assert progress[1].delta_metric == pytest.approx(0.08)
    assert progress[1].rate_per_hour == pytest.approx(0.16)
    assert progress[1].acceleration is None
    assert progress[2].delta_metric == pytest.approx(0.04)
    assert progress[2].acceleration == pytest.approx(-0.04)
    assert progress[2].train_eval_gap == pytest.approx(0.03)

    # below target and improving -> continue.
    d_cont = evaluate_cycle_gate(pts, target_metric=0.85)
    assert d_cont.action == "continue"

    # clears target -> promote_shadow; with shadow_verified -> promote_live.
    pts_pass = pts + [CycleMetricPoint(4, "micro_f1", 0.86, 0.5, 1, "eh1", min_class_support=20)]
    assert evaluate_cycle_gate(pts_pass, target_metric=0.85).action == "promote_shadow"
    assert (
        evaluate_cycle_gate(pts_pass, target_metric=0.85, shadow_verified=True).action
        == "promote_live"
    )

    # data-starved weak class -> needs_more_data.
    pts_starved = pts + [CycleMetricPoint(4, "micro_f1", 0.82, 0.5, 1, "eh1", min_class_support=2)]
    assert evaluate_cycle_gate(pts_starved, target_metric=0.85, min_class_support=5).action == "needs_more_data"

    # regressed after diverse exploration -> paused_for_debug.
    pts_reg = pts + [CycleMetricPoint(4, "micro_f1", 0.80, 0.5, 1, "eh1", min_class_support=20)]
    d_pause = evaluate_cycle_gate(pts_reg, target_metric=0.85, diverse_exploration_exhausted=True)
    assert d_pause.action == "paused_for_debug"
    assert any("regressed" in r for r in d_pause.reasons)


def test_simultaneous_multi_profile_scoring_and_precedence() -> None:
    scores = [0.92, 0.72, 0.50, 0.35, 0.15, 0.88, 0.42, 0.20]
    gold = [1, 1, 1, 0, 0, 1, 0, 0]

    # cli profile overrides config profile.
    active, _, _ = resolve_profile_thresholds(config_profile="recall", cli_profile="precision")
    assert active == "precision"

    summary = evaluate_profiles_single_pass(
        scores,
        gold,
        config_profile="balanced",
        cli_profile="recall",
    )
    assert summary.active_profile == "recall"
    assert set(summary.profiles.keys()) == {"recall", "balanced", "precision"}
    assert summary.profiles["recall"].recall >= summary.profiles["precision"].recall
    assert summary.profiles["precision"].precision >= summary.profiles["recall"].precision
    assert len(summary.pareto_profiles) >= 1

    # multi-label with per-class threshold override.
    multi_scores = [
        {"alpha": 0.62, "beta": 0.25},
        {"alpha": 0.45, "beta": 0.85},
    ]
    multi_gold = [["alpha"], ["beta"]]
    override = {"precision": {"alpha": ThresholdBand(low=0.30, high=0.60, source="override:alpha")}}
    ms = evaluate_profiles_single_pass(
        multi_scores,
        multi_gold,
        labels=("alpha", "beta"),
        per_class_overrides=override,
    )
    assert ms.profiles["precision"].precision == pytest.approx(1.0)
    assert ms.profiles["precision"].recall == pytest.approx(1.0)


def test_strategy_allocator_explore_exploit_exponential_backoff_and_regime_reset() -> None:
    alloc = StrategyAllocator(max_backoff=8, growth_reset_threshold=0.20)
    r1 = RegimeSnapshot(dataset_version=1, total_rows=100, class_count=4, feature_signature="sig-a")

    # far below target (hard classifier) -> wide exploration.
    plan_explore = alloc.allocate(
        current_metric=0.55,
        target_metric=0.85,
        total_trial_budget=16,
        resource_tier="burst",
        regime=r1,
        untried_families=("lora", "contrastive"),
    )
    assert plan_explore.mode == "explore"
    assert len(plan_explore.selected_strategies) == len(ALL_STRATEGIES)
    assert sum(plan_explore.trial_budget_by_strategy.values()) == 16

    # close to target -> exploit narrow set (local_search / bayesian).
    plan_exploit = alloc.allocate(
        current_metric=0.84,
        target_metric=0.85,
        total_trial_budget=6,
        resource_tier="normal",
    )
    assert plan_exploit.mode == "exploit"
    assert set(plan_exploit.selected_strategies).issubset(set(EXPLOIT_STRATEGIES))

    # exponential backoff: 1 -> 2 -> 4 -> 8 (capped at 8, never permanently pruned).
    assert alloc.record_outcome("grid", improved_top_k=False).wait_interval == 1
    assert alloc.record_outcome("grid", improved_top_k=False).wait_interval == 2
    assert alloc.record_outcome("grid", improved_top_k=False).wait_interval == 4
    assert alloc.record_outcome("grid", improved_top_k=False).wait_interval == 8
    assert alloc.record_outcome("grid", improved_top_k=False).wait_interval == 8
    assert alloc.state_for("grid").cycles_until_eligible == 8

    # small row growth (< 20%) does not reset backoff.
    r_small = RegimeSnapshot(dataset_version=2, total_rows=110, class_count=4, feature_signature="sig-a")
    reset_small, _ = alloc.check_regime_reset(r_small)
    assert not reset_small
    assert alloc.state_for("grid").wait_interval == 8

    # meaningful row growth (>= 20%) resets all backoffs to 1.
    r_big = RegimeSnapshot(dataset_version=3, total_rows=125, class_count=4, feature_signature="sig-a")
    reset_big, reasons = alloc.check_regime_reset(r_big)
    assert reset_big
    assert any("grew" in r for r in reasons)
    assert alloc.state_for("grid").wait_interval == 1
    assert alloc.state_for("grid").cycles_until_eligible == 0

    # new feature signature or manual resume also resets backoff.
    alloc.record_outcome("evolutionary", improved_top_k=False)
    alloc.record_outcome("evolutionary", improved_top_k=False)
    assert alloc.state_for("evolutionary").wait_interval == 2
    r_resume = RegimeSnapshot(
        dataset_version=3, total_rows=125, class_count=4, feature_signature="sig-a", resume_count=1
    )
    reset_resume, resume_reasons = alloc.check_regime_reset(r_resume)
    assert reset_resume
    assert any("resumed" in r for r in resume_reasons)
    assert alloc.state_for("evolutionary").wait_interval == 1

    # round-trip serialization.
    restored = StrategyAllocator.from_dict(alloc.to_dict())
    assert restored.state_for("evolutionary").wait_interval == 1


def test_concurrent_adaptive_search_strategies_have_isolated_per_run_state() -> None:
    reg = default_search_registry()
    adaptive = ("bayesian", "evolutionary", "bandit", "local_search", "hyperband")

    # every get() returns a fresh distinct object.
    for name in adaptive:
        a = reg.get(name)
        b = reg.get(name)
        assert a is not b

    # run concurrent plan() calls with different max_trials from one shared registry.
    space = SearchSpace(
        classifier="demo",
        encoders=({"type": "hash_projection", "dims": 64}, {"type": "hash_projection", "dims": 128}),
        heads=({"type": "linear_logistic"}, {"type": "prototype"}),
        profiles=("balanced",),
        hyperparams={"l2": (0.1, 1.0), "lr": (0.05, 0.1)},
    )

    def run_one(args: tuple[str, int, int]) -> tuple[str, int, int]:
        name, max_trials, seed = args
        strat = reg.get(name)
        specs = strat.plan(space, max_trials=max_trials, seed=seed)
        assert len(specs) <= max_trials
        # verify internal _max_trials (if present) was not clobbered by another thread.
        if hasattr(strat, "_max_trials"):
            assert getattr(strat, "_max_trials") == max_trials
        return name, max_trials, len(specs)

    jobs = [(name, 4 + (i % 3) * 2, 100 + i) for i, name in enumerate(adaptive * 4)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_one, jobs))
    assert len(results) == len(jobs)


def test_multi_classifier_scheduler_fairness_skip_and_failure_isolation() -> None:
    fast = ClassifierJobSpec(
        classifier="fast_cls",
        dataset_version=3,
        last_trained_dataset_version=2,
        rate_per_hour=0.50,
        current_metric=0.70,
        target_metric=0.90,
    )
    slow = ClassifierJobSpec(
        classifier="slow_cls",
        dataset_version=2,
        last_trained_dataset_version=2,
        rate_per_hour=0.01,
        current_metric=0.75,
        target_metric=0.90,
    )
    paused = ClassifierJobSpec(
        classifier="paused_cls",
        dataset_version=5,
        last_trained_dataset_version=1,
        track_c_state="paused_for_debug",
    )
    done = ClassifierJobSpec(
        classifier="done_cls",
        dataset_version=2,
        last_trained_dataset_version=2,
        current_metric=0.92,
        target_metric=0.85,
    )
    broken = ClassifierJobSpec(
        classifier="broken_cls",
        dataset_version=4,
        last_trained_dataset_version=1,
        rate_per_hour=0.40,
        current_metric=0.50,
        target_metric=0.90,
    )

    sched = MultiClassifierScheduler(
        [fast, slow, paused, done, broken],
        max_starvation_cycles=2,
    )

    ran_order: list[str] = []

    def worker(job: ClassifierJobSpec) -> None:
        if job.classifier == "broken_cls":
            raise RuntimeError("simulated training error")
        ran_order.append(job.classifier)

    # cycle 1 with max_slots=2: fast and broken run (broken isolated); slow waits (waiting=1).
    rep1 = sched.run_cycle(worker, max_slots=2)
    assert rep1.skipped["paused_cls"] == "paused_for_debug"
    assert rep1.skipped["done_cls"] == "unchanged_and_at_target"
    assert "broken_cls" in rep1.failed
    assert "fast_cls" in rep1.executed
    assert sched.get("slow_cls").waiting_cycles == 1

    # cycle 2 with max_slots=1: fast runs again; slow hits waiting_cycles=2 (max_starvation_cycles).
    sched.get("broken_cls").track_c_state = "paused_for_debug"
    rep2 = sched.run_cycle(worker, max_slots=1)
    assert rep2.executed == ("fast_cls",)
    assert sched.get("slow_cls").waiting_cycles == 2

    # cycle 3 with max_slots=1: starvation guard forces slow_cls to run first!
    rep3 = sched.run_cycle(worker, max_slots=1)
    assert rep3.executed == ("slow_cls",)
    assert sched.get("slow_cls").waiting_cycles == 0


def test_resource_governor_backpressure_and_multihost_atomic_leases(tmp_path: Path) -> None:
    limits = ResourceLimits(
        max_cpu_percent=85.0,
        max_ram_percent=85.0,
        max_vram_percent=85.0,
        min_disk_free_gb=2.0,
        max_workers=4,
    )

    # abundant headroom -> burst tier.
    gov_ok = ResourceGovernor(limits, snapshot_provider=lambda s, c: _fake_snapshot(cpu=15.0))
    dec_ok = gov_ok.assess(requested_workers=4)
    assert dec_ok.allowed and dec_ok.tier == "burst" and dec_ok.recommended_workers == 4

    # disk backpressure -> cleanly deferred without deadlock.
    gov_disk = ResourceGovernor(
        limits, snapshot_provider=lambda s, c: _fake_snapshot(disk_free_gb=0.5, bottleneck="disk")
    )
    dec_disk = gov_disk.assess(requested_workers=4)
    assert not dec_disk.allowed and dec_disk.recommended_workers == 0 and dec_disk.bottleneck == "disk"

    # vram backpressure -> cleanly deferred.
    gov_vram = ResourceGovernor(
        limits,
        snapshot_provider=lambda s, c: _fake_snapshot(
            vram_used=7600.0, vram_total=8000.0, bottleneck="gpu_vram"
        ),
    )
    dec_vram = gov_vram.assess(requested_workers=4)
    assert not dec_vram.allowed and dec_vram.bottleneck == "gpu_vram"

    # scheduler integrates cleanly with governor backpressure.
    sched = MultiClassifierScheduler([ClassifierJobSpec("c1", dataset_version=2)])
    rep = sched.run_cycle(lambda job: None, governor=gov_vram)
    assert rep.executed == ()
    assert rep.deferred_by_governor == ("c1",)

    # multi-host concurrent atomic leases produce distinct env-stamped bundle ids.
    lease_dir = tmp_path / "leases"
    hosts = [
        ("env-workstation", "gpu"),
        ("env-box", "cpu"),
        ("env-aws-1", "cloud_vm"),
        ("env-docker-1", "docker"),
    ]
    bundle_ids: list[str] = []

    def take_lease(pair: tuple[str, str]) -> str:
        env_id, host_class = pair
        with gov_ok.lease(lease_dir, classifier="rco_concepts", env_id=env_id, host_class=host_class) as held:
            assert held.lease_path.exists()
            raw = json.loads(held.lease_path.read_text(encoding="utf-8"))
            assert raw["env_id"] == env_id
            assert raw["host_class"] == host_class
            return held.bundle_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        bundle_ids = list(pool.map(take_lease, hosts * 3))
    assert len(bundle_ids) == len(set(bundle_ids))
    # all lease files cleaned up on exit.
    assert list(lease_dir.glob("lease-*.json")) == []

    # expired lease reaping.
    expired = gov_ok.acquire_lease(lease_dir, classifier="rco_concepts", ttl_s=0.01)
    time.sleep(0.02)
    assert gov_ok.reap_expired_leases(lease_dir) >= 1
    assert not expired.lease_path.exists()
    assert unique_bundle_id("demo", env_id="env-a", host_class="cpu") != unique_bundle_id(
        "demo", env_id="env-a", host_class="cpu"
    )


def test_promela_loop_model_present_and_verifies_when_spin_available(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    model = repo_root / "docs" / "protocol" / "hc_loop.pml"
    assert model.exists()
    text = model.read_text(encoding="utf-8")
    assert "ltl c_track_a_liveness" in text
    assert "ltl c_no_starvation" in text

    spin_bin = shutil.which("spin")
    gcc_bin = shutil.which("gcc")
    if spin_bin and gcc_bin:
        subprocess.run([spin_bin, "-a", str(model)], cwd=tmp_path, check=True, capture_output=True)
        subprocess.run(
            [gcc_bin, "-O1", "-DSAFETY", "-DNOCLAIM", "-o", "pan", "pan.c"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
        proc = subprocess.run(
            [str(tmp_path / "pan"), "-m50000"],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "errors: 0" in proc.stdout
