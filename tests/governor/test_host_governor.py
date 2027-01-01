"""tests for the host-level file-locked admission governor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

from hybrid_classifier.models import ResourceSnapshot


def _snapshot(
    *,
    cpu: float = 10.0,
    ram_used: float = 1000.0,
    ram_total: float = 16000.0,
    disk_free_gb: float = 50.0,
    vram_used: float | None = None,
    vram_total: float | None = None,
    bottleneck: str = "none",
) -> ResourceSnapshot:
    return ResourceSnapshot(
        stage="test",
        classifier=None,
        cpu_percent=cpu,
        ram_used_mb=ram_used,
        ram_total_mb=ram_total,
        disk_free_gb=disk_free_gb,
        open_fds=10,
        fd_limit=1024,
        gpu_vram_used_mb=vram_used,
        gpu_vram_total_mb=vram_total,
        bottleneck=bottleneck,
    )


class _Clock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _governor(tmp_path: Path, *, max_workers: int = 4, clock=None, **snap_kwargs):
    from hybrid_classifier.governor import HostGovernor, ResourceLimits

    kwargs = {}
    if clock is not None:
        kwargs["clock"] = clock
    return HostGovernor(
        ResourceLimits(max_workers=max_workers),
        snapshot_provider=lambda s, c: _snapshot(**snap_kwargs),
        env_id="env-test",
        state_dir=tmp_path / "gov",
        **kwargs,
    )


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_cross_process_admission_never_exceeds_worker_slots(tmp_path: Path) -> None:
    from hybrid_classifier.governor import ResourceLimits

    state_dir = tmp_path / "gov"
    state_dir.mkdir()
    max_workers = 2
    workers = 6
    script = textwrap.dedent(
        f"""
        import os, sys, time
        from pathlib import Path
        sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / "src")!r})
        from hybrid_classifier.governor import HostGovernor, ResourceLimits
        from hybrid_classifier.models import ResourceSnapshot

        def snap(stage, classifier):
            return ResourceSnapshot(
                stage=stage, classifier=classifier, cpu_percent=5.0,
                ram_used_mb=100.0, ram_total_mb=16000.0, disk_free_gb=50.0,
                open_fds=1, fd_limit=100,
            )

        gov = HostGovernor(
            ResourceLimits(max_workers={max_workers}),
            snapshot_provider=snap,
            env_id="env-test",
            state_dir={str(state_dir)!r},
        )
        events = Path({str(tmp_path / "events")!r})
        events.mkdir(exist_ok=True)
        tag = str(os.getpid())

        def record(kind):
            (events / (kind + "-" + tag)).write_text(repr(time.time()), encoding="utf-8")

        deadline = time.time() + 10.0
        while True:
            result = gov.admit("race", requested_workers=1, ttl_s=60.0)
            if result.lease is not None:
                record("start")
                time.sleep(0.3)
                record("end")
                gov.release_slot(result.lease)
                break
            if time.time() > deadline:
                record("gaveup")
                break
            time.sleep(0.01)
        """
    )
    procs = [subprocess.Popen([sys.executable, "-c", script]) for _ in range(workers)]
    for proc in procs:
        assert proc.wait(timeout=60) == 0

    events = tmp_path / "events"
    assert not list(events.glob("gaveup-*"))
    spans = []
    for start_file in events.glob("start-*"):
        pid = start_file.name.split("-", 1)[1]
        end_file = events / ("end-" + pid)
        assert end_file.exists()
        spans.append((float(start_file.read_text()), float(end_file.read_text())))
    assert len(spans) == workers
    # sweep line: count admitted processes whose held intervals overlap
    points = [(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans]
    points.sort(key=lambda item: (item[0], item[1]))
    current = 0
    peak = 0
    for _, delta in points:
        current += delta
        peak = max(peak, current)
    assert peak <= max_workers
    assert peak >= 1
    assert ResourceLimits(max_workers=max_workers).max_workers == max_workers
    from hybrid_classifier.governor import HostGovernor

    gov = HostGovernor(state_dir=state_dir, env_id="env-test")
    assert gov.list_active_slots() == []


def test_dead_pid_reaped_before_ttl(tmp_path: Path) -> None:
    from hybrid_classifier.governor import HostLease

    clock = _Clock()
    gov = _governor(tmp_path, max_workers=1, clock=clock)
    dead = HostLease(
        lease_id="deadlease",
        classifier="c",
        env_id="env-test",
        host_class="cpu",
        bundle_id="b",
        acquired_at="t",
        expires_at=clock.now + 300.0,
        pid=_dead_pid(),
        reserved_workers=1,
        heartbeat_at=clock.now,
    )
    other_host = HostLease(
        lease_id="remotelease",
        classifier="c",
        env_id="env-other",
        host_class="cpu",
        bundle_id="b2",
        acquired_at="t",
        expires_at=clock.now + 300.0,
        pid=dead.pid,
        reserved_workers=0,
        heartbeat_at=clock.now,
    )
    gov.slots.slots_path.parent.mkdir(parents=True, exist_ok=True)
    gov.slots.slots_path.write_text(
        json.dumps({"schema_version": 1, "leases": [dead.to_dict(), other_host.to_dict()]}),
        encoding="utf-8",
    )
    active = gov.list_active_slots()
    ids = {lease.lease_id for lease in active}
    assert "deadlease" not in ids
    # a lease stamped with another env_id is not pid-checked on this host
    assert "remotelease" in ids

    gov.slots.release_slot("remotelease")
    result = gov.admit("c", ttl_s=300.0)
    assert result.lease is not None
    assert result.decision.action == "admit"


def test_heartbeat_keeps_lease_alive_past_initial_ttl(tmp_path: Path) -> None:
    clock = _Clock()
    gov = _governor(tmp_path, clock=clock)
    result = gov.admit("long", ttl_s=300.0)
    assert result.lease is not None
    lease_id = result.lease.lease_id

    clock.now += 250.0
    renewed = gov.heartbeat(lease_id, ttl_s=300.0)
    assert renewed is not None
    assert renewed.heartbeat_at == clock.now
    assert renewed.expires_at == clock.now + 300.0

    clock.now += 100.0  # 350s after acquire, past the initial 300s ttl
    active = gov.list_active_slots()
    assert [lease.lease_id for lease in active] == [lease_id]

    clock.now += 201.0  # past the renewed expiry without another heartbeat
    assert gov.list_active_slots() == []
    assert gov.heartbeat(lease_id) is None


def test_admit_throttle_and_drain_states(tmp_path: Path) -> None:
    gov = _governor(tmp_path / "admit", max_workers=4)
    first = gov.admit("a", requested_workers=2)
    assert first.decision.allowed
    assert first.decision.action == "admit"
    assert first.lease is not None
    assert first.lease.reserved_workers == 2
    assert first.decision.snapshot

    throttled = _governor(tmp_path / "throttle", max_workers=4, cpu=70.0)
    second = throttled.admit("b", requested_workers=4)
    assert second.decision.allowed
    assert second.decision.action == "throttle"
    assert second.lease is not None
    assert second.lease.reserved_workers <= second.decision.recommended_workers

    # worker slots exhausted by reservations -> throttle, not admitted
    full = _governor(tmp_path / "full", max_workers=2)
    a = full.admit("a", requested_workers=2)
    assert a.lease is not None
    b = full.admit("b", requested_workers=1)
    assert b.lease is None
    assert not b.decision.allowed
    assert b.decision.action == "throttle"
    assert b.decision.bottleneck == "workers"
    assert b.decision.reserved_workers == 2
    assert b.decision.active_leases == 1

    drain = _governor(tmp_path / "drain", max_workers=4)
    held = drain.admit("held")
    assert held.lease is not None
    drain.set_drain(True)
    blocked = drain.admit("new")
    assert blocked.lease is None
    assert blocked.decision.action == "drain"
    assert not blocked.decision.allowed
    # existing lease still releases cleanly while draining
    assert drain.release_slot(held.lease)
    assert drain.list_active_slots() == []
    drain.set_drain(False)
    again = drain.admit("new")
    assert again.lease is not None
    assert again.decision.action == "admit"


def test_reserved_vram_triggers_backpressure(tmp_path: Path) -> None:
    from hybrid_classifier.governor import HostGovernor, ResourceLimits, ResourceReservation

    live = {"used": 1000.0}
    gov = HostGovernor(
        ResourceLimits(max_workers=4),
        snapshot_provider=lambda s, c: _snapshot(vram_used=live["used"], vram_total=8000.0),
        env_id="env-test",
        state_dir=tmp_path / "gov",
    )
    # a single request whose own reservation would cross the vram limit is refused
    too_big = gov.admit("gpu-big", reservation=ResourceReservation(vram_mb=6500.0, workers=1))
    assert too_big.lease is None
    assert too_big.decision.bottleneck == "gpu_vram"

    first = gov.admit("gpu-a", reservation=ResourceReservation(vram_mb=3000.0, workers=1))
    assert first.lease is not None
    assert first.decision.allowed

    # live usage grows; live 4000 + reserved 3000 = 7000 of 8000 (87.5% >= 85%)
    live["used"] = 4000.0
    second = gov.admit("gpu-b", reservation=ResourceReservation(vram_mb=100.0, workers=1))
    assert second.lease is None
    assert not second.decision.allowed
    assert second.decision.bottleneck == "gpu_vram"
    assert second.decision.action == "throttle"
    assert second.decision.reserved_vram_mb == 3000.0

    gov.release_slot(first.lease)
    third = gov.admit("gpu-b", reservation=ResourceReservation(vram_mb=500.0, workers=1))
    assert third.lease is not None


def test_reserved_ram_triggers_backpressure(tmp_path: Path) -> None:
    from hybrid_classifier.governor import ResourceReservation

    from hybrid_classifier.governor import HostGovernor, ResourceLimits

    live = {"used": 1000.0}
    gov = HostGovernor(
        ResourceLimits(max_workers=4),
        snapshot_provider=lambda s, c: _snapshot(ram_used=live["used"], ram_total=10000.0),
        env_id="env-test",
        state_dir=tmp_path / "gov",
    )
    first = gov.admit("ram-a", reservation=ResourceReservation(ram_mb=4000.0))
    assert first.lease is not None
    # live 5000 + reserved 4000 = 9000 of 10000 (90% >= 85%)
    live["used"] = 5000.0
    second = gov.admit("ram-b", reservation=ResourceReservation(ram_mb=100.0))
    assert second.lease is None
    assert second.decision.bottleneck == "ram"


def test_missing_gpu_probe_fails_open(monkeypatch) -> None:
    from hybrid_classifier.monitor import system_monitor

    monkeypatch.setattr(system_monitor.shutil, "which", lambda name: None)
    snap = system_monitor.SystemResourceMonitor(probe_gpu=True).snapshot(stage="t")
    assert snap.gpu_vram_used_mb is None
    assert snap.gpu_vram_total_mb is None

    from hybrid_classifier.governor import HostGovernor

    gov = HostGovernor(snapshot_provider=None)
    assert gov._monitor is None
    decision = gov.assess(requested_workers=1)
    assert isinstance(decision.allowed, bool)
    assert gov._monitor is not None
    assert gov._monitor.probe_gpu is True


def test_slot_lease_context_releases_and_legacy_file_lease_still_works(tmp_path: Path) -> None:
    gov = _governor(tmp_path, max_workers=1)
    with gov.lease(classifier="slot") as result:
        assert result.lease is not None
        assert len(gov.list_active_slots()) == 1
    assert gov.list_active_slots() == []

    lease_dir = tmp_path / "leases"
    with gov.lease(lease_dir, classifier="legacy") as held:
        assert held.lease_path is not None
        assert held.lease_path.exists()
    assert list(lease_dir.glob("lease-*.json")) == []


def test_loop_governor_shim_reexports_and_legacy_behavior(tmp_path: Path) -> None:
    import hybrid_classifier.governor as new
    import hybrid_classifier.loop.governor as old
    from hybrid_classifier.loop.scheduler import ClassifierJobSpec, MultiClassifierScheduler

    for name in (
        "HostGovernor",
        "ResourceGovernor",
        "ResourceLimits",
        "ResourceReservation",
        "GovernorDecision",
        "GovernorAction",
        "HostLease",
        "ResourceTier",
        "make_bundle_id",
        "unique_bundle_id",
    ):
        assert getattr(old, name) is getattr(new, name)

    assert old.ResourceGovernor is old.HostGovernor or issubclass(
        old.ResourceGovernor, old.HostGovernor
    )
    gov = old.ResourceGovernor(
        old.ResourceLimits(max_workers=4),
        snapshot_provider=lambda s, c: _snapshot(cpu=15.0),
        state_dir=tmp_path / "gov",
    )
    decision = gov.assess(requested_workers=4)
    assert decision.allowed and decision.tier == "burst" and decision.recommended_workers == 4
    assert decision.action == "admit"

    lease_dir = tmp_path / "leases"
    held = gov.acquire_lease(lease_dir, classifier="legacy", ttl_s=0.01)
    assert held.lease_path.exists()
    time.sleep(0.02)
    assert gov.reap_expired_leases(lease_dir) >= 1
    assert not held.lease_path.exists()

    busy = old.ResourceGovernor(
        old.ResourceLimits(),
        snapshot_provider=lambda s, c: _snapshot(
            vram_used=7600.0, vram_total=8000.0, bottleneck="gpu_vram"
        ),
        state_dir=tmp_path / "gov2",
    )
    sched = MultiClassifierScheduler([ClassifierJobSpec("c1", dataset_version=2)])
    report = sched.run_cycle(lambda job: None, governor=busy)
    assert report.deferred_by_governor == ("c1",)
    assert report.governor_action == "throttle"
    assert report.to_dict()["governor_action"] == "throttle"


# ---- boxwatch pr 1 operational requirements (letter 8430) ----


def test_cpu_threads_reserved_and_thread_env(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from hybrid_classifier.governor import ResourceReservation, cpu_thread_env

    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    gov = _governor(tmp_path)
    result = gov.admit("threads", reservation=ResourceReservation(cpu_threads=3))
    assert result.lease is not None
    assert result.lease.reserved_cpu_threads == 3
    raw = json.loads(gov.slots.slots_path.read_text(encoding="utf-8"))
    assert raw["leases"][0]["reserved_cpu_threads"] == 3
    assert gov.list_active_slots()[0].reserved_cpu_threads == 3
    assert cpu_thread_env(3) == {
        "OMP_NUM_THREADS": "3",
        "OPENBLAS_NUM_THREADS": "3",
        "MKL_NUM_THREADS": "3",
    }
    with pytest.raises(ValueError):
        cpu_thread_env(0)
    with pytest.raises(ValueError):
        ResourceReservation(cpu_threads=-1)


def test_max_gpu_slots_enforced_inside_admission(tmp_path: Path) -> None:
    from hybrid_classifier.governor import HostGovernor, ResourceLimits, ResourceReservation

    assert ResourceLimits().max_gpu_slots == 1
    gov = HostGovernor(
        ResourceLimits(max_workers=4, max_gpu_slots=1),
        snapshot_provider=lambda s, c: _snapshot(vram_used=500.0, vram_total=24000.0),
        env_id="env-test",
        state_dir=tmp_path / "gov",
    )
    first = gov.admit("gpu-a", reservation=ResourceReservation(gpu_slots=1, vram_mb=1000.0))
    assert first.lease is not None
    assert first.lease.reserved_gpu_slots == 1

    # vram headroom is ample, but the gpu slot cap refuses a second gpu lease
    second = gov.admit("gpu-b", reservation=ResourceReservation(gpu_slots=1, vram_mb=1000.0))
    assert second.lease is None
    assert not second.decision.allowed
    assert second.decision.bottleneck == "gpu_slots"
    assert second.decision.action == "throttle"

    # cpu-only requests do not consume gpu slots
    cpu = gov.admit("cpu-c")
    assert cpu.lease is not None

    gov.release_slot(first.lease)
    third = gov.admit("gpu-b", reservation=ResourceReservation(gpu_slots=1, vram_mb=1000.0))
    assert third.lease is not None


def test_pid_reuse_detected_by_start_time(tmp_path: Path) -> None:
    clock = _Clock()
    gov = _governor(tmp_path, max_workers=2, clock=clock)
    result = gov.admit("reuse", ttl_s=300.0)
    assert result.lease is not None
    assert result.lease.pid == os.getpid()
    assert result.lease.pid_start_time is not None
    raw = json.loads(gov.slots.slots_path.read_text(encoding="utf-8"))
    assert raw["leases"][0]["pid_start_time"] == result.lease.pid_start_time

    # simulate pid reuse: the pid is alive but belongs to a different process start
    gov.slots._start_time = lambda pid: float(result.lease.pid_start_time) + 5000.0
    assert gov.list_active_slots() == []

    # matching start time keeps the lease
    again = gov.admit("reuse", ttl_s=300.0)
    assert again.lease is not None
    gov.slots._start_time = lambda pid: again.lease.pid_start_time
    assert [lease.lease_id for lease in gov.list_active_slots()] == [again.lease.lease_id]

    # unreadable start time falls back to the plain liveness check
    gov.slots._start_time = lambda pid: None
    assert len(gov.list_active_slots()) == 1


def test_ttl_uses_injected_host_clock(tmp_path: Path) -> None:
    clock = _Clock(start=50.0)
    gov = _governor(tmp_path, clock=clock)
    result = gov.admit("clock", ttl_s=10.0)
    assert result.lease is not None
    assert result.lease.expires_at == 60.0
    assert result.lease.heartbeat_at == 50.0
    clock.now = 59.0
    assert len(gov.list_active_slots()) == 1
    clock.now = 60.0
    assert gov.list_active_slots() == []


def test_lease_heartbeat_thread_renews_and_stops(tmp_path: Path) -> None:
    from hybrid_classifier.governor import LeaseHeartbeat

    gov = _governor(tmp_path)
    result = gov.admit("beat", ttl_s=0.6)
    assert result.lease is not None
    lease_id = result.lease.lease_id
    with LeaseHeartbeat(gov, lease_id, ttl_s=0.6, interval_s=0.1) as beat:
        assert beat.running
        time.sleep(1.0)  # longer than the initial ttl
        active = gov.list_active_slots()
        assert [lease.lease_id for lease in active] == [lease_id]
        assert beat.beats >= 2
    assert not beat.running
    beats_after_stop = beat.beats
    time.sleep(0.3)
    assert beat.beats == beats_after_stop

    # once released, a restarted helper notices the lease is gone and exits
    gov.release_slot(lease_id)
    lost: list[str] = []
    helper = LeaseHeartbeat(gov, lease_id, ttl_s=0.6, interval_s=0.05, on_lost=lost.append)
    helper.start()
    helper._thread.join(timeout=5.0)
    assert not helper.running
    assert helper.lost and lost == [lease_id]
    helper.stop()


def test_slots_replace_retries_transient_permission_error(tmp_path: Path, monkeypatch) -> None:
    import pytest

    gov = _governor(tmp_path)
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("transient contention")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    result = gov.admit("retry")
    assert result.lease is not None
    assert calls["n"] == 3
    monkeypatch.setattr(os, "replace", real_replace)
    assert len(gov.list_active_slots()) == 1

    def always_fail(src, dst):
        raise PermissionError("still locked")

    monkeypatch.setattr(os, "replace", always_fail)
    with pytest.raises(PermissionError):
        gov.admit("retry-fail")
    assert list((tmp_path / "gov").glob(".slots-*.tmp")) == []


def test_min_free_inodes_backpressure(tmp_path: Path, monkeypatch) -> None:
    from hybrid_classifier.governor import HostGovernor, ResourceLimits
    from hybrid_classifier.governor import host_governor as hg

    gov = HostGovernor(
        ResourceLimits(min_free_inodes=100),
        snapshot_provider=lambda s, c: _snapshot(),
        env_id="env-test",
        state_dir=tmp_path / "gov",
    )
    monkeypatch.setattr(hg, "free_inodes", lambda path: 50)
    low = gov.admit("inode")
    assert low.lease is None
    assert low.decision.bottleneck == "inodes"
    assert low.decision.action == "throttle"

    monkeypatch.setattr(hg, "free_inodes", lambda path: 5000)
    ok = gov.admit("inode")
    assert ok.lease is not None

    # unsupported platforms (windows) report None and skip the check
    monkeypatch.setattr(hg, "free_inodes", lambda path: None)
    skipped = gov.admit("inode")
    assert skipped.lease is not None


def test_free_inodes_platform_behavior(tmp_path: Path, monkeypatch) -> None:
    from hybrid_classifier.governor import slots as slots_mod

    value = slots_mod.free_inodes(tmp_path)
    if os.name == "nt":
        assert value is None
    else:
        assert isinstance(value, int) and value >= 0
    monkeypatch.setattr(slots_mod.os, "name", "nt")
    assert slots_mod.free_inodes(tmp_path) is None


def _cpu_governor(tmp_path: Path, clock=None, max_cpu_threads: int | None = 4):
    from hybrid_classifier.governor import HostGovernor, ResourceLimits

    kwargs = {}
    if clock is not None:
        kwargs["clock"] = clock
    return HostGovernor(
        ResourceLimits(max_workers=8, max_cpu_threads=max_cpu_threads),
        snapshot_provider=lambda s, c: _snapshot(),
        env_id="env-test",
        state_dir=tmp_path / "cpu-gov",
        **kwargs,
    )


def test_cpu_threads_budget_denies_excess_with_free_worker_slots(tmp_path: Path) -> None:
    from hybrid_classifier.governor import ResourceReservation

    gov = _cpu_governor(tmp_path)
    first = gov.admit("a", reservation=ResourceReservation(cpu_threads=3))
    assert first.lease is not None
    second = gov.admit("b", reservation=ResourceReservation(cpu_threads=1))
    assert second.lease is not None
    assert sum(lease.reserved_cpu_threads for lease in gov.list_active_slots()) == 4

    # another process-level governor sharing the same state sees the same budget
    shared = _cpu_governor(tmp_path)
    denied = shared.admit("c", reservation=ResourceReservation(cpu_threads=1))
    assert denied.lease is None and not denied.decision.allowed
    assert denied.decision.bottleneck == "cpu_threads"
    assert denied.decision.action == "throttle"
    assert len(gov.list_active_slots()) == 2

    legacy = gov.admit("legacy")
    assert legacy.lease is not None and legacy.lease.reserved_cpu_threads == 0

    assert gov.release_slot(first.lease)
    restored = shared.admit("d", reservation=ResourceReservation(cpu_threads=3))
    assert restored.lease is not None
    assert not gov.admit("e", reservation=ResourceReservation(cpu_threads=5)).decision.allowed


def test_cpu_threads_restored_after_expiry_and_dead_pid(tmp_path: Path) -> None:
    from hybrid_classifier.governor import ResourceReservation

    clock = _Clock()
    gov = _cpu_governor(tmp_path, clock=clock)
    expired = gov.admit("ttl", reservation=ResourceReservation(cpu_threads=4), ttl_s=10.0)
    assert expired.lease is not None
    assert gov.admit("blocked", reservation=ResourceReservation(cpu_threads=1)).lease is None
    clock.now += 11.0

    dead = gov.admit(
        "dead",
        reservation=ResourceReservation(cpu_threads=4),
        pid=_dead_pid(),
    )
    assert dead.lease is not None
    again = gov.admit("after-dead", reservation=ResourceReservation(cpu_threads=4))
    assert again.lease is not None
    assert [lease.lease_id for lease in gov.list_active_slots()] == [again.lease.lease_id]
    assert gov.release_slot(again.lease)

    try:
        with gov.lease(
            classifier="context", reservation=ResourceReservation(cpu_threads=4)
        ) as held:
            assert held.lease is not None
            assert (
                gov.admit("blocked", reservation=ResourceReservation(cpu_threads=1)).lease
                is None
            )
            raise RuntimeError("exit context")
    except RuntimeError:
        pass
    assert gov.list_active_slots() == []
    assert gov.admit("final", reservation=ResourceReservation(cpu_threads=4)).lease is not None


def test_cpu_threads_default_budget_and_validation(tmp_path: Path, monkeypatch) -> None:
    import pytest

    from hybrid_classifier.governor import ResourceLimits, ResourceReservation
    from hybrid_classifier.governor import host_governor as hg

    monkeypatch.setattr(hg.os, "cpu_count", lambda: 2)
    gov = _cpu_governor(tmp_path, max_cpu_threads=None)
    assert gov.admit("a", reservation=ResourceReservation(cpu_threads=2)).lease is not None
    denied = gov.admit("b", reservation=ResourceReservation(cpu_threads=1))
    assert denied.lease is None and denied.decision.bottleneck == "cpu_threads"

    monkeypatch.setattr(hg.os, "cpu_count", lambda: None)
    gov2 = _cpu_governor(tmp_path / "unknown", max_cpu_threads=None)
    assert gov2.admit("a", reservation=ResourceReservation(cpu_threads=1)).lease is not None
    assert gov2.admit("b", reservation=ResourceReservation(cpu_threads=1)).lease is None

    for bad in (0, -1, 1.5, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ResourceLimits(max_cpu_threads=bad)  # type: ignore[arg-type]
    for bad in (-1, 1.5, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ResourceReservation(cpu_threads=bad)  # type: ignore[arg-type]
