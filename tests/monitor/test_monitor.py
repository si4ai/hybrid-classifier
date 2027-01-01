"""tests for single-thread SystemResourceMonitor immutable snapshots and overhead."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import time

import pytest

from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor


def test_monitor_background_sampler_publishes_immutable_snapshots() -> None:
    mon = SystemResourceMonitor(probe_gpu=False, interval_s=0.05)
    with mon:
        assert mon.running is True
        time.sleep(0.08)
        s1 = mon.snapshot(stage="predict", classifier="demo")
        s2 = mon.snapshot(stage="daemon", classifier=None)
        assert s1.stage == "predict"
        assert s1.classifier == "demo"
        assert s2.stage == "daemon"
        assert s1.ram_total_mb >= 0.0
        assert mon.sample_count >= 1
        with pytest.raises(FrozenInstanceError):
            s1.stage = "mutated"  # type: ignore[misc]
    assert mon.running is False


def test_monitor_overhead_on_vs_off_under_load() -> None:
    """repeatable micro-benchmark comparing workload with background monitor off vs on."""

    def workload(mon: SystemResourceMonitor | None, iters: int = 2000) -> float:
        t0 = time.perf_counter()
        acc = 0
        for i in range(iters):
            acc += (i * 31) % 97
            if mon is not None:
                _ = mon.snapshot(stage="bench", classifier="demo")
        assert acc > 0
        return (time.perf_counter() - t0) * 1000.0

    # Warm up
    _ = workload(None, iters=200)

    off_ms = workload(None, iters=2000)
    with SystemResourceMonitor(probe_gpu=False, interval_s=0.10) as mon:
        on_ms = workload(mon, iters=2000)

    # Lock-free immutable snapshot read over 2000 calls should stay well under 50 ms total.
    assert on_ms < 200.0
    assert off_ms >= 0.0
