"""Tests for SystemResourceMonitor snapshot and bottleneck classification."""

from __future__ import annotations

from hybrid_classifier.monitor import SystemResourceMonitor
from hybrid_classifier.monitor.system_monitor import _identify_bottleneck


def test_system_resource_monitor_snapshot() -> None:
    monitor = SystemResourceMonitor(probe_gpu=False)
    snap = monitor.snapshot(stage="embed", classifier="rco_concepts")
    assert snap.stage == "embed"
    assert snap.classifier == "rco_concepts"
    assert snap.disk_free_gb >= 0.0
    assert snap.open_fds >= 0
    assert snap.bottleneck in {"none", "cpu", "ram", "disk", "fds", "gpu_compute", "gpu_vram"}


def test_bottleneck_priority() -> None:
    assert (
        _identify_bottleneck(
            cpu_percent=10.0,
            ram_used_mb=100.0,
            ram_total_mb=1000.0,
            disk_free_gb=50.0,
            open_fds=20,
            fd_limit=1024,
            gpu_util_percent=50.0,
            gpu_vram_used_mb=950.0,
            gpu_vram_total_mb=1000.0,
        )
        == "gpu_vram"
    )
    assert (
        _identify_bottleneck(
            cpu_percent=95.0,
            ram_used_mb=100.0,
            ram_total_mb=1000.0,
            disk_free_gb=50.0,
            open_fds=20,
            fd_limit=1024,
            gpu_util_percent=None,
            gpu_vram_used_mb=None,
            gpu_vram_total_mb=None,
        )
        == "cpu"
    )
