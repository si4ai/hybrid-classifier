"""System resource monitor tracking CPU, RAM, disk, open FDs, and optional GPU."""

from __future__ import annotations

import os
from pathlib import Path
import resource
import shutil
import subprocess

from hybrid_classifier.models import ResourceSnapshot


def _read_ram_mb() -> tuple[float, float]:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                key = parts[0].strip()
                num = parts[1].strip().split()[0]
                if num.isdigit():
                    values[key] = int(num)
        total_kb = values.get("MemTotal", 0)
        avail_kb = values.get("MemAvailable", values.get("MemFree", 0))
        used_kb = max(0, total_kb - avail_kb)
        return round(used_kb / 1024.0, 2), round(total_kb / 1024.0, 2)
    return 0.0, 0.0


def _read_cpu_percent() -> float:
    try:
        load1, _, _ = os.getloadavg()
        cpus = os.cpu_count() or 1
        return round(min(100.0, (load1 / cpus) * 100.0), 2)
    except (AttributeError, OSError):
        return 0.0


def _read_open_fds() -> tuple[int, int]:
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (AttributeError, OSError, ValueError):
        soft = 0
    fd_dir = Path("/proc/self/fd")
    if fd_dir.exists():
        try:
            open_count = len(list(fd_dir.iterdir()))
        except OSError:
            open_count = 0
    else:
        open_count = 0
    return open_count, int(soft)


def _probe_gpu() -> tuple[float | None, float | None, float | None]:
    if shutil.which("nvidia-smi") is None:
        return None, None, None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=2.0,
            check=True,
        )
        first = proc.stdout.strip().splitlines()[0]
        util_s, used_s, total_s = [p.strip() for p in first.split(",")[:3]]
        return float(util_s), float(used_s), float(total_s)
    except Exception:
        return None, None, None


def _identify_bottleneck(
    *,
    cpu_percent: float,
    ram_used_mb: float,
    ram_total_mb: float,
    disk_free_gb: float,
    open_fds: int,
    fd_limit: int,
    gpu_util_percent: float | None,
    gpu_vram_used_mb: float | None,
    gpu_vram_total_mb: float | None,
) -> str:
    if (
        gpu_vram_used_mb is not None
        and gpu_vram_total_mb
        and (gpu_vram_used_mb / gpu_vram_total_mb) >= 0.90
    ):
        return "gpu_vram"
    if gpu_util_percent is not None and gpu_util_percent >= 90.0:
        return "gpu_compute"
    if ram_total_mb > 0 and (ram_used_mb / ram_total_mb) >= 0.90:
        return "ram"
    if disk_free_gb < 1.0:
        return "disk"
    if fd_limit > 0 and (open_fds / fd_limit) >= 0.85:
        return "fds"
    if cpu_percent >= 85.0:
        return "cpu"
    return "none"


class SystemResourceMonitor:
    """Samples local CPU, RAM, disk, FD, and optional GPU metrics per stage."""

    def __init__(self, disk_path: str | Path = ".", *, probe_gpu: bool = True) -> None:
        self.disk_path = Path(disk_path)
        self.probe_gpu = probe_gpu

    def snapshot(self, stage: str, classifier: str | None = None) -> ResourceSnapshot:
        cpu_pct = _read_cpu_percent()
        ram_used, ram_total = _read_ram_mb()
        usage = shutil.disk_usage(self.disk_path)
        disk_free_gb = round(usage.free / (1024.0 ** 3), 3)
        open_fds, fd_limit = _read_open_fds()
        if self.probe_gpu:
            gpu_util, gpu_used, gpu_total = _probe_gpu()
        else:
            gpu_util, gpu_used, gpu_total = None, None, None
        bottleneck = _identify_bottleneck(
            cpu_percent=cpu_pct,
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            disk_free_gb=disk_free_gb,
            open_fds=open_fds,
            fd_limit=fd_limit,
            gpu_util_percent=gpu_util,
            gpu_vram_used_mb=gpu_used,
            gpu_vram_total_mb=gpu_total,
        )
        return ResourceSnapshot(
            stage=stage,
            classifier=classifier,
            cpu_percent=cpu_pct,
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            disk_free_gb=disk_free_gb,
            open_fds=open_fds,
            fd_limit=fd_limit,
            gpu_util_percent=gpu_util,
            gpu_vram_used_mb=gpu_used,
            gpu_vram_total_mb=gpu_total,
            bottleneck=bottleneck,
        )
