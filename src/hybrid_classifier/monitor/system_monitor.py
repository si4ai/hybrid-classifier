"""system resource monitor with single background sampler thread and immutable snapshots."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from typing import Any
import shutil
import subprocess
import sys
import threading

try:
    import resource
except ImportError:  # pragma: no cover - Windows has no resource module
    resource = None  # type: ignore[assignment]

from hybrid_classifier.models import ResourceSnapshot


def _is_windows() -> bool:
    return os.name == "nt"


def _windows_memory_status() -> tuple[int, int] | None:
    """return (total_bytes, avail_bytes) from GlobalMemoryStatusEx on Windows."""

    if not _is_windows():
        return None
    try:  # pragma: no cover - exercised only on Windows
        import ctypes
        import struct

        # MEMORYSTATUSEX layout: two 4-byte fields, then ullTotalPhys and ullAvailPhys.
        size = 64
        buf = ctypes.create_string_buffer(size)
        struct.pack_into("<I", buf, 0, size)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(buf):  # type: ignore[attr-defined]
            return None
        total, avail = struct.unpack_from("<QQ", buf.raw, 8)
        return int(total), int(avail)
    except Exception:
        return None


_WIN_CPU_PREV: tuple[int, int] | None = None


def _windows_cpu_percent() -> float | None:
    """system CPU busy percent between consecutive GetSystemTimes samples on Windows."""

    global _WIN_CPU_PREV
    if not _is_windows():
        return None
    try:  # pragma: no cover - exercised only on Windows
        import ctypes
        import struct

        # FILETIME is two 4-byte tick counters (low, high).
        idle = ctypes.create_string_buffer(8)
        kernel = ctypes.create_string_buffer(8)
        user = ctypes.create_string_buffer(8)
        if not ctypes.windll.kernel32.GetSystemTimes(  # type: ignore[attr-defined]
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None

        def _ticks(ft: Any) -> int:
            low, high = struct.unpack("<II", ft.raw)
            return int(low) + (int(high) << 32)

        idle_t = _ticks(idle)
        total_t = _ticks(kernel) + _ticks(user)
        prev = _WIN_CPU_PREV
        _WIN_CPU_PREV = (idle_t, total_t)
        if prev is None:
            return 0.0
        d_idle = idle_t - prev[0]
        d_total = total_t - prev[1]
        if d_total <= 0:
            return 0.0
        return round(min(100.0, max(0.0, 100.0 * (1.0 - d_idle / d_total))), 2)
    except Exception:
        return None


def _darwin_memory_status() -> tuple[int, int] | None:
    """return (used_bytes, total_bytes) on macOS via sysconf/sysctl and vm_stat."""

    if sys.platform != "darwin":
        return None
    total_b = 0
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            total_b = page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        total_b = 0
    if total_b <= 0:
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                total_b = int(proc.stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            total_b = 0
    if total_b <= 0:
        return None

    used_b = 0
    try:
        proc = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            vm_page_size = 4096
            counts: dict[str, int] = {}
            for line in proc.stdout.splitlines():
                if "page size of" in line:
                    for tok in line.split():
                        if tok.isdigit():
                            vm_page_size = int(tok)
                            break
                elif ":" in line:
                    key, val = line.split(":", 1)
                    num = val.strip().rstrip(".")
                    if num.isdigit():
                        counts[key.strip().lower()] = int(num)
            used_pages = (
                counts.get("pages active", 0)
                + counts.get("pages wired down", 0)
                + counts.get("pages occupied by compressor", 0)
            )
            used_b = min(total_b, max(0, used_pages * vm_page_size))
    except (OSError, subprocess.SubprocessError, ValueError):
        used_b = 0
    return used_b, total_b


def _read_ram_mb() -> tuple[float, float]:
    win = _windows_memory_status()
    if win is not None:
        total_b, avail_b = win
        used_b = max(0, total_b - avail_b)
        return round(used_b / (1024.0 * 1024.0), 2), round(total_b / (1024.0 * 1024.0), 2)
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
    darwin = _darwin_memory_status()
    if darwin is not None:
        used_b, total_b = darwin
        return round(used_b / (1024.0 * 1024.0), 2), round(total_b / (1024.0 * 1024.0), 2)
    return 0.0, 0.0


def _read_cpu_percent() -> float:
    win = _windows_cpu_percent()
    if win is not None:
        return win
    try:
        load1, _, _ = os.getloadavg()
        cpus = os.cpu_count() or 1
        return round(min(100.0, (load1 / cpus) * 100.0), 2)
    except (AttributeError, OSError):
        return 0.0


def _read_open_fds() -> tuple[int, int]:
    soft = 0
    if resource is not None:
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
    """single-thread background sampler publishing immutable ResourceSnapshot values."""

    def __init__(
        self,
        disk_path: str | Path = ".",
        *,
        probe_gpu: bool = True,
        interval_s: float = 0.25,
    ) -> None:
        self.disk_path = Path(disk_path)
        self.probe_gpu = probe_gpu
        self.interval_s = max(0.01, float(interval_s))
        self._latest: ResourceSnapshot | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lifecycle_lock = threading.Lock()
        self._sample_count = 0

    def _collect(self, stage: str, classifier: str | None = None) -> ResourceSnapshot:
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

    def _sampler_loop(self) -> None:
        while not self._stop_event.is_set():
            snap = self._collect(stage="background", classifier=None)
            # Atomic reference swap: readers observe an immutable snapshot lock-free.
            self._latest = snap
            self._sample_count += 1
            self._stop_event.wait(self.interval_s)

    def start(self) -> "SystemResourceMonitor":
        """start the single background sampler thread if not already running."""

        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_event.clear()
            self._latest = self._collect(stage="background", classifier=None)
            self._sample_count += 1
            self._thread = threading.Thread(
                target=self._sampler_loop,
                name="hc-resource-monitor",
                daemon=True,
            )
            self._thread.start()
            return self

    def stop(self, timeout_s: float = 2.0) -> None:
        """stop the background sampler thread cleanly."""

        with self._lifecycle_lock:
            thread = self._thread
            if thread is None:
                return
            self._stop_event.set()
            thread.join(timeout=timeout_s)
            self._thread = None

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def sample_count(self) -> int:
        return self._sample_count

    def __enter__(self) -> "SystemResourceMonitor":
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def snapshot(self, stage: str, classifier: str | None = None) -> ResourceSnapshot:
        """return an immutable ResourceSnapshot (lock-free read when sampler is running)."""

        latest = self._latest
        if latest is not None and self.running:
            return replace(latest, stage=stage, classifier=classifier)
        return self._collect(stage=stage, classifier=classifier)
