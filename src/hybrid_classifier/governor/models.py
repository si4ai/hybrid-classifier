"""data models for the host-level admission governor."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal
import uuid

from hybrid_classifier.telemetry.bundles import default_env_id

ResourceTier = Literal["tight", "normal", "burst"]
GovernorAction = Literal["admit", "throttle", "drain"]


@dataclass(frozen=True)
class ResourceLimits:
    """per-host resource headroom thresholds enforced by the host governor.

    max_cpu_threads caps the sum of cpu_threads across active leases. When it
    is omitted, the cap is the host cpu count (or 1 if that is unknown).
    """

    max_cpu_percent: float = 85.0
    max_ram_percent: float = 85.0
    max_vram_percent: float = 85.0
    min_disk_free_gb: float = 1.0
    max_workers: int = 4
    max_gpu_slots: int = 1
    min_free_inodes: int = 0
    max_cpu_threads: int | None = None

    def cpu_thread_budget(self) -> int:
        """return the configured cpu thread cap or the host default."""

        if self.max_cpu_threads is not None:
            return self.max_cpu_threads
        return os.cpu_count() or 1

    def __post_init__(self) -> None:
        if self.max_cpu_threads is not None and (
            isinstance(self.max_cpu_threads, bool)
            or not isinstance(self.max_cpu_threads, int)
            or self.max_cpu_threads < 1
        ):
            raise ValueError("max_cpu_threads must be an integer >= 1")
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if self.min_disk_free_gb < 0.0:
            raise ValueError("min_disk_free_gb must be >= 0.0")
        if self.max_gpu_slots < 0:
            raise ValueError("max_gpu_slots must be >= 0")
        if self.min_free_inodes < 0:
            raise ValueError("min_free_inodes must be >= 0")


@dataclass(frozen=True)
class ResourceReservation:
    """resources one admitted slot reserves on the host until release or reap.

    An explicit cpu_threads reservation must be an integer >= 1. The default
    value 0 keeps legacy callers working and reserves no explicit cpu threads.
    """

    ram_mb: float = 0.0
    vram_mb: float = 0.0
    workers: int = 1
    cpu_threads: int = 0
    gpu_slots: int = 0

    def __post_init__(self) -> None:
        if self.ram_mb < 0.0 or self.vram_mb < 0.0:
            raise ValueError("reserved ram_mb and vram_mb must be >= 0.0")
        if self.workers < 1:
            raise ValueError("reserved workers must be >= 1")
        if (
            isinstance(self.cpu_threads, bool)
            or not isinstance(self.cpu_threads, int)
            or self.cpu_threads < 0
        ):
            raise ValueError("reserved cpu_threads must be an integer >= 1, or 0 for no reservation")
        if self.gpu_slots < 0:
            raise ValueError("reserved gpu_slots must be >= 0")


@dataclass(frozen=True)
class GovernorDecision:
    """backpressure and concurrency recommendation for one dispatch attempt.

    The trailing fields describe the host slot table at decision time. They
    default to neutral values so legacy assess() callers and constructors keep
    working unchanged.
    """

    allowed: bool
    recommended_workers: int
    tier: ResourceTier
    bottleneck: str
    reason: str
    snapshot: dict[str, Any]
    action: GovernorAction = "admit"
    active_leases: int = 0
    reserved_ram_mb: float = 0.0
    reserved_vram_mb: float = 0.0
    reserved_workers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "recommended_workers": self.recommended_workers,
            "tier": self.tier,
            "bottleneck": self.bottleneck,
            "reason": self.reason,
            "snapshot": dict(self.snapshot),
            "action": self.action,
            "active_leases": self.active_leases,
            "reserved_ram_mb": self.reserved_ram_mb,
            "reserved_vram_mb": self.reserved_vram_mb,
            "reserved_workers": self.reserved_workers,
        }


@dataclass(frozen=True)
class HostLease:
    """atomic per-host lease carrying a unique env-stamped bundle_id.

    Legacy file leases set lease_path to their lease-*.json file. Slot-table
    leases leave lease_path unset and live in <state_dir>/slots.json.
    """

    lease_id: str
    classifier: str
    env_id: str
    host_class: str
    bundle_id: str
    acquired_at: str
    expires_at: float
    lease_path: Path | None = None
    shard_id: str | None = None
    pid: int = 0
    reserved_ram_mb: float = 0.0
    reserved_vram_mb: float = 0.0
    reserved_workers: int = 1
    heartbeat_at: float = 0.0
    reserved_cpu_threads: int = 0
    reserved_gpu_slots: int = 0
    pid_start_time: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "classifier": self.classifier,
            "env_id": self.env_id,
            "host_class": self.host_class,
            "bundle_id": self.bundle_id,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
            "lease_path": None if self.lease_path is None else str(self.lease_path),
            "shard_id": self.shard_id,
            "pid": self.pid,
            "reserved_ram_mb": self.reserved_ram_mb,
            "reserved_vram_mb": self.reserved_vram_mb,
            "reserved_workers": self.reserved_workers,
            "heartbeat_at": self.heartbeat_at,
            "reserved_cpu_threads": self.reserved_cpu_threads,
            "reserved_gpu_slots": self.reserved_gpu_slots,
            "pid_start_time": self.pid_start_time,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HostLease":
        path = raw.get("lease_path")
        return cls(
            lease_id=str(raw["lease_id"]),
            classifier=str(raw.get("classifier", "")),
            env_id=str(raw.get("env_id", "")),
            host_class=str(raw.get("host_class", "cpu")),
            bundle_id=str(raw.get("bundle_id", "")),
            acquired_at=str(raw.get("acquired_at", "")),
            expires_at=float(raw.get("expires_at", 0.0)),
            lease_path=None if path in (None, "") else Path(str(path)),
            shard_id=None if raw.get("shard_id") is None else str(raw.get("shard_id")),
            pid=int(raw.get("pid", 0) or 0),
            reserved_ram_mb=float(raw.get("reserved_ram_mb", 0.0) or 0.0),
            reserved_vram_mb=float(raw.get("reserved_vram_mb", 0.0) or 0.0),
            reserved_workers=int(raw.get("reserved_workers", 1) or 1),
            heartbeat_at=float(raw.get("heartbeat_at", 0.0) or 0.0),
            reserved_cpu_threads=int(raw.get("reserved_cpu_threads", 0) or 0),
            reserved_gpu_slots=int(raw.get("reserved_gpu_slots", 0) or 0),
            pid_start_time=(
                None if raw.get("pid_start_time") is None else float(raw.get("pid_start_time"))
            ),
        )


def unique_bundle_id(
    classifier: str,
    *,
    env_id: str | None = None,
    host_class: str = "cpu",
) -> str:
    """build a collision-free env-stamped bundle id safe for multi-host shared storage."""

    safe_cls = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in classifier)
    safe_env = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (env_id or default_env_id())
    )
    safe_host = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in host_class)
    token = uuid.uuid4().hex[:12]
    return f"{safe_cls}-{safe_env}-{safe_host}-{token}"


make_bundle_id = unique_bundle_id


def cpu_thread_env(threads: int) -> dict[str, str]:
    """environment pinning numeric libraries to the cpu threads a lease reserved."""

    if threads < 1:
        raise ValueError("threads must be >= 1")
    value = str(int(threads))
    return {
        "OMP_NUM_THREADS": value,
        "OPENBLAS_NUM_THREADS": value,
        "MKL_NUM_THREADS": value,
    }
