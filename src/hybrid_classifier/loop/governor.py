"""per-machine resource governor and multi-host atomic lease manager."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Literal
import uuid

from hybrid_classifier.monitor.system_monitor import ResourceSnapshot, SystemResourceMonitor
from hybrid_classifier.telemetry.bundles import default_env_id

ResourceTier = Literal["tight", "normal", "burst"]


@dataclass(frozen=True)
class ResourceLimits:
    """per-host resource headroom thresholds enforced by ResourceGovernor."""

    max_cpu_percent: float = 85.0
    max_ram_percent: float = 85.0
    max_vram_percent: float = 85.0
    min_disk_free_gb: float = 1.0
    max_workers: int = 4

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if self.min_disk_free_gb < 0.0:
            raise ValueError("min_disk_free_gb must be >= 0.0")


@dataclass(frozen=True)
class GovernorDecision:
    """backpressure and concurrency recommendation for one dispatch attempt."""

    allowed: bool
    recommended_workers: int
    tier: ResourceTier
    bottleneck: str
    reason: str
    snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "recommended_workers": self.recommended_workers,
            "tier": self.tier,
            "bottleneck": self.bottleneck,
            "reason": self.reason,
            "snapshot": dict(self.snapshot),
        }


@dataclass(frozen=True)
class HostLease:
    """atomic per-host lease carrying a unique env-stamped bundle_id."""

    lease_id: str
    classifier: str
    env_id: str
    host_class: str
    bundle_id: str
    acquired_at: str
    expires_at: float
    lease_path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "classifier": self.classifier,
            "env_id": self.env_id,
            "host_class": self.host_class,
            "bundle_id": self.bundle_id,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
            "lease_path": str(self.lease_path),
        }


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


class ResourceGovernor:
    """moderates worker concurrency from live host headroom and issues atomic multi-host leases."""

    def __init__(
        self,
        limits: ResourceLimits | None = None,
        *,
        monitor: SystemResourceMonitor | None = None,
        snapshot_provider: Callable[[str, str | None], ResourceSnapshot] | None = None,
        env_id: str | None = None,
        host_class: str = "cpu",
    ) -> None:
        self.limits = limits or ResourceLimits()
        self._monitor = monitor
        self._snapshot_provider = snapshot_provider
        self.env_id = env_id or default_env_id()
        self.host_class = host_class

    def _take_snapshot(self, stage: str, classifier: str | None) -> ResourceSnapshot:
        if self._snapshot_provider is not None:
            return self._snapshot_provider(stage, classifier)
        if self._monitor is None:
            self._monitor = SystemResourceMonitor(probe_gpu=False)
        return self._monitor.snapshot(stage=stage, classifier=classifier)

    def assess(
        self,
        requested_workers: int = 1,
        *,
        stage: str = "train",
        classifier: str | None = None,
    ) -> GovernorDecision:
        """evaluate CPU/RAM/VRAM/disk headroom and return allowed worker count and tier."""

        req = max(1, min(int(requested_workers), self.limits.max_workers))
        snap = self._take_snapshot(stage, classifier)
        snap_dict = asdict(snap)

        ram_pct = (
            (snap.ram_used_mb / snap.ram_total_mb) * 100.0
            if snap.ram_total_mb > 0
            else 0.0
        )
        vram_pct = (
            (snap.gpu_vram_used_mb / snap.gpu_vram_total_mb) * 100.0
            if snap.gpu_vram_used_mb is not None and snap.gpu_vram_total_mb
            else 0.0
        )

        # hard backpressure checks: defer cleanly without deadlock or partial writes.
        if snap.disk_free_gb < self.limits.min_disk_free_gb:
            return GovernorDecision(
                allowed=False,
                recommended_workers=0,
                tier="tight",
                bottleneck="disk",
                reason=(
                    f"disk_free_gb={snap.disk_free_gb:.2f} below floor "
                    f"{self.limits.min_disk_free_gb:.2f}"
                ),
                snapshot=snap_dict,
            )
        if vram_pct >= self.limits.max_vram_percent and snap.gpu_vram_total_mb:
            return GovernorDecision(
                allowed=False,
                recommended_workers=0,
                tier="tight",
                bottleneck="gpu_vram",
                reason=f"gpu_vram={vram_pct:.1f}% >= limit {self.limits.max_vram_percent:.1f}%",
                snapshot=snap_dict,
            )
        if ram_pct >= self.limits.max_ram_percent:
            return GovernorDecision(
                allowed=False,
                recommended_workers=0,
                tier="tight",
                bottleneck="ram",
                reason=f"ram={ram_pct:.1f}% >= limit {self.limits.max_ram_percent:.1f}%",
                snapshot=snap_dict,
            )
        if snap.cpu_percent >= self.limits.max_cpu_percent:
            return GovernorDecision(
                allowed=False,
                recommended_workers=0,
                tier="tight",
                bottleneck="cpu",
                reason=f"cpu={snap.cpu_percent:.1f}% >= limit {self.limits.max_cpu_percent:.1f}%",
                snapshot=snap_dict,
            )

        # compute worst utilization ratio against limits to select tier and throttle workers.
        cpu_ratio = snap.cpu_percent / max(self.limits.max_cpu_percent, 1.0)
        ram_ratio = ram_pct / max(self.limits.max_ram_percent, 1.0)
        vram_ratio = (
            vram_pct / max(self.limits.max_vram_percent, 1.0)
            if snap.gpu_vram_total_mb
            else 0.0
        )
        pressure = max(cpu_ratio, ram_ratio, vram_ratio)

        if pressure >= 0.75:
            workers = 1
            tier: ResourceTier = "tight"
            reason = f"throttled to 1 worker under moderate pressure ({pressure:.2f})"
        elif pressure >= 0.45:
            workers = max(1, min(req, max(1, self.limits.max_workers // 2)))
            tier = "normal"
            reason = f"normal headroom ({pressure:.2f}); granting {workers} workers"
        else:
            workers = req
            tier = "burst"
            reason = f"abundant headroom ({pressure:.2f}); granting {workers} workers"

        return GovernorDecision(
            allowed=True,
            recommended_workers=workers,
            tier=tier,
            bottleneck=snap.bottleneck,
            reason=reason,
            snapshot=snap_dict,
        )

    def reap_expired_leases(self, lease_dir: str | Path, *, now: float | None = None) -> int:
        """remove expired lease files cleanly; returns number of leases reaped."""

        base = Path(lease_dir)
        if not base.exists():
            return 0
        ts = time.time() if now is None else float(now)
        reaped = 0
        for path in base.glob("lease-*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if float(raw.get("expires_at", 0.0)) <= ts:
                    path.unlink(missing_ok=True)
                    reaped += 1
            except (OSError, ValueError, TypeError):
                continue
        return reaped

    def acquire_lease(
        self,
        lease_dir: str | Path,
        *,
        classifier: str,
        ttl_s: float = 300.0,
        env_id: str | None = None,
        host_class: str | None = None,
    ) -> HostLease:
        """atomically create a unique per-host lease file using O_CREAT | O_EXCL."""

        if ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0.0")
        base = Path(lease_dir)
        base.mkdir(parents=True, exist_ok=True)
        self.reap_expired_leases(base)

        resolved_env = env_id or self.env_id
        resolved_host = host_class or self.host_class
        lease_id = uuid.uuid4().hex[:12]
        bundle_id = unique_bundle_id(classifier, env_id=resolved_env, host_class=resolved_host)
        lease_path = base / f"lease-{bundle_id}.json"
        acquired_at = datetime.now(timezone.utc).isoformat()
        expires_at = time.time() + float(ttl_s)

        lease = HostLease(
            lease_id=lease_id,
            classifier=classifier,
            env_id=resolved_env,
            host_class=resolved_host,
            bundle_id=bundle_id,
            acquired_at=acquired_at,
            expires_at=expires_at,
            lease_path=lease_path,
        )
        payload = json.dumps(lease.to_dict(), indent=2, sort_keys=True) + "\n"
        fd = os.open(str(lease_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            lease_path.unlink(missing_ok=True)
            raise
        return lease

    def release_lease(self, lease: HostLease) -> None:
        """release a previously acquired host lease file."""

        if os.name != "nt":
            lease.lease_path.unlink(missing_ok=True)
            return
        attempts = 40
        for attempt in range(attempts):
            try:
                lease.lease_path.unlink(missing_ok=True)
                return
            except PermissionError:
                if attempt + 1 >= attempts:
                    raise
                time.sleep(min(0.05, 0.002 * (1.25 ** attempt)))

    @contextmanager
    def lease(
        self,
        lease_dir: str | Path,
        *,
        classifier: str,
        ttl_s: float = 300.0,
        env_id: str | None = None,
        host_class: str | None = None,
    ) -> Iterator[HostLease]:
        """context manager acquiring and releasing an atomic multi-host lease."""

        held = self.acquire_lease(
            lease_dir,
            classifier=classifier,
            ttl_s=ttl_s,
            env_id=env_id,
            host_class=host_class,
        )
        try:
            yield held
        finally:
            self.release_lease(held)
