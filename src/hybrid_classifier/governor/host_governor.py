"""host-level admission governor: atomic assess-and-reserve over the slot table."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterator
import uuid

from hybrid_classifier.governor.models import (
    GovernorAction,
    GovernorDecision,
    HostLease,
    ResourceLimits,
    ResourceReservation,
    ResourceTier,
    make_bundle_id,
    unique_bundle_id,
)
from hybrid_classifier.governor.slots import HostSlotTable, default_state_dir, free_inodes, pid_start_time
from hybrid_classifier.monitor.system_monitor import ResourceSnapshot, SystemResourceMonitor
from hybrid_classifier.telemetry.bundles import default_env_id

__all__ = [
    "AdmissionResult",
    "GovernorAction",
    "GovernorDecision",
    "HostGovernor",
    "HostLease",
    "ResourceGovernor",
    "ResourceLimits",
    "ResourceReservation",
    "ResourceTier",
    "make_bundle_id",
    "unique_bundle_id",
]


@dataclass(frozen=True)
class AdmissionResult:
    """decision plus the slot lease written when the decision admitted work."""

    decision: GovernorDecision
    lease: HostLease | None


class HostGovernor:
    """moderates host concurrency with atomic slot reservations and multi-host leases.

    admit() and the slot form of lease() hold <state_dir>/governor.lock across
    reap, snapshot, reserved-capacity subtraction, drain check, decision, and
    lease write, so concurrent processes cannot both pass a stale assessment.
    """

    def __init__(
        self,
        limits: ResourceLimits | None = None,
        *,
        monitor: SystemResourceMonitor | None = None,
        snapshot_provider: Callable[[str, str | None], ResourceSnapshot] | None = None,
        env_id: str | None = None,
        host_class: str = "cpu",
        state_dir: str | Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.limits = limits or ResourceLimits()
        self._monitor = monitor
        self._snapshot_provider = snapshot_provider
        self.env_id = env_id or default_env_id()
        self.host_class = host_class
        self._clock = clock
        self.state_dir = Path(state_dir) if state_dir is not None else default_state_dir()
        self.slots = HostSlotTable(self.state_dir, env_id=self.env_id, clock=clock)

    def _take_snapshot(self, stage: str, classifier: str | None) -> ResourceSnapshot:
        if self._snapshot_provider is not None:
            return self._snapshot_provider(stage, classifier)
        if self._monitor is None:
            # probe_gpu=True by default; a missing GPU or nvidia-smi yields None fields.
            self._monitor = SystemResourceMonitor(probe_gpu=True)
        return self._monitor.snapshot(stage=stage, classifier=classifier)

    # ---- legacy assessment (no reservation) -----------------------------

    def assess(
        self,
        requested_workers: int = 1,
        *,
        stage: str = "train",
        classifier: str | None = None,
    ) -> GovernorDecision:
        """evaluate CPU/RAM/VRAM/disk headroom and return allowed worker count and tier.

        This legacy read does not reserve capacity; use admit() to assess and
        reserve atomically.
        """

        snap = self._take_snapshot(stage, classifier)
        return self._decide(snap, requested_workers, reserved=[])

    def _decide(
        self,
        snap: ResourceSnapshot,
        requested_workers: int,
        *,
        reserved: list[HostLease],
        draining: bool = False,
        requested_gpu_slots: int = 0,
        free_inode_count: int | None = None,
        requested_cpu_threads: int = 0,
    ) -> GovernorDecision:
        req = max(1, min(int(requested_workers), self.limits.max_workers))
        snap_dict = asdict(snap)

        reserved_ram = sum(lease.reserved_ram_mb for lease in reserved)
        reserved_vram = sum(lease.reserved_vram_mb for lease in reserved)
        reserved_workers = sum(lease.reserved_workers for lease in reserved)

        def decision(
            allowed: bool,
            workers: int,
            tier: ResourceTier,
            bottleneck: str,
            reason: str,
            action: GovernorAction,
        ) -> GovernorDecision:
            return GovernorDecision(
                allowed=allowed,
                recommended_workers=workers,
                tier=tier,
                bottleneck=bottleneck,
                reason=reason,
                snapshot=snap_dict,
                action=action,
                active_leases=len(reserved),
                reserved_ram_mb=reserved_ram,
                reserved_vram_mb=reserved_vram,
                reserved_workers=reserved_workers,
            )

        if draining:
            return decision(False, 0, "tight", "drain", "host drain sentinel is set", "drain")

        ram_used = snap.ram_used_mb + reserved_ram
        ram_pct = (ram_used / snap.ram_total_mb) * 100.0 if snap.ram_total_mb > 0 else 0.0
        has_gpu = bool(snap.gpu_vram_total_mb) and snap.gpu_vram_used_mb is not None
        vram_pct = (
            ((snap.gpu_vram_used_mb or 0.0) + reserved_vram) / float(snap.gpu_vram_total_mb or 1.0)
        ) * 100.0 if has_gpu else 0.0

        # hard backpressure checks: defer cleanly without deadlock or partial writes.
        if (
            self.limits.min_free_inodes > 0
            and free_inode_count is not None
            and free_inode_count < self.limits.min_free_inodes
        ):
            return decision(
                False, 0, "tight", "inodes",
                f"free_inodes={free_inode_count} below floor {self.limits.min_free_inodes}",
                "throttle",
            )
        if snap.disk_free_gb < self.limits.min_disk_free_gb:
            return decision(
                False, 0, "tight", "disk",
                f"disk_free_gb={snap.disk_free_gb:.2f} below floor {self.limits.min_disk_free_gb:.2f}",
                "throttle",
            )
        if has_gpu and vram_pct >= self.limits.max_vram_percent:
            return decision(
                False, 0, "tight", "gpu_vram",
                f"gpu_vram={vram_pct:.1f}% >= limit {self.limits.max_vram_percent:.1f}%"
                + (f" (reserved {reserved_vram:.0f} MB)" if reserved_vram else ""),
                "throttle",
            )
        if ram_pct >= self.limits.max_ram_percent:
            return decision(
                False, 0, "tight", "ram",
                f"ram={ram_pct:.1f}% >= limit {self.limits.max_ram_percent:.1f}%"
                + (f" (reserved {reserved_ram:.0f} MB)" if reserved_ram else ""),
                "throttle",
            )
        if snap.cpu_percent >= self.limits.max_cpu_percent:
            return decision(
                False, 0, "tight", "cpu",
                f"cpu={snap.cpu_percent:.1f}% >= limit {self.limits.max_cpu_percent:.1f}%",
                "throttle",
            )

        active_gpu_slots = sum(lease.reserved_gpu_slots for lease in reserved)
        if (
            requested_gpu_slots > 0
            and active_gpu_slots + requested_gpu_slots > self.limits.max_gpu_slots
        ):
            return decision(
                False, 0, "tight", "gpu_slots",
                f"gpu_slots={active_gpu_slots}+{requested_gpu_slots} > max_gpu_slots "
                f"{self.limits.max_gpu_slots}",
                "throttle",
            )

        if requested_cpu_threads > 0:
            active_cpu_threads = sum(lease.reserved_cpu_threads for lease in reserved)
            budget = self.limits.cpu_thread_budget()
            if any(lease.reserved_cpu_threads < 0 for lease in reserved):
                return decision(
                    False, 0, "tight", "cpu_threads",
                    "active lease has an invalid cpu_threads reservation",
                    "throttle",
                )
            if active_cpu_threads + requested_cpu_threads > budget:
                return decision(
                    False, 0, "tight", "cpu_threads",
                    f"cpu_threads={active_cpu_threads}+{requested_cpu_threads} > max_cpu_threads "
                    f"{budget}",
                    "throttle",
                )

        free_workers = self.limits.max_workers - reserved_workers
        if free_workers <= 0:
            return decision(
                False, 0, "tight", "workers",
                f"reserved_workers={reserved_workers} >= max_workers {self.limits.max_workers}",
                "throttle",
            )

        # compute worst utilization ratio against limits to select tier and throttle workers.
        cpu_ratio = snap.cpu_percent / max(self.limits.max_cpu_percent, 1.0)
        ram_ratio = ram_pct / max(self.limits.max_ram_percent, 1.0)
        vram_ratio = vram_pct / max(self.limits.max_vram_percent, 1.0) if has_gpu else 0.0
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

        action: GovernorAction = "admit"
        if workers > free_workers:
            workers = free_workers
            tier = "tight"
            reason = (
                f"throttled to {workers} workers; {reserved_workers} of "
                f"{self.limits.max_workers} worker slots reserved"
            )
        if workers < req or tier != "burst":
            action = "throttle"
        return decision(True, workers, tier, snap.bottleneck, reason, action)

    # ---- atomic admission ------------------------------------------------

    def _check_incoming(
        self,
        decision: GovernorDecision,
        snap: ResourceSnapshot,
        res: ResourceReservation,
    ) -> GovernorDecision:
        """deny admission when this request's own reservation would cross a limit."""

        ram_pct = (
            (snap.ram_used_mb + decision.reserved_ram_mb + res.ram_mb) / snap.ram_total_mb * 100.0
            if snap.ram_total_mb > 0
            else 0.0
        )
        if res.ram_mb > 0.0 and ram_pct >= self.limits.max_ram_percent:
            return replace(
                decision,
                allowed=False,
                recommended_workers=0,
                tier="tight",
                bottleneck="ram",
                action="throttle",
                reason=(
                    f"ram={ram_pct:.1f}% >= limit {self.limits.max_ram_percent:.1f}%"
                    f" with requested reservation {res.ram_mb:.0f} MB"
                ),
            )
        has_gpu = bool(snap.gpu_vram_total_mb) and snap.gpu_vram_used_mb is not None
        if has_gpu and res.vram_mb > 0.0:
            vram_pct = (
                (snap.gpu_vram_used_mb or 0.0) + decision.reserved_vram_mb + res.vram_mb
            ) / float(snap.gpu_vram_total_mb or 1.0) * 100.0
            if vram_pct >= self.limits.max_vram_percent:
                return replace(
                    decision,
                    allowed=False,
                    recommended_workers=0,
                    tier="tight",
                    bottleneck="gpu_vram",
                    action="throttle",
                    reason=(
                        f"gpu_vram={vram_pct:.1f}% >= limit {self.limits.max_vram_percent:.1f}%"
                        f" with requested reservation {res.vram_mb:.0f} MB"
                    ),
                )
        return decision

    def admit(
        self,
        classifier: str,
        *,
        requested_workers: int = 1,
        reservation: ResourceReservation | None = None,
        ttl_s: float = 300.0,
        shard_id: str | None = None,
        stage: str = "admit",
        env_id: str | None = None,
        host_class: str | None = None,
        pid: int | None = None,
    ) -> AdmissionResult:
        """atomically assess host headroom and reserve a slot when admitted.

        Holds the host lock across reap, snapshot, subtraction of reserved
        RAM/VRAM/workers, drain check, decision, and lease write.
        """

        if ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0.0")
        res = reservation or ResourceReservation(workers=max(1, int(requested_workers)))
        with self.slots.locked():
            active, _ = self.slots.reap_locked()
            snap = self._take_snapshot(stage, classifier)
            decision = self._decide(
                snap,
                requested_workers,
                reserved=active,
                draining=self.slots.drain_enabled(),
                requested_gpu_slots=int(res.gpu_slots),
                requested_cpu_threads=int(res.cpu_threads),
                free_inode_count=(
                    free_inodes(self.state_dir) if self.limits.min_free_inodes > 0 else None
                ),
            )
            if decision.allowed:
                decision = self._check_incoming(decision, snap, res)
            if not decision.allowed:
                return AdmissionResult(decision=decision, lease=None)
            workers = min(res.workers, max(1, decision.recommended_workers))
            now = self._clock()
            resolved_env = env_id or self.env_id
            resolved_host = host_class or self.host_class
            lease = HostLease(
                lease_id=uuid.uuid4().hex[:12],
                classifier=classifier,
                env_id=resolved_env,
                host_class=resolved_host,
                bundle_id=unique_bundle_id(
                    classifier, env_id=resolved_env, host_class=resolved_host
                ),
                acquired_at=datetime.fromtimestamp(now, timezone.utc).isoformat(),
                expires_at=now + float(ttl_s),
                lease_path=None,
                shard_id=shard_id,
                pid=os.getpid() if pid is None else int(pid),
                reserved_ram_mb=float(res.ram_mb),
                reserved_vram_mb=float(res.vram_mb),
                reserved_workers=int(workers),
                heartbeat_at=now,
                reserved_cpu_threads=int(res.cpu_threads),
                reserved_gpu_slots=int(res.gpu_slots),
                pid_start_time=pid_start_time(os.getpid() if pid is None else int(pid)),
            )
            active.append(lease)
            self.slots._write(active)
            return AdmissionResult(decision=decision, lease=lease)

    def heartbeat(
        self,
        lease_id: str,
        *,
        ttl_s: float = 300.0,
        now: float | None = None,
    ) -> HostLease | None:
        """renew a slot lease so long valid runs are not reaped at their first ttl."""

        return self.slots.heartbeat_slot(lease_id, ttl_s=ttl_s, now=now)

    def release_slot(self, lease: HostLease | str) -> bool:
        """release a slot lease by object or lease_id."""

        lease_id = lease if isinstance(lease, str) else lease.lease_id
        return self.slots.release_slot(lease_id)

    def list_active_slots(self) -> list[HostLease]:
        return self.slots.list_active_slots()

    def set_drain(self, enabled: bool) -> None:
        self.slots.set_drain(enabled)

    # ---- legacy per-file leases -----------------------------------------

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
        now = time.time()
        acquired_at = datetime.now(timezone.utc).isoformat()
        expires_at = now + float(ttl_s)

        lease = HostLease(
            lease_id=lease_id,
            classifier=classifier,
            env_id=resolved_env,
            host_class=resolved_host,
            bundle_id=bundle_id,
            acquired_at=acquired_at,
            expires_at=expires_at,
            lease_path=lease_path,
            pid=os.getpid(),
            heartbeat_at=now,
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
        """release a previously acquired host lease file or slot lease."""

        if lease.lease_path is None:
            self.slots.release_slot(lease.lease_id)
            return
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
        lease_dir: str | Path | None = None,
        *,
        classifier: str,
        ttl_s: float = 300.0,
        env_id: str | None = None,
        host_class: str | None = None,
        reservation: ResourceReservation | None = None,
        requested_workers: int = 1,
        shard_id: str | None = None,
    ) -> Iterator[Any]:
        """context manager for a host lease.

        With lease_dir, keeps the legacy behavior: create and remove a unique
        lease-*.json file, yielding the HostLease. Without lease_dir, performs
        atomic slot admission and yields an AdmissionResult; an admitted slot
        is released on exit.
        """

        if lease_dir is not None:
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
            return

        result = self.admit(
            classifier,
            requested_workers=requested_workers,
            reservation=reservation,
            ttl_s=ttl_s,
            shard_id=shard_id,
            env_id=env_id,
            host_class=host_class,
        )
        try:
            yield result
        finally:
            if result.lease is not None:
                self.slots.release_slot(result.lease.lease_id)


class ResourceGovernor(HostGovernor):
    """backward-compatible name for HostGovernor."""

