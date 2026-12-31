"""host-level slot table guarded by one cross-process file lock.

All mutations of <state_dir>/slots.json happen inside <state_dir>/governor.lock,
so concurrent processes on one host serialize reap, accounting, and reservation.
The lock uses fcntl.flock on POSIX and a one-byte msvcrt.locking range on
Windows, matching runtime/locks.py.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Callable, Iterator

from hybrid_classifier.governor.models import HostLease

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl module
    fcntl = None  # type: ignore[assignment]


if fcntl is not None:
    _LOCK_EX = fcntl.LOCK_EX
    _LOCK_UN = fcntl.LOCK_UN

    def _flock(fd: int, op: int) -> None:
        fcntl.flock(fd, op)

else:  # pragma: no cover - Windows fallback
    _LOCK_EX = 2
    _LOCK_UN = 8

    def _flock(fd: int, op: int) -> None:
        """emulate flock with a one-byte msvcrt.locking range at offset 0."""

        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        if op & _LOCK_UN:
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                return
            except OSError:
                time.sleep(0.01)


SLOTS_SCHEMA_VERSION = 1


def pid_start_time(pid: int) -> float | None:
    """process start time for pid, or None when it cannot be read.

    Linux uses /proc/<pid>/stat starttime (clock ticks since boot). Windows uses
    the process creation FILETIME. Other platforms return None, which falls back
    to the plain pid liveness check.
    """

    if pid <= 0:
        return None
    if os.name == "nt":  # pragma: no cover - exercised only on Windows
        return _windows_pid_start_time(pid)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        fields = stat.rsplit(")", 1)[1].split()
        return float(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _windows_pid_start_time(pid: int) -> float | None:  # pragma: no cover - Windows only
    try:
        import ctypes

        query = 0x1000
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(query, False, int(pid))
        if not handle:
            return None
        try:
            created = ctypes.c_ulonglong(0)
            exited = ctypes.c_ulonglong(0)
            kernel = ctypes.c_ulonglong(0)
            user = ctypes.c_ulonglong(0)
            ok = kernel32.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(kernel),
                ctypes.byref(user),
            )
            return float(created.value) if ok else None
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


def free_inodes(path: str | Path) -> int | None:
    """free inodes available to unprivileged users, or None when unsupported."""

    statvfs = getattr(os, "statvfs", None)
    if os.name == "nt" or statvfs is None:
        return None
    try:
        return int(statvfs(str(path)).f_favail)
    except OSError:
        return None




def default_state_dir() -> Path:
    """host-local governor state directory shared by every process on the host."""

    override = os.environ.get("HC_GOVERNOR_STATE_DIR", "").strip()
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / "hc-governor"


def pid_alive(pid: int) -> bool:
    """return True when pid names a live process on this host."""

    if pid <= 0:
        return True
    if os.name == "nt":  # pragma: no cover - exercised only on Windows
        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    # a zombie has exited but not been reaped; treat it as dead.
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        state = stat.rsplit(")", 1)[1].split()[0]
        if state == "Z":
            return False
    except (OSError, IndexError):
        pass
    return True


def _windows_pid_alive(pid: int) -> bool:  # pragma: no cover - Windows only
    try:
        import ctypes

        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(synchronize, False, int(pid))
        if not handle:
            # error 5 is access denied: the process exists but is not ours.
            return int(kernel32.GetLastError()) == 5
        try:
            return int(kernel32.WaitForSingleObject(handle, 0)) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return True


class HostSlotTable:
    """atomic slots.json table protected by governor.lock, with a drain sentinel."""

    def __init__(
        self,
        state_dir: str | Path | None = None,
        *,
        env_id: str = "env-default",
        clock: Callable[[], float] = time.time,
        alive: Callable[[int], bool] = pid_alive,
        start_time: Callable[[int], float | None] = pid_start_time,
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else default_state_dir()
        self.lock_path = self.state_dir / "governor.lock"
        self.slots_path = self.state_dir / "slots.json"
        self.drain_path = self.state_dir / "governor.drain"
        self.env_id = env_id
        self._clock = clock
        self._alive = alive
        self._start_time = start_time
        self._mutex = threading.RLock()
        self._depth = 0
        self._fd: int | None = None

    # ---- locking -------------------------------------------------------

    @contextmanager
    def locked(self) -> Iterator[None]:
        """hold the host lock; re-entrant within one thread of one process."""

        with self._mutex:
            if self._depth == 0:
                self.state_dir.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    _flock(fd, _LOCK_EX)
                except Exception:
                    os.close(fd)
                    raise
                self._fd = fd
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0 and self._fd is not None:
                    fd_to_close = self._fd
                    self._fd = None
                    try:
                        _flock(fd_to_close, _LOCK_UN)
                    finally:
                        os.close(fd_to_close)

    # ---- persistence ---------------------------------------------------

    def _read(self) -> list[HostLease]:
        try:
            raw = json.loads(self.slots_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            return []
        rows = raw.get("leases", []) if isinstance(raw, dict) else []
        leases: list[HostLease] = []
        for row in rows:
            try:
                leases.append(HostLease.from_dict(row))
            except (KeyError, TypeError, ValueError):
                continue
        return leases

    def _write(self, leases: list[HostLease]) -> None:
        payload = {
            "schema_version": SLOTS_SCHEMA_VERSION,
            "leases": [lease.to_dict() for lease in leases],
        }
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".slots-", suffix=".tmp", dir=str(self.state_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            self._replace_with_retry(tmp_name, self.slots_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _replace_with_retry(self, src: str, dst: Path, *, attempts: int = 6) -> None:
        """os.replace with short backoff for transient windows lock or av contention."""

        delay = 0.01
        for attempt in range(attempts):
            try:
                os.replace(src, dst)
                return
            except OSError:
                if attempt + 1 >= attempts:
                    raise
                time.sleep(delay)
                delay = min(0.2, delay * 2.0)

    # ---- reaping -------------------------------------------------------

    def _reap(self, leases: list[HostLease], now: float) -> tuple[list[HostLease], int]:
        kept: list[HostLease] = []
        reaped = 0
        for lease in leases:
            if lease.expires_at <= now:
                reaped += 1
                continue
            if lease.env_id == self.env_id and lease.pid > 0 and self._pid_gone(lease):
                reaped += 1
                continue
            kept.append(lease)
        return kept, reaped

    def _pid_gone(self, lease: HostLease) -> bool:
        """true when the lease pid is dead or was reused by a different process."""

        if not self._alive(lease.pid):
            return True
        if lease.pid_start_time is None:
            return False
        current = self._start_time(lease.pid)
        if current is None:
            return False
        return abs(float(current) - float(lease.pid_start_time)) > 1e-6

    def reap_locked(self, now: float | None = None) -> tuple[list[HostLease], int]:
        """reap expired and dead-pid leases; caller must hold the host lock."""

        ts = self._clock() if now is None else float(now)
        kept, reaped = self._reap(self._read(), ts)
        if reaped:
            self._write(kept)
        return kept, reaped

    def drain_enabled(self) -> bool:
        return self.drain_path.exists()

    # ---- public operations --------------------------------------------

    def reserve_slot(self, lease: HostLease) -> list[HostLease]:
        """append a lease without admission checks; returns the active leases after insert."""

        with self.locked():
            kept, _ = self.reap_locked()
            kept = [item for item in kept if item.lease_id != lease.lease_id]
            kept.append(lease)
            self._write(kept)
            return list(kept)

    def heartbeat_slot(
        self,
        lease_id: str,
        *,
        ttl_s: float = 300.0,
        now: float | None = None,
    ) -> HostLease | None:
        """extend a live lease by ttl_s from now; returns None if it is gone."""

        if ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0.0")
        with self.locked():
            ts = self._clock() if now is None else float(now)
            kept, _ = self.reap_locked(ts)
            renewed: HostLease | None = None
            updated: list[HostLease] = []
            for lease in kept:
                if lease.lease_id == lease_id:
                    renewed = replace(lease, heartbeat_at=ts, expires_at=ts + float(ttl_s))
                    updated.append(renewed)
                else:
                    updated.append(lease)
            if renewed is not None:
                self._write(updated)
            return renewed

    def release_slot(self, lease_id: str) -> bool:
        """remove a lease; returns True when it was present."""

        with self.locked():
            leases = self._read()
            kept = [lease for lease in leases if lease.lease_id != lease_id]
            if len(kept) == len(leases):
                return False
            self._write(kept)
            return True

    def list_active_slots(self) -> list[HostLease]:
        """return active leases after reaping expired and dead-pid entries."""

        with self.locked():
            kept, _ = self.reap_locked()
            return list(kept)

    def set_drain(self, enabled: bool) -> None:
        """create or remove the drain sentinel that blocks new admissions."""

        with self.locked():
            self.state_dir.mkdir(parents=True, exist_ok=True)
            if enabled:
                self.drain_path.write_text("drain\n", encoding="utf-8")
            else:
                self.drain_path.unlink(missing_ok=True)
