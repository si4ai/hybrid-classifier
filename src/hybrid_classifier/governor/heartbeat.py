"""background lease heartbeat timer thread."""

from __future__ import annotations

import threading
from typing import Callable, Protocol


class _HeartbeatTarget(Protocol):
    def heartbeat(self, lease_id: str, *, ttl_s: float = 300.0) -> object: ...


class LeaseHeartbeat:
    """renew a slot lease on a daemon timer thread until stopped.

    Explicit heartbeat() calls at fold or trial boundaries remain supported;
    this helper covers long stretches between them. The thread stops cleanly
    on stop(), on context exit, and when the lease is gone.
    """

    def __init__(
        self,
        governor: _HeartbeatTarget,
        lease_id: str,
        *,
        ttl_s: float = 300.0,
        interval_s: float | None = None,
        on_lost: Callable[[str], None] | None = None,
    ) -> None:
        if ttl_s <= 0.0:
            raise ValueError("ttl_s must be > 0.0")
        self.governor = governor
        self.lease_id = lease_id
        self.ttl_s = float(ttl_s)
        self.interval_s = float(interval_s) if interval_s is not None else max(0.1, ttl_s / 3.0)
        if self.interval_s <= 0.0:
            raise ValueError("interval_s must be > 0.0")
        self._on_lost = on_lost
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.beats = 0
        self.lost = False

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> "LeaseHeartbeat":
        if self.running:
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"lease-heartbeat-{self.lease_id}",
            daemon=True,
        )
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                renewed = self.governor.heartbeat(self.lease_id, ttl_s=self.ttl_s)
            except Exception:
                continue
            if renewed is None:
                self.lost = True
                if self._on_lost is not None:
                    self._on_lost(self.lease_id)
                return
            self.beats += 1

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        self._thread = None

    def __enter__(self) -> "LeaseHeartbeat":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
