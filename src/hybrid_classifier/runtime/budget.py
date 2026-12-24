"""Per-classifier Judge call and concurrency budget."""

from __future__ import annotations

import threading


class JudgeBudget:
    """Tracks Judge call quota for one classifier so one busy classifier cannot exhaust another."""

    def __init__(self, *, max_calls_per_run: int = 200, max_concurrency: int = 4) -> None:
        if max_calls_per_run < 0:
            raise ValueError("max_calls_per_run must be >= 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive")
        self.max_calls_per_run = max_calls_per_run
        self.max_concurrency = max_concurrency
        self._lock = threading.Lock()
        self._used = 0
        self.semaphore = threading.Semaphore(max_concurrency)

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_calls_per_run - self._used)

    def try_consume(self, count: int = 1) -> bool:
        if count <= 0:
            return True
        with self._lock:
            if self._used + count > self.max_calls_per_run:
                return False
            self._used += count
            return True

    def reset(self) -> None:
        with self._lock:
            self._used = 0
