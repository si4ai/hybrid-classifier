"""per-classifier lock combining in-process RLock and cross-process fcntl.flock."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import threading
import time
from typing import Iterator


class ClassifierLock:
    """re-entrant in-process mutex paired with cross-process fcntl.flock on loop.lock."""

    def __init__(self, state_dir: str | Path, classifier: str) -> None:
        self.classifier = classifier
        self.lock_path = Path(state_dir) / classifier / "loop.lock"
        self._mutex = threading.RLock()
        self._depth = 0
        self._fd: int | None = None
        self.last_wait_ms: float = 0.0

    @contextmanager
    def acquire(self, *, blocking: bool = True) -> Iterator[None]:
        t0 = time.perf_counter()
        got = self._mutex.acquire(blocking=blocking)
        if not got:
            raise BlockingIOError(f"Classifier {self.classifier!r} is currently locked")
        fd_acquired = False
        try:
            if self._depth == 0:
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
                try:
                    flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, flags)
                except Exception:
                    os.close(fd)
                    raise
                self._fd = fd
                fd_acquired = True
            self._depth += 1
            self.last_wait_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            yield
        finally:
            try:
                if fd_acquired or self._depth > 0:
                    self._depth = max(0, self._depth - 1)
                    if self._depth == 0 and self._fd is not None:
                        fd_to_close = self._fd
                        self._fd = None
                        try:
                            fcntl.flock(fd_to_close, fcntl.LOCK_UN)
                        finally:
                            os.close(fd_to_close)
            finally:
                self._mutex.release()
