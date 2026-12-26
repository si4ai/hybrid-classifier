"""per-classifier lock combining in-process RLock and a cross-process file lock."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl module
    fcntl = None  # type: ignore[assignment]


if fcntl is not None:
    _LOCK_EX = fcntl.LOCK_EX
    _LOCK_NB = fcntl.LOCK_NB
    _LOCK_UN = fcntl.LOCK_UN

    def _flock(fd: int, op: int) -> None:
        fcntl.flock(fd, op)

else:  # pragma: no cover - Windows fallback exercised by mocked tests
    _LOCK_EX = 2
    _LOCK_NB = 4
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
        mode = msvcrt.LK_NBLCK if (op & _LOCK_NB) else msvcrt.LK_LOCK
        try:
            msvcrt.locking(fd, mode, 1)
        except OSError as exc:
            raise BlockingIOError(f"lock unavailable: {exc}") from exc


class ClassifierLock:
    """re-entrant in-process mutex paired with a cross-process file lock on loop.lock.

    Uses fcntl.flock on POSIX and a one-byte msvcrt.locking range on Windows.
    """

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
                    flags = _LOCK_EX if blocking else (_LOCK_EX | _LOCK_NB)
                    _flock(fd, flags)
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
                            _flock(fd_to_close, _LOCK_UN)
                        finally:
                            os.close(fd_to_close)
            finally:
                self._mutex.release()
