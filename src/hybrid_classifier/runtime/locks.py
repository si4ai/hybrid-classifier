"""Per-classifier lock isolating training, promotion, and loop runs."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Iterator


class ClassifierLock:
    """In-process mutex plus lockfile marker for a single named classifier."""

    def __init__(self, state_dir: str | Path, classifier: str) -> None:
        self.classifier = classifier
        self.lock_path = Path(state_dir) / classifier / "loop.lock"
        self._mutex = threading.RLock()

    @contextmanager
    def acquire(self, *, blocking: bool = True) -> Iterator[None]:
        got = self._mutex.acquire(blocking=blocking)
        if not got:
            raise BlockingIOError(f"Classifier {self.classifier!r} is currently locked")
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            self.lock_path.write_text(f"{self.classifier}\n", encoding="utf-8")
            yield
        finally:
            try:
                if self.lock_path.exists():
                    self.lock_path.unlink()
            finally:
                self._mutex.release()
