"""protocol violation exceptions and counter registry."""

from __future__ import annotations

import os
import threading
from typing import Mapping


class ProtocolViolationError(RuntimeError):
    """base error for concurrency or accounting protocol violations."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(f"protocol_violation:{kind}: {message}")


class UnrecordedJudgeCallError(ProtocolViolationError):
    """hard refusal raised when a cost-bearing judge dispatch lacks a valid lease."""

    def __init__(self, message: str) -> None:
        super().__init__("unrecorded_judge_call", message)


class ManifestHashMismatchError(ProtocolViolationError):
    """hard refusal raised when an artifact manifest or file hash fails verification."""

    def __init__(self, message: str) -> None:
        super().__init__("manifest_hash_mismatch", message)


class StaleBaselineError(RuntimeError):
    """raised when W3 promote detects current changed since W1 baseline_version."""

    def __init__(self, expected: str | None, actual: str | None) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"stale baseline on promote: expected current={expected!r}, actual current={actual!r}"
        )


def is_strict_protocol() -> bool:
    """return true when HC_STRICT_PROTOCOL=1 is active in the environment."""

    raw = os.environ.get("HC_STRICT_PROTOCOL", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


class ViolationRegistry:
    """thread-safe counter map of protocol_violation:<kind> occurrences."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    def record(self, kind: str, count: int = 1) -> int:
        key = kind if kind.startswith("protocol_violation:") else f"protocol_violation:{kind}"
        with self._lock:
            self._counts[key] = self._counts.get(key, 0) + count
            return self._counts[key]

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))

    def merge(self, other: Mapping[str, int]) -> None:
        with self._lock:
            for key, value in other.items():
                norm = key if key.startswith("protocol_violation:") else f"protocol_violation:{key}"
                self._counts[norm] = self._counts.get(norm, 0) + int(value)

    def total(self) -> int:
        with self._lock:
            return sum(self._counts.values())

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
