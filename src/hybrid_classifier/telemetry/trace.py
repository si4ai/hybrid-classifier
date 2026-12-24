"""opt-in per-process JSONL transition trace emitter for protocol conformance."""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import uuid


class TransitionTracer:
    """writes one complete JSONL record per committed protocol transition."""

    def __init__(
        self,
        trace_dir: str | Path | None = None,
        *,
        run_id: str | None = None,
        enabled: bool | None = None,
    ) -> None:
        env_path = os.environ.get("HC_TRACE_PATH", "").strip()
        if trace_dir is None and env_path:
            trace_dir = Path(env_path)
        self._enabled = bool(trace_dir is not None) if enabled is None else bool(enabled)
        self._run_id = run_id or uuid.uuid4().hex[:10]
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._fh: Any = None
        self.path: Path | None = None
        if self._enabled and trace_dir is not None:
            base = Path(trace_dir)
            if base.suffix == ".jsonl":
                base.parent.mkdir(parents=True, exist_ok=True)
                self.path = base
            else:
                base.mkdir(parents=True, exist_ok=True)
                self.path = base / f"trace.{self._pid}.{self._run_id}.jsonl"
            atexit.register(self.close)

    @property
    def enabled(self) -> bool:
        return self._enabled and self.path is not None

    def _ensure_open(self) -> Any:
        if self._fh is None:
            assert self.path is not None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8", buffering=1)
        return self._fh

    def emit(
        self,
        *,
        seq: int,
        protocol: str,
        actor: str,
        op: str,
        key: dict[str, Any],
        state_before: dict[str, Any],
        state_after: dict[str, Any],
        result: Any,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        record: dict[str, Any] = {
            "seq": int(seq),
            "ts": time.time(),
            "pid": self._pid,
            "actor": actor,
            "protocol": protocol,
            "op": op,
            "key": key,
            "state_before": state_before,
            "state_after": state_after,
            "result": result,
        }
        if extra:
            record.update(extra)
        line = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            fh = self._ensure_open()
            os.write(fh.fileno(), line)

    def emit_dispatch(
        self,
        *,
        seq: int,
        actor: str,
        call_id: str,
        attempt: int,
        reservation_id: str,
        window_id: str,
    ) -> None:
        self.emit(
            seq=seq,
            protocol="A",
            actor=actor,
            op="JUDGE_DISPATCH",
            key={
                "reservation_id": reservation_id,
                "call_id": call_id,
                "attempt": attempt,
                "window_id": window_id,
            },
            state_before={"status": "dispatched"},
            state_after={"status": "dispatched"},
            result="dispatched",
        )

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                self._fh.flush()
                os.fsync(self._fh.fileno())

    def close(self) -> None:
        with self._lock:
            if self._fh is not None and not self._fh.closed:
                try:
                    self._fh.flush()
                    os.fsync(self._fh.fileno())
                except OSError:
                    pass
                finally:
                    self._fh.close()
                    self._fh = None
