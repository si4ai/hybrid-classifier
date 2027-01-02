"""Local, fail-open JSONL telemetry for hc CLI invocations."""
from __future__ import annotations

import argparse
import contextvars
import functools
import io
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from hybrid_classifier import __version__

_DISABLED = frozenset({"off", "0", "false", "none"})


def telemetry_path() -> Path | None:
    """Return the destination for this invocation, or None when disabled."""
    value = os.environ.get("AED_TELEMETRY_PATH", "")
    if value.strip().lower() in _DISABLED:
        return None
    for entry in value.split(os.pathsep):
        if entry.strip():
            return Path(os.path.expanduser(entry.strip()))
    key = "LOCALAPPDATA" if os.name == "nt" else "XDG_STATE_HOME"
    base = os.environ.get(key) or os.path.join(os.path.expanduser("~"), ".local", "state")
    return Path(base) / "aed" / "telemetry.jsonl"


class _BinaryCounter:
    def __init__(self, counter: _Counter) -> None:
        self._counter = counter

    def write(self, data: Any) -> Any:
        written = self._counter.stream.buffer.write(data)
        try:
            self._counter.shown += memoryview(data).nbytes if written is None else int(written)
        except Exception:
            pass
        return written

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._counter.stream.buffer, name)


class _Counter:
    """forward stdout unchanged while counting emitted bytes."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.shown = 0
        self._newline: str | None = None
        self._text = isinstance(stream, io.TextIOWrapper)
        if isinstance(stream, _Counter):
            self._text = stream._text
            self._newline = stream._newline

    @property
    def buffer(self) -> _BinaryCounter:
        _ = self.stream.buffer
        return _BinaryCounter(self)

    def reconfigure(self, *args: Any, **kwargs: Any) -> Any:
        result = self.stream.reconfigure(*args, **kwargs)
        try:
            if "newline" in kwargs:
                self._newline = kwargs["newline"]
        except Exception:
            pass
        return result

    def write(self, value: str) -> Any:
        before = self.stream.shown if isinstance(self.stream, _Counter) else 0
        written = self.stream.write(value)
        try:
            if isinstance(self.stream, _Counter):
                self.shown += self.stream.shown - before
                return written
            part = value if written is None else value[:written]
            encoding = "utf-8"
            errors = "backslashreplace"
            if self._text:
                encoding = self.stream.encoding or "utf-8"
                errors = self.stream.errors or "strict"
                if self._newline is None:
                    if os.name == "nt":
                        part = part.replace("\n", os.linesep)
                elif self._newline not in ("", "\n"):
                    part = part.replace("\n", self._newline)
            self.shown += len(part.encode(encoding, errors))
        except Exception:
            pass
        return written

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


class _Invocation:
    def __init__(self) -> None:
        self.cmd = "hc"


_current: contextvars.ContextVar[_Invocation | None] = contextvars.ContextVar(
    "hc_cli_telemetry", default=None
)


def identify(parser: argparse.ArgumentParser, argv: Sequence[str]) -> None:
    """Record only a registered top-level command, never its arguments."""
    try:
        invocation = _current.get()
        if invocation is None:
            return
        known: Any = ()
        options: dict[str, argparse.Action] = {}
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                known = action.choices
            options.update({name: action for name in action.option_strings})
        index = 0
        while index < len(argv):
            arg = argv[index]
            index += 1
            if arg == "--":
                if index < len(argv) and argv[index] in known:
                    invocation.cmd = f"hc {argv[index]}"
                return
            if arg.startswith("-") and arg != "-":
                name, sep, _ = arg.partition("=")
                option = options.get(name)
                if option is None and name.startswith("--"):
                    matches = [a for n, a in options.items() if n.startswith(name)]
                    if len(matches) == 1:
                        option = matches[0]
                if option is not None and option.nargs != 0 and not sep:
                    index += 1
                continue
            if arg in known:
                invocation.cmd = f"hc {arg}"
            return
    except Exception:
        pass


def _open_append(path: Path) -> int:
    if os.name != "nt":
        return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    # Windows CRT append performs a seek followed by a write; use an atomic append handle.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.CreateFileW(str(path), 0x4, 0x7, None, 4, 0x80, None)
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_APPEND | getattr(os, "O_BINARY", 0))
    except Exception:
        kernel32.CloseHandle(handle)
        raise


class CliTelemetryLog:
    """Append one UTF-8 JSON line for a CLI invocation."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, cmd: str, exit_code: int, duration_ms: float, shown_bytes: int) -> None:
        try:
            event = {
                "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "tool": "hc",
                "tool_version": __version__,
                "cmd": cmd,
                "exit_code": int(exit_code),
                "duration_ms": round(float(duration_ms), 2),
                "shown_bytes": int(shown_bytes),
                "raw_bytes": int(shown_bytes),
                "agent": os.environ.get("AED_AGENT") or os.environ.get("MILL_DESK") or "",
                "host": socket.gethostname(),
            }
            try:
                data = (json.dumps(event, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
            except UnicodeEncodeError:
                data = (json.dumps(event, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = _open_append(self.path)
            try:
                view = memoryview(data)
                while view:
                    n = os.write(fd, view)
                    if n <= 0:
                        raise OSError("telemetry write made no progress")
                    view = view[n:]
            finally:
                os.close(fd)
        except Exception:
            pass


def recorded(fn: Callable[..., int]) -> Callable[..., int]:
    """Record each CLI invocation without changing its output or result."""

    @functools.wraps(fn)
    def wrapper(argv: Sequence[str] | None = None) -> int:
        path = None
        counter = None
        token = None
        invocation = _Invocation()
        start = 0.0
        try:
            start = time.perf_counter()
            path = telemetry_path()
            if path is not None:
                token = _current.set(invocation)
                if sys.stdout is not None:
                    counter = _Counter(sys.stdout)
                    sys.stdout = counter  # type: ignore[assignment]
        except Exception:
            try:
                if counter is not None and sys.stdout is counter:
                    sys.stdout = counter.stream
                if token is not None:
                    _current.reset(token)
            except Exception:
                pass
            path = None
        if path is None:
            if _current.get() is None:
                return fn(argv)
            disabled_token = _current.set(None)
            try:
                return fn(argv)
            finally:
                _current.reset(disabled_token)

        code = 1
        try:
            result = fn(argv)
            try:
                code = int(result)
            except Exception:
                pass
            return result
        except SystemExit as exc:
            try:
                code = 0 if exc.code is None else (int(exc.code) if isinstance(exc.code, int) else 1)
            except Exception:
                pass
            raise
        except KeyboardInterrupt:
            code = 130
            raise
        finally:
            try:
                if counter is not None:
                    sys.stdout = counter.stream
            except Exception:
                pass
            try:
                if token is not None:
                    _current.reset(token)
            except Exception:
                pass
            try:
                CliTelemetryLog(path).write(
                    invocation.cmd,
                    code,
                    (time.perf_counter() - start) * 1000,
                    counter.shown if counter is not None else 0,
                )
            except Exception:
                pass

    return wrapper
