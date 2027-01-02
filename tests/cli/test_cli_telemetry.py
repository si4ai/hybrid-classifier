"""Local CLI telemetry: destinations, schema, privacy, and fail-open behavior."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from hybrid_classifier import __version__
cli = importlib.import_module("hybrid_classifier.cli.main")
from hybrid_classifier.cli import telemetry

ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    "ts", "tool", "tool_version", "cmd", "exit_code", "duration_ms",
    "shown_bytes", "raw_bytes", "agent", "host",
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    values = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "LOCALAPPDATA": str(tmp_path / "state"),
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    for key in ("AED_TELEMETRY_PATH", "AED_AGENT", "MILL_DESK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(ROOT)
    return {**{k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR") if k in os.environ}, "HOME": str(home), "USERPROFILE": str(home), "XDG_STATE_HOME": str(tmp_path / "state"), "LOCALAPPDATA": str(tmp_path / "state"), "HC_META_SHADOW_LOG": "off", "PYTHONPATH": str(ROOT / "src")}


def run(env, *args, **changes):
    e = dict(env)
    for key, value in changes.items():
        if value is None:
            e.pop(key, None)
        else:
            e[key] = str(value)
    return subprocess.run(
        [sys.executable, "-c",
         "import sys; from hybrid_classifier.cli.main import main; sys.exit(main())", *args],
        cwd=ROOT, env=e, input=b"", capture_output=True, timeout=60,
    )


def events(path):
    data = Path(path).read_bytes()
    assert data.endswith(b"\n")
    assert b"\r" not in data
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    for row in rows:
        assert set(row) == FIELDS
        assert isinstance(row["ts"], str) and row["ts"].endswith("Z")
        ts = datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
        assert ts.utcoffset().total_seconds() == 0
        assert abs((datetime.now(timezone.utc) - ts).total_seconds()) < 300
        assert row["tool"] == "hc"
        assert row["tool_version"] == __version__
        assert isinstance(row["cmd"], str) and (row["cmd"] == "hc" or row["cmd"].startswith("hc "))
        assert type(row["exit_code"]) is int
        assert type(row["duration_ms"]) is float and row["duration_ms"] >= 0
        assert row["duration_ms"] == round(row["duration_ms"], 2)
        assert type(row["shown_bytes"]) is int and row["shown_bytes"] >= 0
        assert type(row["raw_bytes"]) is int and row["raw_bytes"] == row["shown_bytes"]
        assert isinstance(row["agent"], str)
        assert row["host"] == socket.gethostname()
    return rows


def default(tmp_path):
    return tmp_path / "state" / "aed" / "telemetry.jsonl"


@pytest.mark.parametrize("value", [None, ""])
def test_default_path_appends_one_event_per_invocation(tmp_path, env, value):
    assert not default(tmp_path).parent.exists()
    first = run(env, "train", "--validate-only", "--config", "examples/hybrid-classifier.toml", "--json",
                AED_TELEMETRY_PATH=value)
    second = run(env, "--version", AED_TELEMETRY_PATH=value)
    assert first.returncode == second.returncode == 0, (first.stderr, second.stderr)
    rows = events(default(tmp_path))
    assert [r["cmd"] for r in rows] == ["hc train", "hc"]
    assert [r["exit_code"] for r in rows] == [0, 0]
    assert [r["shown_bytes"] for r in rows] == [len(first.stdout), len(second.stdout)]
    assert rows[0]["shown_bytes"] > 0
    assert rows[0]["agent"] == ""
    disabled = run(env, "train", "--validate-only", "--config", "examples/hybrid-classifier.toml", "--json",
                   AED_TELEMETRY_PATH="off")
    assert (disabled.returncode, disabled.stdout, disabled.stderr) == (
        first.returncode, first.stdout, first.stderr)
    assert len(events(default(tmp_path))) == 2


@pytest.mark.parametrize("platform", ["posix", "nt"])
def test_platform_default_and_fallback_paths(tmp_path, env, monkeypatch, platform):
    proxy = SimpleNamespace(**{
        name: getattr(os, name)
        for name in ("environ", "path", "pathsep")
    })
    proxy.name = platform
    monkeypatch.setattr(telemetry, "os", proxy)
    key = "LOCALAPPDATA" if platform == "nt" else "XDG_STATE_HOME"
    monkeypatch.setenv(key, str(tmp_path / "platform"))
    assert telemetry.telemetry_path() == tmp_path / "platform" / "aed" / "telemetry.jsonl"
    fallback = tmp_path / "home" / ".local" / "state" / "aed" / "telemetry.jsonl"
    monkeypatch.setenv(key, "")
    assert telemetry.telemetry_path() == fallback
    monkeypatch.delenv(key)
    assert telemetry.telemetry_path() == fallback
    assert not fallback.parent.exists()


@pytest.mark.parametrize("value", [
    "off", "0", "false", "none", "OFF", "False", "NONE", " Off ", "\tFaLsE\n",
])
def test_opt_out_writes_nothing_and_preserves_stdout(tmp_path, env, monkeypatch, value):
    monkeypatch.setenv("AED_TELEMETRY_PATH", value)
    before = sys.stdout
    seen = []

    @telemetry.recorded
    def command(argv=None):
        seen.append(sys.stdout)
        return 0

    assert telemetry.telemetry_path() is None
    assert command([]) == 0
    assert seen[0] is before and sys.stdout is before
    assert cli.main(["train", "--validate-only", "--config", "examples/hybrid-classifier.toml"]) == 0
    assert not default(tmp_path).parent.exists()
    assert not (tmp_path / "home" / ".local").exists()


def test_subprocess_opt_out_creates_no_directory(tmp_path, env):
    result = run(env, "--version", AED_TELEMETRY_PATH=" OFF ")
    assert result.returncode == 0
    assert not default(tmp_path).parent.exists()


def test_custom_path_override_creates_parent_and_appends(tmp_path, env):
    target = tmp_path / "custom" / "nested" / "events.jsonl"
    for _ in range(2):
        result = run(env, "--version", AED_TELEMETRY_PATH=target)
        assert result.returncode == 0
    assert len(events(target)) == 2
    assert not default(tmp_path).parent.exists()


def test_override_uses_first_nonempty_entry_and_expands_home(tmp_path, env, monkeypatch):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    monkeypatch.setenv("AED_TELEMETRY_PATH", os.pathsep.join(["", " ", str(first), str(second)]))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert len(events(first)) == 1
    assert not second.exists()
    monkeypatch.setenv("AED_TELEMETRY_PATH", os.path.join("~", "events.jsonl"))
    assert telemetry.telemetry_path() == tmp_path / "home" / "events.jsonl"


@pytest.mark.parametrize("agent,desk,expected", [
    ("agent-\u00e9", "desk", "agent-\u00e9"),
    ("", "desk", "desk"),
    (None, "desk", "desk"),
    (None, None, ""),
])
def test_agent_selection_and_utf8(tmp_path, env, agent, desk, expected):
    result = run(env, "--version", AED_AGENT=agent, MILL_DESK=desk)
    assert result.returncode == 0
    assert events(default(tmp_path))[0]["agent"] == expected
    if agent:
        assert agent.encode("utf-8") in default(tmp_path).read_bytes()


@pytest.mark.parametrize("args,cmd,code", [
    (["train", "--validate-only", "--config", "examples/hybrid-classifier.toml", "--json"], "hc train", 0),
    (["--format", "json", "train", "--validate-only", "--config", "examples/hybrid-classifier.toml"], "hc train", 0),
    (["--format=json", "train", "--validate-only", "--config", "examples/hybrid-classifier.toml"], "hc train", 0),
    (["--md", "train", "--validate-only", "--config", "examples/hybrid-classifier.toml"], "hc train", 0),
    (["train", "--help"], "hc train", 0),
    (["--help"], "hc", 0),
    ([], "hc", 2),
    (["unknown-private-command"], "hc", 2),
    (["train", "--config", "private-config-path"], "hc train", 2),
    (["train", "--validate-only", "--config", "private-config-path"], "hc train", 2),
    (["train", "--format", "secret-value"], "hc train", 2),
    (["--json", "train", "--md"], "hc train", 2),
])
def test_cli_commands_and_errors_record_no_arguments(tmp_path, env, args, cmd, code):
    before = sys.stdout
    try:
        actual = cli.main(args)
    except SystemExit as exc:
        actual = exc.code
    assert sys.stdout is before
    assert actual == code
    rows = events(default(tmp_path))
    assert len(rows) == 1
    assert rows[0]["cmd"] == cmd
    assert rows[0]["exit_code"] == code
    text = default(tmp_path).read_text(encoding="utf-8")
    for secret in ("unknown-private-command", "private-config-path", "secret-value", str(ROOT)):
        assert secret not in text


def test_command_names_follow_registered_parser_commands(tmp_path, env, monkeypatch):
    parser = argparse.ArgumentParser(prog="hc")
    sub = parser.add_subparsers(dest="command", required=True)
    ledger = sub.add_parser("ledger")
    ledger.set_defaults(func=lambda args: 0)
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    assert cli.main(["ledger"]) == 0
    assert events(default(tmp_path))[0]["cmd"] == "hc ledger"


def test_help_does_not_mention_cli_telemetry(env):
    parser = cli.build_parser()
    commands = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            commands = list(action.choices)
    helpers = [parser] + [
        parser._subparsers._group_actions[0].choices[name] for name in commands
    ]
    for item in helpers:
        text = item.format_help()
        for marker in ("AED_TELEMETRY_PATH", "AED_AGENT", "--telemetry", "aed/telemetry.jsonl"):
            assert marker not in text
    result = run(env, "--help")
    assert result.returncode == 0
    assert b"AED_TELEMETRY_PATH" not in result.stdout
    assert b"--telemetry" not in result.stdout


@pytest.mark.parametrize("kind", ["blocked-parent", "directory", "permission"])
def test_write_failure_does_not_change_cli_output(tmp_path, env, kind):
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    if kind == "permission":
        if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
            pytest.skip("requires POSIX permissions enforced for a non-root user")
        readonly = tmp_path / "readonly"
        readonly.mkdir()
        readonly.chmod(0o500)
        target = readonly / "events.jsonl"
    elif kind == "directory":
        target = tmp_path / "directory"
        target.mkdir()
    else:
        target = blocker / "events.jsonl"
    try:
        for args in (["--version"], ["train"], ["train", "--validate-only", "--config", "missing-config.toml"]):
            baseline = run(env, *args, AED_TELEMETRY_PATH="off")
            actual = run(env, *args, AED_TELEMETRY_PATH=target)
            assert (actual.returncode, actual.stdout, actual.stderr) == (
                baseline.returncode, baseline.stdout, baseline.stderr)
    finally:
        if kind == "permission":
            readonly.chmod(0o700)


@pytest.mark.parametrize("failure", ["telemetry_path", "hostname"])
def test_setup_and_serialization_failures_are_silent(tmp_path, env, monkeypatch, capsys, failure):
    def fail(*args, **kwargs):
        raise OSError("unavailable")

    baseline = cli.main(["train", "--validate-only", "--config", "examples/hybrid-classifier.toml", "--json"])
    expected = capsys.readouterr()
    if failure == "telemetry_path":
        monkeypatch.setattr(telemetry, "telemetry_path", fail)
    else:
        monkeypatch.setattr(telemetry.socket, "gethostname", fail)
    before = sys.stdout
    assert cli.main(["train", "--validate-only", "--config", "examples/hybrid-classifier.toml", "--json"]) == baseline
    actual = capsys.readouterr()
    assert json.loads(actual.out).keys() == json.loads(expected.out).keys()
    assert actual.err == expected.err == ""
    assert sys.stdout is before


@pytest.mark.parametrize("exc,code", [
    (RuntimeError("broken"), 1),
    (KeyboardInterrupt(), 130),
    (SystemExit(3), 3),
    (SystemExit(None), 0),
    (SystemExit("message"), 1),
])
def test_exceptions_propagate_and_stdout_is_restored(tmp_path, env, exc, code):
    @telemetry.recorded
    def command(argv=None):
        sys.stdout.write("partial")
        raise exc

    out = io.StringIO()
    before = sys.stdout
    with contextlib.redirect_stdout(out):
        with pytest.raises(type(exc)) as caught:
            command([])
        assert sys.stdout is out
    assert caught.value is exc
    assert sys.stdout is before
    assert out.getvalue() == "partial"
    row = events(default(tmp_path))[0]
    assert row["exit_code"] == code
    assert row["shown_bytes"] == len("partial")


def test_text_binary_and_writelines_counts(tmp_path, env, monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="utf-8")

    @telemetry.recorded
    def command(argv=None):
        sys.stdout.reconfigure(newline='\n')
        sys.stdout.write("\u00e9\n")
        sys.stdout.writelines(["a", "b"])
        sys.stdout.flush()
        sys.stdout.buffer.write(b"\x00\x01")
        sys.stdout.buffer.writelines([b"z"])
        return 4

    clock = iter([10.0, 10.0123456])
    monkeypatch.setattr(telemetry, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    with contextlib.redirect_stdout(stream):
        assert command([]) == 4
        assert sys.stdout is stream
    stream.flush()
    row = events(default(tmp_path))[0]
    assert row["shown_bytes"] == len(raw.getvalue()) == 8
    assert row["duration_ms"] == 12.35
    assert row["exit_code"] == 4


def test_windows_newline_translation_and_reconfigure(tmp_path, env, monkeypatch):
    proxy = SimpleNamespace(**{name: getattr(os, name) for name in dir(os) if not name.startswith("__")})
    proxy.name = "nt"
    proxy.linesep = "\r\n"
    monkeypatch.setattr(telemetry, "os", proxy)

    class Stream(io.TextIOWrapper):
        def write(self, value):
            # emulate the bytes a Windows text stream writes when running on POSIX.
            encoded = value
            if getattr(self, "translate", True):
                encoded = value.replace("\n", "\r\n")
            self.buffer.write(encoded.encode(self.encoding))
            return len(value)

    raw = io.BytesIO()
    stream = Stream(raw, encoding="utf-8", newline="")

    counter = telemetry._Counter(stream)
    counter.write("one\ntwo\n")
    counter.reconfigure(newline="\n")
    stream.translate = False
    counter.write("three\n")
    assert counter.shown == len(raw.getvalue()) == 16


def test_stringio_without_binary_buffer(tmp_path, env):
    @telemetry.recorded
    def command(argv=None):
        assert not hasattr(sys.stdout, "buffer")
        return 0

    with contextlib.redirect_stdout(io.StringIO()):
        assert command([]) == 0


def test_nested_invocations_restore_each_stream(tmp_path, env, monkeypatch):
    @telemetry.recorded
    def inner(argv=None):
        identify = cli.build_parser()
        telemetry.identify(identify, argv)
        sys.stdout.write("inner")
        return 0

    @telemetry.recorded
    def outer(argv=None):
        telemetry.identify(cli.build_parser(), argv)
        current = sys.stdout
        sys.stdout.write("a")
        inner(["train"])
        assert sys.stdout is current
        path = os.environ["XDG_STATE_HOME"]
        os.environ["AED_TELEMETRY_PATH"] = "off"
        try:
            inner(["export"])
        finally:
            os.environ.pop("AED_TELEMETRY_PATH")
        assert os.environ["XDG_STATE_HOME"] == path
        assert sys.stdout is current
        sys.stdout.write("z")
        return 0

    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert outer(["mcp"]) == 0
        assert sys.stdout is out
    rows = events(default(tmp_path))
    assert [(r["cmd"], r["shown_bytes"]) for r in rows] == [("hc train", 5), ("hc mcp", 12)]


def test_event_matches_aed_cli_event_schema(tmp_path, env):
    aed = pytest.importorskip("agent_efficiency_dashboard.analysis.cli_telemetry")
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    with pytest.raises(SystemExit):
        cli.main(["unknown"])
    for row, code in zip(events(default(tmp_path)), [0, 2]):
        record = aed.parse_cli_event_payload(row)
        assert record.id
        assert record.ts == datetime.fromisoformat(row["ts"].replace("Z", "+00:00"))
        assert record.cmd == row["cmd"]
        assert record.exit_code == code
        assert record.duration_ms == row["duration_ms"]
        assert record.shown_bytes == row["shown_bytes"]
        assert record.raw_bytes == row["raw_bytes"]
        assert record.tool_version == __version__
        assert record.host == socket.gethostname()
