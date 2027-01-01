"""tests for hc mcp (stdio JSON-RPC 2.0 MCP server) and the Docker packaging."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.mcp.jsonrpc import encode_message, parse_message
from hybrid_classifier.mcp.server import McpServer, serve_stdio
from hybrid_classifier.mcp.tools import ToolRegistry

ROOT = Path(__file__).resolve().parents[2]
CONFIG = str(ROOT / "examples" / "hybrid-classifier.toml")
LABELED = str(ROOT / "examples" / "rco_concepts.labeled.jsonl")
TOOL_NAMES = ["hc_classify", "hc_search", "hc_loop", "hc_collate", "hc_status", "hc_loop_derivatives", "hc_loop_gate", "hc_loop_profiles"]


def _exchange(messages: list[object]) -> list[dict]:
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
    stdout = io.StringIO()
    assert serve_stdio(McpServer(), stdin, stdout) == 0
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def _request(msg_id: int, method: str, params: dict | None = None) -> dict:
    msg: dict = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def _call(name: str, arguments: dict | None = None, msg_id: int = 9) -> dict:
    params: dict = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return _exchange([_request(msg_id, "tools/call", params)])[0]


@pytest.fixture()
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture()
def trained(workdir: Path) -> Path:
    assert cli_main(["train", "--config", "examples/hybrid-classifier.toml", "--classifier", "rco_concepts", "--input", "examples/rco_concepts.labeled.jsonl", "--json"]) == 0
    return workdir


# --- protocol ---------------------------------------------------------------


def test_initialize_echoes_supported_version_and_lists_tools_capability() -> None:
    [resp] = _exchange([_request(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})])
    assert resp["jsonrpc"] == "2.0" and resp["id"] == 1
    result = resp["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert "tools" in result["capabilities"]
    assert result["serverInfo"]["name"] == "hybrid-classifier"
    assert "hc_classify" in result["instructions"]


def test_initialize_unknown_version_falls_back_to_latest() -> None:
    [resp] = _exchange([_request(1, "initialize", {"protocolVersion": "1999-01-01"})])
    assert resp["result"]["protocolVersion"] == "2025-06-18"


def test_initialized_notification_gets_no_response_and_ping_returns_empty() -> None:
    responses = _exchange([
        _request(1, "initialize", {}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/unknown"},
        _request(2, "ping"),
    ])
    assert [r["id"] for r in responses] == [1, 2]
    assert responses[1]["result"] == {}


def test_parse_error_invalid_request_and_unknown_method() -> None:
    stdin = io.StringIO("{not json\n\n" + json.dumps({"id": 7, "method": "ping"}) + "\n" + json.dumps(_request(3, "no/such")) + "\n")
    stdout = io.StringIO()
    serve_stdio(McpServer(), stdin, stdout)
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses[0]["error"]["code"] == -32700 and responses[0]["id"] is None
    assert responses[1]["error"]["code"] == -32600
    assert responses[2]["error"]["code"] == -32601
    assert "tools/call" in responses[2]["error"]["data"]["supported_methods"]


def test_encoded_messages_are_single_ascii_lines() -> None:
    line = encode_message({"jsonrpc": "2.0", "id": 1, "result": {"text": "caf\u00e9\nnext"}})
    assert line.endswith("\n") and line.count("\n") == 1
    line.encode("ascii")
    assert parse_message(line)["result"]["text"] == "caf\u00e9\nnext"


def test_tools_list_names_and_schemas() -> None:
    [resp] = _exchange([_request(2, "tools/list")])
    tools = resp["result"]["tools"]
    assert [t["name"] for t in tools] == TOOL_NAMES
    for tool in tools:
        assert tool["description"]
        assert tool["inputSchema"]["type"] == "object"
        assert tool["inputSchema"]["additionalProperties"] is False
    by_name = {t["name"]: t for t in tools}
    assert by_name["hc_classify"]["inputSchema"]["required"] == ["config", "classifier"]
    assert by_name["hc_search"]["inputSchema"]["properties"]["strategy"]["enum"] == ["monte_carlo", "halving", "grid", "hyperband", "bayesian", "evolutionary", "bandit", "local_search"]
    assert by_name["hc_collate"]["inputSchema"]["required"] == ["inputs"]


# --- tools/call -------------------------------------------------------------


def test_hc_classify_matches_cli_output(trained: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["classify", "--config", CONFIG, "--classifier", "rco_concepts", "--text", "http api route", "--profile", "recall", "--profile", "precision", "--json"]) == 0
    cli_rows = json.loads(capsys.readouterr().out)
    resp = _call("hc_classify", {"config": CONFIG, "classifier": "rco_concepts", "text": "http api route", "profiles": ["recall", "precision"]})
    result = resp["result"]
    assert result["isError"] is False
    assert result["structuredContent"]["result"] == cli_rows
    assert json.loads(result["content"][0]["text"]) == cli_rows


def test_hc_classify_from_jsonl_input(trained: Path) -> None:
    result = _call("hc_classify", {"config": CONFIG, "classifier": "rco_concepts", "input": LABELED, "no_judge": True})["result"]
    assert result["isError"] is False
    assert len(result["structuredContent"]["result"]) > 1


def test_hc_classify_before_training_is_tool_error_with_hint(workdir: Path) -> None:
    resp = _call("hc_classify", {"config": CONFIG, "classifier": "rco_concepts", "text": "http api route"})
    assert "error" not in resp
    result = resp["result"]
    assert result["isError"] is True
    assert "no promoted artifact" in result["structuredContent"]["error"]
    assert "hc loop run" in result["structuredContent"]["hint"]
    assert result["structuredContent"]["exit_code"] == 2


def test_hc_search_returns_report_and_journals_run(trained: Path) -> None:
    result = _call("hc_search", {"config": CONFIG, "classifier": "rco_concepts", "input": LABELED, "trials": 3, "out_bundle": "trials.json"})["result"]
    assert result["isError"] is False
    report = result["structuredContent"]
    assert {"trials", "pareto_frontier", "promotion", "resource_snapshot"} <= set(report)
    assert Path("trials.json").is_file()
    runs = list((trained / "state" / "dashboard" / "runs").glob("*.json"))
    assert any(json.loads(p.read_text())["kind"] == "search" for p in runs)


def test_hc_loop_returns_decision(trained: Path) -> None:
    result = _call("hc_loop", {"config": CONFIG, "classifier": "rco_concepts", "input": LABELED, "trainer": "prototype"})["result"]
    assert result["isError"] is False
    loop = result["structuredContent"]
    assert loop["classifier"] == "rco_concepts"
    assert loop["decision"] in ("promote", "reject", "keep")
    assert loop["trainer"] == "prototype"


def test_hc_collate_merges_bundles_and_writes_output(trained: Path) -> None:
    for env in ("env-a", "env-b"):
        assert cli_main(["search", "--config", CONFIG, "--classifier", "rco_concepts", "--input", LABELED, "--trials", "2", "--env-id", env, "--out-bundle", f"{env}.json", "--json"]) == 0
    result = _call("hc_collate", {"inputs": ["env-a.json", "env-b.json"], "output": "merged.json"})["result"]
    assert result["isError"] is False
    merged = json.loads(Path("merged.json").read_text())
    assert merged["bundle_count"] == 2
    assert sorted(merged["environments"]) == ["env-a", "env-b"]
    assert "leaderboard" in merged["search_summary"]
    inline = _call("hc_collate", {"inputs": ["env-a.json", "env-b.json"]})["result"]["structuredContent"]
    assert inline["bundle_count"] == 2


def test_hc_status_reports_version_resources_and_classifiers(workdir: Path) -> None:
    status = _call("hc_status", {"config": CONFIG, "probe_gpu": False})["result"]["structuredContent"]
    assert status["version"]
    assert "bottleneck" in status["resources"]
    assert {row["name"] for row in status["classifiers"]} >= {"rco_concepts"}
    bare = _call("hc_status", {})["result"]["structuredContent"]
    assert "classifiers" not in bare and "resources" in bare


# --- tool errors ------------------------------------------------------------


def test_unknown_tool_is_invalid_params_with_valid_tools() -> None:
    resp = _call("hc_train", {})
    assert resp["error"]["code"] == -32602
    assert resp["error"]["data"]["valid_tools"] == TOOL_NAMES


def test_missing_tool_name_is_invalid_params() -> None:
    resp = _exchange([_request(4, "tools/call", {"arguments": {}})])[0]
    assert resp["error"]["code"] == -32602


@pytest.mark.parametrize(
    ("name", "arguments", "needle"),
    [
        ("hc_classify", {"config": CONFIG}, "classifier"),
        ("hc_classify", {"config": CONFIG, "classifier": "rco_concepts"}, "needs 'text'"),
        ("hc_classify", {"config": CONFIG, "classifier": "rco_concepts", "text": "x", "txt": "y"}, "unknown argument"),
        ("hc_search", {"config": CONFIG, "classifier": "rco_concepts", "input": LABELED, "strategy": "no_such_strategy"}, "monte_carlo"),
        ("hc_loop", {"config": CONFIG, "classifier": "rco_concepts", "input": LABELED, "trainer": "svm"}, "prototype"),
        ("hc_collate", {"inputs": []}, "inputs"),
    ],
)
def test_bad_arguments_are_tool_errors_with_example(name: str, arguments: dict, needle: str) -> None:
    result = _call(name, arguments)["result"]
    assert result["isError"] is True
    payload = result["structuredContent"]
    assert needle in payload["error"]
    assert payload["tool"] == name
    assert payload["example_arguments"]


def test_cli_errors_pass_through_as_tool_errors(workdir: Path) -> None:
    result = _call("hc_classify", {"config": "missing.toml", "classifier": "rco_concepts", "text": "x"})["result"]
    assert result["isError"] is True
    assert "missing.toml" in result["structuredContent"]["error"]
    result = _call("hc_search", {"config": CONFIG, "classifier": "nope", "input": LABELED})["result"]
    assert result["isError"] is True
    assert "unknown classifier" in result["structuredContent"]["error"].lower()
    result = _call("hc_collate", {"inputs": ["does-not-exist.json"]})["result"]
    assert result["isError"] is True


def test_registry_names() -> None:
    assert ToolRegistry().names() == TOOL_NAMES


# --- CLI --------------------------------------------------------------------


def test_mcp_help_is_self_describing(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["mcp", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for needle in ("examples:", "defaults:", "when to use:", "precedence:", "output:", "errors:", "hc_status"):
        assert needle in out


def test_mcp_usage_error_is_self_correcting(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["mcp", "--transprot", "stdio"])
    assert exc.value.code == 2
    err = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert err["command"] == "hc mcp"
    assert err["example"] == "hc mcp"
    assert err["help"] == "hc mcp --help"


def test_mcp_cli_serves_stdio_until_eof() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", "mcp"],
        input=json.dumps(_request(1, "tools/list")) + "\n",
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    resp = json.loads(proc.stdout.strip())
    assert [t["name"] for t in resp["result"]["tools"]] == TOOL_NAMES


# --- Dockerfile -------------------------------------------------------------


def _stages(text: str) -> dict[str, str]:
    stages: dict[str, str] = {}
    current = None
    for line in text.splitlines():
        match = re.match(r"\s*FROM\s+(\S+)(?:\s+AS\s+(\S+))?", line, re.IGNORECASE)
        if match:
            current = (match.group(2) or match.group(1)).lower()
            stages[current] = match.group(1)
            continue
        if current is not None:
            stages[current] += "\n" + line
    return stages


def test_dockerfile_has_cpu_and_cuda_targets() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="ascii")
    stages = _stages(text)
    assert "cpu" in stages and "cuda" in stages
    assert stages["cpu"].startswith("base")
    assert stages["base"].startswith("python:3.12-slim")
    assert stages["cuda"].startswith("nvidia/cuda:")
    for name in ("cpu", "cuda"):
        body = stages[name] if name == "cuda" else stages["base"]
        assert 'ENTRYPOINT ["hc"]' in body
        assert "USER hc" in body
        assert "pip install" in body


def test_dockerignore_excludes_caches_state_and_secrets() -> None:
    patterns = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="ascii").splitlines()
        if line.strip() and not line.startswith("#")
    }
    for needed in (".git", "**/__pycache__", ".pytest_cache", "dist", "build", ".venv", "artifacts", "state", ".env", "*.pem", "*.key"):
        assert needed in patterns
    for kept in ("src", "examples", "pyproject.toml", "README.md"):
        assert kept not in patterns


def test_sdist_manifest_includes_docker_files() -> None:
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="ascii")
    assert "include Dockerfile" in manifest
    assert "include .dockerignore" in manifest
