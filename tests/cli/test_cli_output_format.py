"""CLI output format: compact markdown by default for agent commands, compact JSON on request."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from hybrid_classifier.cli.main import build_parser, main
from hybrid_classifier.cli.output import (
    explicit_formats,
    render_markdown,
    resolve_output_format,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples"

AGENT_COMMANDS = (
    "validate-config",
    "list",
    "train",
    "classify",
    "predict",
    "eval",
    "monitor",
    "loop run",
    "loop rollback",
    "budget status",
    "search",
    "augment",
    "collate",
)


@pytest.fixture()
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copy(EXAMPLES / "hybrid-classifier.toml", tmp_path / "hc.toml")
    shutil.copy(EXAMPLES / "rco_concepts.labeled.jsonl", tmp_path / "rows.jsonl")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _cfg() -> list[str]:
    return ["--config", "hc.toml", "--classifier", "rco_concepts"]


def _argv(command: str) -> list[str]:
    if command == "validate-config":
        return ["validate-config", "--config", "hc.toml"]
    if command == "list":
        return ["list", "--config", "hc.toml"]
    if command == "monitor":
        return ["monitor", "--no-gpu"]
    if command == "collate":
        return ["collate", "--input", "loop.json"]
    if command == "loop rollback":
        return ["loop", "rollback", *_cfg()]
    if command == "budget status":
        return ["budget", "status", *_cfg()]
    if command == "augment":
        return ["augment", *_cfg(), "--confusion-pair", "layer.ui:layer.api", "--dry-run"]
    if command in ("predict", "classify"):
        return [command, *_cfg(), "--text", "http api route", "--no-judge"]
    if command == "search":
        return ["search", *_cfg(), "--input", "rows.jsonl", "--trials", "2"]
    return [*command.split(), *_cfg(), "--input", "rows.jsonl"]


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _prepare(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", *_cfg(), "--input", "rows.jsonl", "--json"]) == 0
    capsys.readouterr()
    assert main(["loop", "run", *_cfg(), "--input", "rows.jsonl", "--json"]) == 0
    (work / "loop.json").write_text(capsys.readouterr().out, encoding="utf-8")
    capsys.readouterr()


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("command", AGENT_COMMANDS)
def test_agent_commands_default_to_markdown_and_json_on_request(
    command: str, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(work, capsys)
    argv = _argv(command)

    def call(extra_before: list[str], extra_after: list[str]) -> tuple[int, str, str]:
        if command == "loop rollback":
            # each rollback consumes the previous version; promote again first.
            assert main(["train", *_cfg(), "--input", "rows.jsonl", "--json"]) == 0
            capsys.readouterr()
        return _run([*extra_before, *argv, *extra_after], capsys)

    code, default_out, _ = call([], [])
    assert code in (0, 2), (command, default_out)
    assert default_out.strip(), command
    assert not _is_json(default_out), (command, default_out)
    assert default_out.lstrip().startswith(("-", "|", "#")), (command, default_out)

    _, md_out, _ = call([], ["--md"])
    assert md_out.strip() and not _is_json(md_out)
    assert md_out.lstrip().startswith(("-", "|", "#"))

    _, json_out, _ = call([], ["--json"])
    payload = json.loads(json_out)
    assert json_out.count("\n") == 1, (command, json_out)
    assert json_out == json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"

    for flag in (["--format", "json"], ["--format=json"]):
        _, out, _ = call([], flag)
        assert isinstance(json.loads(out), (dict, list)), (command, flag)
    for flag in (["--format", "md"], ["--format", "markdown"], ["--format=markdown"]):
        _, out, _ = call([], flag)
        assert not _is_json(out) and out.lstrip().startswith(("-", "|", "#")), (command, flag)

    # flags before the subcommand
    _, before_json, _ = call(["--json"], [])
    assert isinstance(json.loads(before_json), (dict, list))
    _, before_md, _ = call(["--format", "md"], [])
    assert not _is_json(before_md)


@pytest.mark.parametrize("command", ["loop run", "loop rollback", "budget status"])
def test_format_flags_between_group_and_subcommand(
    command: str, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(work, capsys)
    group, sub, *rest = _argv(command)
    _, out, _ = _run([group, "--json", sub, *rest], capsys)
    json.loads(out)
    _, md, _ = _run([group, "--md", sub, *rest], capsys)
    assert not _is_json(md)


def test_markdown_keeps_every_json_key_and_value(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _prepare(work, capsys)
    _, md, _ = _run(["predict", *_cfg(), "--text", "http api route", "--no-judge"], capsys)
    _, js, _ = _run(["predict", *_cfg(), "--text", "http api route", "--no-judge", "--json"], capsys)
    row = json.loads(js)[0]
    for key in ("classifier", "item_id", "artifact_version"):
        assert key in md
        assert str(row[key]) in md
    for label, score in row["scores"].items():
        assert f"scores.{label}" in md
        assert str(score) in md
    for label in row["by_profile"]["recall"]["accepted_labels"]:
        assert label in md
    _, md_many, _ = _run(["predict", *_cfg(), "--input", "rows.jsonl", "--no-judge"], capsys)
    _, js_many, _ = _run(["predict", *_cfg(), "--input", "rows.jsonl", "--no-judge", "--json"], capsys)
    assert len(md_many) < len(js_many)


def test_conflicting_format_flags_exit_2_with_json_error(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(["--md", "list", "--config", "hc.toml", "--json"], capsys)
    assert code == 2
    assert out == ""
    payload = json.loads(err.strip().splitlines()[-1])
    assert "conflicting output format flags" in payload["error"]
    code, _, err = _run(["list", "--config", "hc.toml", "--format", "md", "--format", "json"], capsys)
    assert code == 2
    assert "conflicting output format flags" in err


def test_invalid_format_choice_is_a_usage_error(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["list", "--config", "hc.toml", "--format", "yaml"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    payload = json.loads(err.strip().splitlines()[-1])
    assert "yaml" in payload["error"]


def test_errors_stay_json_on_stderr_in_markdown_mode(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(["list", "--config", "missing.toml"], capsys)
    assert code == 2
    assert out == ""
    assert "error" in json.loads(err.strip().splitlines()[-1])


def test_collate_output_file_follows_format(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _prepare(work, capsys)
    assert main(["collate", "--input", "loop.json", "--output", "merged.md"]) == 0
    assert (work / "merged.md").read_text(encoding="utf-8").startswith("# collate report")
    code, summary, _ = _run(["collate", "--input", "loop.json", "--output", "merged2.md"], capsys)
    assert code == 0 and summary.startswith("- ")
    assert main(["collate", "--input", "loop.json", "--output", "merged.json", "--json"]) == 0
    capsys.readouterr()
    written = (work / "merged.json").read_text(encoding="utf-8")
    assert json.loads(written)["bundle_count"] == 1
    assert written.count("\n") == 1
    code, summary, _ = _run(["collate", "--input", "loop.json", "--output", "merged3.json", "--json"], capsys)
    assert json.loads(summary)["format"] == "json"
    code, summary, _ = _run(["collate", "--input", "loop.json", "--format", "markdown"], capsys)
    assert summary.startswith("# collate report")


def test_serve_defaults_to_json_and_accepts_markdown() -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "--config", "hc.toml"])
    assert args.default_output_format == "json"
    args = parser.parse_args(["list", "--config", "hc.toml"])
    assert getattr(args, "default_output_format", "md") == "md"


def test_mcp_parser_takes_no_format_flags() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["mcp", "--json"])


def test_mcp_tools_keep_json_contract(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from hybrid_classifier.mcp.tools import ToolRegistry

    _prepare(work, capsys)
    registry = ToolRegistry()
    result = registry.call(
        "hc_classify",
        {"config": "hc.toml", "classifier": "rco_concepts", "text": "http api route", "no_judge": True},
    )
    assert result["isError"] is False
    rows = json.loads(result["content"][0]["text"])
    assert rows[0]["classifier"] == "rco_concepts"
    status = registry.call("hc_status", {"config": "hc.toml", "probe_gpu": False})
    assert status["isError"] is False
    payload = status["structuredContent"]
    assert isinstance(payload["classifiers"], list)
    assert isinstance(payload["resources"], dict)
    collated = registry.call("hc_collate", {"inputs": ["loop.json"]})
    assert collated["isError"] is False
    assert json.loads(collated["content"][0]["text"])["bundle_count"] == 1


def test_help_documents_format_flags(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["--help"], ["list", "--help"], ["loop", "run", "--help"], ["collate", "--help"], ["serve", "--help"]):
        with pytest.raises(SystemExit):
            main(argv)
        text = capsys.readouterr().out
        assert "--format" in text and "markdown" in text, argv
        assert "--md" in text and "--json" in text, argv


def test_render_markdown_shapes() -> None:
    assert render_markdown({"b": 1, "a": [1, 2], "c": None, "d": True}) == "- a: 1, 2\n- b: 1\n- c: null\n- d: true\n"
    assert render_markdown([]) == "- none\n"
    table = render_markdown([{"x": "a|b", "y": {"z": 1}}])
    assert table.splitlines()[0] == "| x | y.z |"
    assert "a\\|b" in table
    nested = render_markdown([{"x": [{"y": 1}]}])
    assert "# item 1" in nested
    records = render_markdown({"p1": {"f1": 0.5}, "p2": {"f1": 0.7}})
    assert records.splitlines()[0] == "| key | f1 |"


def test_explicit_formats_scan() -> None:
    assert explicit_formats(["--md", "list"]) == ["md"]
    assert explicit_formats(["list", "--format=markdown"]) == ["md"]
    assert explicit_formats(["list", "--", "--json"]) == []
    ns = build_parser().parse_args(["monitor"])
    assert resolve_output_format(ns, ["monitor"]) == "md"
