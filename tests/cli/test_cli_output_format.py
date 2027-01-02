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
    "train",
    "train-validate",
    "train-eval",
    "classify",
    "predict",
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
    if command == "train-validate":
        return ["train", "--validate-only", "--config", "hc.toml"]
    if command == "train-eval":
        return ["train", "--eval-only", *_cfg(), "--input", "rows.jsonl"]
    if command in ("predict", "classify"):
        return [command, *_cfg(), "--text", "http api route", "--no-judge"]
    return ["train", *_cfg(), "--input", "rows.jsonl"]


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _prepare(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", *_cfg(), "--input", "rows.jsonl", "--json"]) == 0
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

    code, default_out, _ = _run(argv, capsys)
    assert code == 0, (command, default_out)
    assert default_out.strip(), command
    assert not _is_json(default_out), (command, default_out)
    assert default_out.lstrip().startswith(("-", "|", "#")), (command, default_out)

    _, md_out, _ = _run([*argv, "--md"], capsys)
    assert md_out.strip() and not _is_json(md_out)
    assert md_out.lstrip().startswith(("-", "|", "#"))

    _, json_out, _ = _run([*argv, "--json"], capsys)
    payload = json.loads(json_out)
    assert json_out.count("\n") == 1, (command, json_out)
    assert json_out == json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"

    for flag in (["--format", "json"], ["--format=json"]):
        _, out, _ = _run([*argv, *flag], capsys)
        assert isinstance(json.loads(out), (dict, list)), (command, flag)
    for flag in (["--format", "md"], ["--format", "markdown"], ["--format=markdown"]):
        _, out, _ = _run([*argv, *flag], capsys)
        assert not _is_json(out) and out.lstrip().startswith(("-", "|", "#")), (command, flag)

    _, before_json, _ = _run(["--json", *argv], capsys)
    assert isinstance(json.loads(before_json), (dict, list))
    _, before_md, _ = _run(["--format", "md", *argv], capsys)
    assert not _is_json(before_md)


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
    code, out, err = _run(["--md", "train", "--validate-only", "--config", "hc.toml", "--json"], capsys)
    assert code == 2
    assert out == ""
    payload = json.loads(err.strip().splitlines()[-1])
    assert "conflicting output format flags" in payload["error"]
    code, _, err = _run(["train", "--validate-only", "--config", "hc.toml", "--format", "md", "--format", "json"], capsys)
    assert code == 2
    assert "conflicting output format flags" in err


def test_invalid_format_choice_is_a_usage_error(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["train", "--validate-only", "--config", "hc.toml", "--format", "yaml"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    payload = json.loads(err.strip().splitlines()[-1])
    assert "yaml" in payload["error"]


def test_errors_stay_json_on_stderr_in_markdown_mode(work: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run(["train", "--validate-only", "--config", "missing.toml"], capsys)
    assert code == 2
    assert out == ""
    assert "error" in json.loads(err.strip().splitlines()[-1])


def test_serve_defaults_to_json_and_accepts_markdown() -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "--config", "hc.toml"])
    assert args.default_output_format == "json"
    args = parser.parse_args(["train", "--validate-only", "--config", "hc.toml"])
    assert getattr(args, "default_output_format", "md") == "md"


def test_mcp_parser_takes_no_format_flags() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["mcp", "--json"])


def test_help_documents_format_flags(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["--help"], ["train", "--help"], ["predict", "--help"], ["export", "--help"], ["serve", "--help"]):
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
    assert explicit_formats(["--md", "train"]) == ["md"]
    assert explicit_formats(["train", "--format=markdown"]) == ["md"]
    assert explicit_formats(["train", "--", "--json"]) == []
    ns = build_parser().parse_args(["train", "--validate-only", "--config", "hc.toml"])
    assert resolve_output_format(ns, ["train", "--validate-only", "--config", "hc.toml"]) == "md"
