"""regression tests for self-describing hc --help and self-correcting CLI errors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import build_parser, main as cli_main
from hybrid_classifier.cli.usage import GUIDES

COMMANDS = [
    [],
    ["validate-config"],
    ["list"],
    ["train"],
    ["classify"],
    ["predict"],
    ["eval"],
    ["monitor"],
    ["serve"],
    ["loop"],
    ["loop", "run"],
    ["loop", "rollback"],
    ["loop", "derivatives"],
    ["loop", "gate"],
    ["loop", "profiles"],
    ["budget"],
    ["budget", "status"],
    ["collate"],
    ["wave-verify"],
    ["search"],
    ["augment"],
    ["export-onnx"],
    ["export"],
    ["bundle", "verify"],
    ["bundle", "parity"],
    ["bundle", "score"],
    ["bundle", "gate"],
    ["bundle", "serve"],
    ["bundle", "service-template"],
    ["telemetry"],
    ["telemetry", "eval"],
    ["mcp"],
]


def _help(capsys: pytest.CaptureFixture[str], command: list[str]) -> str:
    with pytest.raises(SystemExit) as exc:
        cli_main([*command, "--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("command", COMMANDS)
def test_every_help_has_examples_defaults_and_precedence(
    capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    out = _help(capsys, command)
    assert "\nexamples:\n" in out
    assert "\ndefaults:\n" in out
    assert "precedence:" in out
    prog = " ".join(["hc", *command])
    assert prog in GUIDES
    for example in GUIDES[prog].examples:
        assert example in out


def test_every_registered_command_has_a_guide() -> None:
    parser = build_parser()
    names = set()
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict):
            names.update(choices)
    assert names == {c[0] for c in COMMANDS if len(c) >= 1}


def test_predict_help_documents_threshold_precedence(capsys: pytest.CaptureFixture[str]) -> None:
    out = " ".join(_help(capsys, ["predict"]).split())
    assert "--threshold-low/--threshold-high override the .toml band" in out


def _err(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    captured = capsys.readouterr()
    return json.loads(captured.err.strip().splitlines()[-1])


def test_missing_required_arguments_list_them(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["train", "--config", "examples/hybrid-classifier.toml", "--json"])
    assert exc.value.code == 2
    err = _err(capsys)
    assert err["missing"] == ["--classifier", "--input"]
    assert str(err["example"]).startswith("hc train --config")
    assert err["help"] == "hc train --help"


def test_unknown_command_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["bogus"])
    assert exc.value.code == 2
    err = _err(capsys)
    assert "search" in err["valid_options"]
    assert "serve" in err["valid_options"]


def test_invalid_choice_lists_choices(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["search", "--strategy", "nope", "--json"])
    assert exc.value.code == 2
    err = _err(capsys)
    assert err["valid_options"] == [
        "monte_carlo",
        "halving",
        "grid",
        "hyperband",
        "bayesian",
        "evolutionary",
        "bandit",
        "local_search",
    ]
    assert err["argument"] == "--strategy"


def test_unrecognized_subcommand_option_suggests_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(
            [
                "train",
                "--config",
                "examples/hybrid-classifier.toml",
                "--classifier",
                "rco_concepts",
                "--input",
                "x.jsonl",
                "--clasifier",
                "x", "--json"]
        )
    assert exc.value.code == 2
    err = _err(capsys)
    assert err["command"] == "hc train"
    assert "--classifier" in err["valid_options"]
    assert err["did_you_mean"] == {"--clasifier": "--classifier"}


def test_missing_loop_subcommand_lists_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["loop", "--json"])
    assert exc.value.code == 2
    assert _err(capsys)["valid_options"] == ["run", "rollback", "derivatives", "gate", "profiles"]


def test_unknown_classifier_lists_configured_names(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        ["predict", "--config", "examples/hybrid-classifier.toml", "--classifier", "rco_concept", "--text", "hi", "--json"]
    )
    assert rc == 2
    err = _err(capsys)
    assert err["error"] == "unknown classifier 'rco_concept'"
    assert err["valid_options"] == ["mill_wake", "rco_concepts"]
    assert "--classifier rco_concepts" in str(err["example"])


def test_unknown_profile_lists_profiles(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "predict",
            "--config",
            "examples/hybrid-classifier.toml",
            "--classifier",
            "rco_concepts",
            "--profile",
            "nope",
            "--text",
            "hi", "--json"]
    )
    assert rc == 2
    err = _err(capsys)
    assert err["valid_options"] == ["balanced", "precision", "recall"]


def test_missing_input_source_is_json_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["predict", "--config", "examples/hybrid-classifier.toml", "--classifier", "rco_concepts", "--json"])
    assert rc == 2
    err = _err(capsys)
    assert err["valid_options"] == ["--text", "--left and --right", "--input"]


def test_missing_config_file_names_example(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["predict", "--config", "missing.toml", "--classifier", "a", "--text", "b", "--json"])
    assert rc == 2
    err = _err(capsys)
    assert err["kind"] == "missing_file"
    assert err["missing_path"] == "missing.toml"
    assert "examples/hybrid-classifier.toml" in str(err["hint"])


def test_bad_toml_points_at_validate_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("x = [\n", encoding="utf-8")
    rc = cli_main(["list", "--config", str(bad), "--json"])
    assert rc == 2
    err = _err(capsys)
    assert err["kind"] == "config"
    assert str(err["example"]).startswith("hc validate-config --config")


def test_serve_port_out_of_range_is_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["serve", "--config", "examples/hybrid-classifier.toml", "--port", "99999"])
    assert rc == 2
    err = _err(capsys)
    assert err["kind"] == "bind"
    assert "--port 0" in str(err["example"])


def test_search_unknown_classifier_is_enriched(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "search",
            "--config",
            "examples/hybrid-classifier.toml",
            "--classifier",
            "nope",
            "--input",
            "examples/rco_concepts.labeled.jsonl", "--json"]
    )
    assert rc == 2
    err = _err(capsys)
    assert err["valid_options"] == ["mill_wake", "rco_concepts"]


def test_error_output_is_ascii(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli_main(["bogus"])
    capsys.readouterr().err.encode("ascii")
    _help(capsys, ["serve"]).encode("ascii")
