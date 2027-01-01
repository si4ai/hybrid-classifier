"""regression tests for the 0.1.6 CLI error-handling bugs from the re-remeasure."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main as cli_main


def _label_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "triage.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"
max_workers = 2

[classifiers.triage]
labels = ["ops", "billing"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.triage.encoder]
type = "hash_projection"
dims = 64

[classifiers.triage.profiles.recall]
preset = "recall"

[classifiers.triage.profiles.balanced]
preset = "balanced"

[classifiers.triage.profiles.precision]
preset = "precision"
""",
        encoding="utf-8",
    )
    return cfg


def _rows(path: Path) -> Path:
    path.write_text(
        "".join(
            json.dumps({"id": f"r{i}", "text": text, "labels": [label]}) + "\n"
            for i, (text, label) in enumerate(
                [
                    ("server outage in region", "ops"),
                    ("invoice charge is wrong", "billing"),
                    ("disk failure on node", "ops"),
                    ("refund for duplicate charge", "billing"),
                ]
            )
        ),
        encoding="utf-8",
    )
    return path


def _assert_json_error(rc: int, captured: pytest.CaptureFixture[str], needle: str) -> dict:
    assert rc == 2
    assert "most recent call last" not in captured.err
    err = json.loads(captured.err)
    assert needle in err["error"]
    return err


# bug 1: unknown classifier on loop run / loop rollback ("Unknown classifier", capital U)


@pytest.mark.parametrize("command", ["run", "rollback"])
def test_loop_unknown_classifier_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    cfg = _label_cfg(tmp_path)
    argv = ["loop", command, "--config", str(cfg), "--classifier", "nope"]
    if command == "run":
        argv += ["--input", str(_rows(tmp_path / "train.jsonl"))]
    rc = cli_main(argv)
    err = _assert_json_error(rc, capsys.readouterr(), "nope")
    assert err["error"].casefold().startswith("unknown classifier")


# bug 2: .jsonl audit line whose envelope is not a JSON object


@pytest.mark.parametrize("envelope", [["x"], "x", 5, None])
def test_collate_jsonl_non_object_envelope_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], envelope: object
) -> None:
    audit = tmp_path / "audit.jsonl"
    audit.write_text(
        json.dumps({"envelope": {"env_id": "e"}, "record_kind": "note"})
        + "\n"
        + json.dumps({"envelope": envelope, "records": []})
        + "\n",
        encoding="utf-8",
    )
    rc = cli_main(["collate", "--input", str(audit), "--json"])
    err = _assert_json_error(rc, capsys.readouterr(), "envelope must be a JSON object")
    assert ":2:" in err["error"]


def test_collate_jsonl_object_envelope_still_collates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audit = tmp_path / "audit.jsonl"
    audit.write_text(
        json.dumps({"envelope": {"env_id": "env-a"}, "record_kind": "note"}) + "\n",
        encoding="utf-8",
    )
    assert cli_main(["collate", "--input", str(audit), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["record_count"] == 1


def test_collate_jsonl_malformed_line_still_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audit = tmp_path / "audit.jsonl"
    audit.write_text('{"env_id": "e"}\n{not json\n', encoding="utf-8")
    rc = cli_main(["collate", "--input", str(audit), "--json"])
    _assert_json_error(rc, capsys.readouterr(), "corrupt JSONL line")


# bug 3: missing input file, missing config, unknown profile


@pytest.mark.parametrize("command", ["train", "eval", "loop"])
def test_missing_input_file_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    cfg = _label_cfg(tmp_path)
    if command == "loop":
        argv = ["loop", "run", "--config", str(cfg), "--classifier", "triage"]
    else:
        argv = [command, "--config", str(cfg), "--classifier", "triage"]
    argv += ["--input", str(tmp_path / "nope.jsonl")]
    rc = cli_main(argv)
    _assert_json_error(rc, capsys.readouterr(), "nope.jsonl")


@pytest.mark.parametrize(
    "argv_tail",
    [
        ["list"],
        ["validate-config"],
        ["train", "--classifier", "triage", "--input", "x.jsonl"],
        ["loop", "run", "--classifier", "triage", "--input", "x.jsonl"],
    ],
)
def test_missing_config_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv_tail: list[str]
) -> None:
    missing = tmp_path / "does-not-exist.toml"
    rc = cli_main([*argv_tail, "--config", str(missing)])
    _assert_json_error(rc, capsys.readouterr(), "does-not-exist.toml")


@pytest.mark.parametrize("command", ["classify", "predict", "eval"])
def test_unknown_profile_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    cfg = _label_cfg(tmp_path)
    rows = _rows(tmp_path / "rows.jsonl")
    argv = [command, "--config", str(cfg), "--classifier", "triage", "--profile", "nope"]
    if command == "eval":
        argv += ["--input", str(rows)]
    else:
        argv += ["--text", "server outage", "--no-judge"]
    rc = cli_main(argv)
    err = _assert_json_error(rc, capsys.readouterr(), "profile 'nope'")
    assert err["error"].casefold().startswith("unknown profile")


def test_collate_missing_input_still_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["collate", "--input", str(tmp_path / "absent.json"), "--json"])
    _assert_json_error(rc, capsys.readouterr(), "collate input not found")
