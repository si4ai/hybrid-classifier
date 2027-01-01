"""regression tests for the 0.2.0 remeasure error-message nits.

covers a list-valued classifiers.<name>.profiles in hc validate-config, corrupt
JSONL lines read by the shared CLI JSONL loaders (hc train --input and
siblings), and the example command in hc collate corrupt-line errors.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import _load_jsonl_items, _load_jsonl_targets
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config

REPO = Path(__file__).resolve().parents[2]
EXAMPLE_CONFIG = REPO / "examples" / "hybrid-classifier.toml"

PROFILES_LIST_CONFIG = """
[runtime]
artifact_dir = "a"
state_dir = "s"
[classifiers.demo]
labels = ["a", "b"]
profiles = ["balanced"]
[classifiers.demo.encoder]
type = "hash_projection"
dims = 32
[classifiers.demo.head]
type = "linear_logistic"
"""

BAD_JSONL = '{"id":"1","text":"hi","labels":["a"]}\nnot-json\n'


def _err(capsys: pytest.CaptureFixture[str]) -> dict:
    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == 1, captured.err
    return json.loads(lines[0])


# nit 1: profiles = ["balanced"] names classifiers.<name>.profiles and the table shape.


def test_profiles_list_names_key_and_table_shape(tmp_path: Path) -> None:
    cfg = tmp_path / "bad_profiles_list.toml"
    cfg.write_text(PROFILES_LIST_CONFIG, encoding="utf-8")
    with pytest.raises(ValueError) as info:
        load_config(cfg)
    message = str(info.value)
    assert "classifiers.demo.profiles" in message
    assert "TOML table" in message
    assert "not a list" in message
    assert "[classifiers.demo.profiles.<profile>]" in message
    assert "dictionary update sequence" not in message


def test_profiles_list_validate_config_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "bad_profiles_list.toml"
    cfg.write_text(PROFILES_LIST_CONFIG, encoding="utf-8")
    rc = cli_main(["validate-config", "--config", str(cfg), "--json"])
    assert rc == 2
    err = _err(capsys)
    assert err["valid"] is False
    assert "classifiers.demo.profiles" in err["error"]
    assert "[classifiers.demo.profiles.<profile>]" in err["error"]
    assert str(err["example"]).startswith("hc validate-config --config")


def test_profiles_table_still_loads(tmp_path: Path) -> None:
    cfg = tmp_path / "ok.toml"
    cfg.write_text(
        PROFILES_LIST_CONFIG.replace('profiles = ["balanced"]', "")
        + '\n[classifiers.demo.profiles.balanced]\npreset = "balanced"\n',
        encoding="utf-8",
    )
    loaded = load_config(cfg)
    assert "balanced" in loaded.classifiers["demo"].profiles


# nit 2: corrupt JSONL names the file path and the 1-based line number.


def test_load_jsonl_items_corrupt_line_names_path_and_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad_jsonl.jsonl"
    bad.write_text(BAD_JSONL, encoding="utf-8")
    with pytest.raises(ValueError) as info:
        _load_jsonl_items(bad)
    message = str(info.value)
    assert str(bad) in message
    assert "line 2" in message
    assert "(column 1)" in message


def test_load_jsonl_targets_corrupt_line_names_path_and_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad_targets.jsonl"
    bad.write_text('{"id":"1","text":"hi","target":1.0}\n{"id": "2",\n', encoding="utf-8")
    with pytest.raises(ValueError) as info:
        _load_jsonl_targets(bad, "target")
    message = str(info.value)
    assert str(bad) in message
    assert "line 2" in message


def test_train_corrupt_jsonl_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad_jsonl.jsonl"
    bad.write_text(BAD_JSONL, encoding="utf-8")
    rc = cli_main(
        [
            "train",
            "--config",
            str(EXAMPLE_CONFIG),
            "--classifier",
            "rco_concepts",
            "--input",
            str(bad), "--json"]
    )
    assert rc == 2
    err = _err(capsys)
    assert str(bad) in err["error"]
    assert "line 2" in err["error"]
    assert "(column 1)" in err["error"]
    assert "invalid JSONL in" in err["error"]
    assert str(err["example"]).startswith("hc train ")


def test_eval_corrupt_jsonl_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad_jsonl.jsonl"
    bad.write_text('\n' + BAD_JSONL, encoding="utf-8")
    rc = cli_main(
        [
            "eval",
            "--config",
            str(EXAMPLE_CONFIG),
            "--classifier",
            "rco_concepts",
            "--input",
            str(bad), "--json"]
    )
    assert rc == 2
    err = _err(capsys)
    assert str(bad) in err["error"]
    assert "line 3" in err["error"]


# nit 3: hc collate corrupt-line errors keep an hc collate example.


def test_collate_non_object_line_example_is_collate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "audit.jsonl"
    bad.write_text('{"a":1}\n[1,2]\n', encoding="utf-8")
    rc = cli_main(["collate", "--input", str(bad), "--json"])
    assert rc == 2
    err = _err(capsys)
    assert "expected JSON object per line" in err["error"]
    assert str(err["example"]).startswith("hc collate ")
    assert err["help"] == "hc collate --help"


def test_collate_corrupt_line_path_with_toml_keeps_collate_example(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.toml.jsonl"
    bad.write_text("not-json\n", encoding="utf-8")
    rc = cli_main(["collate", "--input", str(bad), "--json"])
    assert rc == 2
    err = _err(capsys)
    assert str(err["example"]).startswith("hc collate ")
    assert err["help"] == "hc collate --help"


def test_bad_toml_still_points_at_validate_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("x = [\n", encoding="utf-8")
    rc = cli_main(["list", "--config", str(bad), "--json"])
    assert rc == 2
    err = _err(capsys)
    assert str(err["example"]).startswith("hc validate-config --config")
