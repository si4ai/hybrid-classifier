"""regression tests for the 0.1.6 nits: runless collate copies and empty miner paths."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.telemetry.bundles import RunEnvelope, collate_inputs, write_run_bundle


def _bundle(path: Path, *, run_id: str | None, records: int, env_id: str = "env-workstation") -> Path:
    write_run_bundle(
        path,
        envelope=RunEnvelope(env_id=env_id, run_id=run_id or "placeholder"),
        summary={"bundle_kind": "search_trials"},
        records=[{"record_kind": "note", "n": i} for i in range(records)],
    )
    if run_id is None or run_id == "":
        data = json.loads(path.read_text(encoding="utf-8"))
        if run_id is None:
            data["envelope"].pop("run_id", None)
        else:
            data["envelope"]["run_id"] = ""
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_collate_counts_copies_of_a_runless_bundle_once(tmp_path: Path) -> None:
    norun = _bundle(tmp_path / "norun.json", run_id=None, records=4)
    copy = tmp_path / "norun_copy.json"
    shutil.copyfile(norun, copy)
    merged = collate_inputs([norun, copy])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 4

    # the same content rewritten with different whitespace and key order is still a copy.
    reordered = tmp_path / "norun_reordered.json"
    data = json.loads(norun.read_text(encoding="utf-8"))
    reordered.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    merged = collate_inputs([norun, copy, reordered, tmp_path])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 4


def test_collate_counts_copies_of_an_empty_run_id_bundle_once(tmp_path: Path) -> None:
    empty = _bundle(tmp_path / "empty.json", run_id="", records=3)
    copy = tmp_path / "empty_copy.json"
    shutil.copyfile(empty, copy)
    merged = collate_inputs([empty, copy])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 3


def test_collate_keeps_distinct_runless_bundles(tmp_path: Path) -> None:
    a = _bundle(tmp_path / "a.json", run_id=None, records=4)
    b = _bundle(tmp_path / "b.json", run_id=None, records=2)
    copy = tmp_path / "a_copy.json"
    shutil.copyfile(a, copy)
    merged = collate_inputs([a, b, copy])
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 6


def test_collate_still_dedupes_bundles_with_run_id(tmp_path: Path) -> None:
    a = _bundle(tmp_path / "a.json", run_id="run-a", records=4)
    copy = tmp_path / "a_copy.json"
    shutil.copyfile(a, copy)
    b = _bundle(tmp_path / "b.json", run_id="run-b", records=2)
    merged = collate_inputs([a, copy, b])
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 6


def _cfg(tmp_path: Path, name: str, miner_lines: str) -> Path:
    cfg = tmp_path / f"{name}.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / (name + '-artifacts')).as_posix()}"
state_dir = "{(tmp_path / (name + '-state')).as_posix()}"
max_workers = 2

[classifiers.{name}]
labels = ["ops", "billing"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.{name}.encoder]
type = "hash_projection"
dims = 64

[classifiers.{name}.profiles.recall]
preset = "recall"

[classifiers.{name}.profiles.balanced]
preset = "balanced"

[classifiers.{name}.profiles.precision]
preset = "precision"

[[classifiers.{name}.miners]]
{miner_lines}
""",
        encoding="utf-8",
    )
    return cfg


@pytest.mark.parametrize(
    "miner_lines",
    [
        'type = "escalation_log"',
        'type = "escalation_log"\npath = ""',
        'type = "hard_negative"\npath = "   "',
        'type = "hard_negative"',
    ],
)
def test_validate_config_rejects_miner_without_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], miner_lines: str
) -> None:
    cfg = _cfg(tmp_path, "triage", miner_lines)
    rc = cli_main(["validate-config", "--config", str(cfg), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    err = json.loads(captured.err)
    assert err["valid"] is False
    assert "requires a path" in err["error"]
    assert "most recent call last" not in captured.err


def test_validate_config_accepts_miner_with_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "escalations.jsonl"
    log.write_text("", encoding="utf-8")
    cfg = _cfg(tmp_path, "triage", f'type = "escalation_log"\npath = "{log.as_posix()}"')
    assert cli_main(["validate-config", "--config", str(cfg), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_loop_run_still_rejects_miner_without_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _cfg(tmp_path, "triage", 'type = "escalation_log"\npath = ""')
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"id": "a", "text": "server outage", "labels": ["ops"]}) + "\n", encoding="utf-8")
    rc = cli_main(["loop", "run", "--config", str(cfg), "--classifier", "triage", "--input", str(train), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "requires a path" in captured.err
