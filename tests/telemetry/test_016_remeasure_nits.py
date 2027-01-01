"""regression tests for the 0.1.6 pre-ship remeasure nits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.telemetry.bundles import RunEnvelope, collate_inputs, write_run_bundle


def _bundle(
    path: Path,
    *,
    run_id: str | None,
    records: int = 4,
    env_id: str = "env-workstation",
    keep_null: bool = False,
) -> Path:
    write_run_bundle(
        path,
        envelope=RunEnvelope(
            env_id=env_id, run_id="placeholder", created_at="2026-12-25T00:00:00+00:00"
        ),
        summary={"bundle_kind": "search_trials"},
        records=[{"record_kind": "note", "n": i} for i in range(records)],
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    if run_id is None and not keep_null:
        data["envelope"].pop("run_id", None)
    else:
        data["envelope"]["run_id"] = run_id
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _readme() -> str:
    return (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")


# nit 1: runless spellings and run_id whitespace normalize to one key.


def test_collate_treats_missing_empty_and_whitespace_run_id_as_the_same_runless_bundle(
    tmp_path: Path,
) -> None:
    missing = _bundle(tmp_path / "missing.json", run_id=None)
    empty = _bundle(tmp_path / "empty.json", run_id="")
    spaces = _bundle(tmp_path / "spaces.json", run_id="   ")
    null = _bundle(tmp_path / "null.json", run_id=None, keep_null=True)
    for other in (empty, spaces, null):
        merged = collate_inputs([missing, other])
        assert merged["bundle_count"] == 1, other.name
        assert merged["record_count"] == 4, other.name
    merged = collate_inputs([missing, empty, spaces, null])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 4


def test_collate_matches_run_id_ignoring_surrounding_whitespace(tmp_path: Path) -> None:
    plain = _bundle(tmp_path / "plain.json", run_id="run-1")
    spaced = _bundle(tmp_path / "spaced.json", run_id=" run-1 ")
    merged = collate_inputs([plain, spaced])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 4
    other = _bundle(tmp_path / "other.json", run_id="run-2")
    merged = collate_inputs([plain, spaced, other])
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 8


def test_collate_keeps_distinct_runless_bundles_across_run_id_spellings(tmp_path: Path) -> None:
    a = _bundle(tmp_path / "a.json", run_id=None, records=4)
    b = _bundle(tmp_path / "b.json", run_id="  ", records=2)
    merged = collate_inputs([a, b])
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 6


def test_collate_runless_fingerprint_still_separates_environments(tmp_path: Path) -> None:
    a = _bundle(tmp_path / "a.json", run_id=None, env_id="env-workstation")
    b = _bundle(tmp_path / "b.json", run_id="", env_id="env-cloud")
    merged = collate_inputs([a, b])
    assert merged["bundle_count"] == 2


# nit 2: identical runless content is indistinguishable from a copy; documented behavior.


def test_collate_counts_identical_runless_bundles_written_separately_once(tmp_path: Path) -> None:
    loop = {
        "envelope": {"env_id": "env-workstation", "schema_version": "0.1.1"},
        "summary": {"bundle_kind": "loop_run", "decision": "promote"},
        "records": [{"record_kind": "loop", "decision": "promote"}],
    }
    a = tmp_path / "loop_a.json"
    b = tmp_path / "loop_b.json"
    a.write_text(json.dumps(loop), encoding="utf-8")
    b.write_text(json.dumps(loop), encoding="utf-8")
    merged = collate_inputs([a, b])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 1

    # with a run_id per run, the same identical results stay two runs.
    for path, rid in ((a, "loop-a"), (b, "loop-b")):
        data = json.loads(json.dumps(loop))
        data["envelope"]["run_id"] = rid
        path.write_text(json.dumps(data), encoding="utf-8")
    merged = collate_inputs([a, b])
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 2


def test_collate_help_and_readme_document_runless_content_dedupe(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["collate", "--help", "--json"])
    assert exc.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "identical content also count once" in out
    assert "Give each distinct run a run_id" in out
    readme = " ".join(_readme().split())
    assert "indistinguishable from copies and also count once" in readme
    assert "give each distinct run a `run_id`" in readme


# nit 3: README miners paragraph names the validate-config path check.


def test_readme_miners_paragraph_mentions_validate_config_path_check() -> None:
    readme = _readme()
    start = readme.index("- **Domain miners:**")
    end = readme.index("hc collate` merges bundles", start)
    paragraph = " ".join(readme[start:end].split())
    assert "missing, empty, or whitespace-only path fails `hc validate-config`" in paragraph
    assert "exit 2" in paragraph


# nit 4: clean JSON errors instead of tracebacks.


@pytest.mark.parametrize(
    "envelope",
    [["x"], "x", 5, None],
)
def test_collate_non_object_envelope_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], envelope: object
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"envelope": envelope, "records": [{"a": 1}]}), encoding="utf-8")
    rc = cli_main(["collate", "--input", str(bad), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    err = json.loads(captured.err)
    assert "envelope object" in err["error"]
    assert "most recent call last" not in captured.err


def _pairwise_cfg(tmp_path: Path, labels: str) -> Path:
    cfg = tmp_path / "pairwise.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"
max_workers = 2

[classifiers.dup_check]
task = "pairwise"
labels = {labels}
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.dup_check.encoder]
type = "hash_projection"
dims = 64

[classifiers.dup_check.profiles.recall]
preset = "recall"

[classifiers.dup_check.profiles.balanced]
preset = "balanced"

[classifiers.dup_check.profiles.precision]
preset = "precision"
""",
        encoding="utf-8",
    )
    return cfg


@pytest.mark.parametrize("command", ["train", "eval", "predict", "classify", "list"])
def test_bad_pairwise_config_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    cfg = _pairwise_cfg(tmp_path, '["similar", "dup"]')
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        json.dumps({"id": "p1", "left": "auth token expired", "right": "token expired", "labels": ["similar"]})
        + "\n",
        encoding="utf-8",
    )
    argv = [command, "--config", str(cfg)]
    if command != "list":
        argv += ["--classifier", "dup_check"]
    if command in ("train", "eval"):
        argv += ["--input", str(pairs)]
    if command in ("predict", "classify"):
        argv += ["--left", "auth token expired", "--right", "token expired", "--no-judge"]
    rc = cli_main(argv)
    captured = capsys.readouterr()
    assert rc == 2
    err = json.loads(captured.err)
    assert "exactly one positive label" in err["error"]
    assert "most recent call last" not in captured.err


def test_unknown_classifier_exits_2_with_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _pairwise_cfg(tmp_path, '["similar"]')
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text(
        json.dumps({"id": "p1", "left": "a", "right": "b", "labels": ["similar"]}) + "\n",
        encoding="utf-8",
    )
    rc = cli_main(["train", "--config", str(cfg), "--classifier", "nope", "--input", str(pairs), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    err = json.loads(captured.err)
    assert err["error"] == "unknown classifier 'nope'"
    assert "dup_check" in err["valid_options"]
    assert "most recent call last" not in captured.err
