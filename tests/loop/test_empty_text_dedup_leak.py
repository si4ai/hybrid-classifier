"""Regression tests for empty-text dedup/leak keys and Windows-safe judge queue filenames."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.judges.file_queue import FileQueueJudge
from hybrid_classifier.loop.curate import (
    CurateStage,
    LabeledRow,
    SplitLeakError,
    dedupe,
    rows_from_records,
)
from hybrid_classifier.models import Item, JudgeRequest


def _signal_records(prefix: str, n: int, *, text: str = "") -> list[dict]:
    out = []
    for i in range(n):
        label = "layer.api" if i % 2 == 0 else "layer.ui"
        kind = "http_router" if label == "layer.api" else "react_view"
        out.append(
            {
                "id": f"{prefix}-{i}",
                "text": text,
                "labels": [label],
                "metadata": {"path_kind": kind, "score": float(i), "imports": [f"m{i}"]},
            }
        )
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _write_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "hc.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64

[classifiers.demo.features]
type = "dict_signals"
signal_keys = ["path_kind", "score", "imports"]
include_text = false
""",
        encoding="utf-8",
    )
    return cfg


@pytest.mark.parametrize("text", ["", "   ", "\t\n"])
def test_dedupe_keeps_distinct_empty_text_rows(text: str) -> None:
    rows = rows_from_records(_signal_records("t", 8, text=text))
    kept, dropped = dedupe(rows)
    assert len(kept) == 8
    assert dropped == 0


def test_dedupe_still_drops_repeated_empty_text_row_with_same_id() -> None:
    recs = _signal_records("t", 3)
    kept, dropped = dedupe(rows_from_records(recs + [dict(recs[0])]))
    assert len(kept) == 3
    assert dropped == 1


def test_dedupe_empty_text_rows_sharing_signals_but_not_ids_are_kept() -> None:
    recs = _signal_records("t", 3)
    kept, dropped = dedupe(rows_from_records(recs + [dict(recs[0], id="other-id")]))
    assert len(kept) == 4
    assert dropped == 0


def test_dedupe_empty_text_without_metadata_falls_back_to_id() -> None:
    rows = [LabeledRow(item=Item(id=f"r{i}", text=""), labels=("layer.api",)) for i in range(4)]
    kept, dropped = dedupe(rows)
    assert len(kept) == 4
    assert dropped == 0
    again, dropped_again = dedupe(rows + [rows[0]])
    assert len(again) == 4
    assert dropped_again == 1


def test_explicit_heldout_empty_text_is_not_a_false_leak() -> None:
    train = rows_from_records(_signal_records("t", 12))
    heldout = rows_from_records(_signal_records("h", 6))
    split = CurateStage().run("demo", train, heldout)
    assert len(split.train) == 12
    assert len(split.heldout) == 6


def test_explicit_heldout_empty_text_repeated_row_is_a_leak() -> None:
    train_recs = _signal_records("t", 12)
    held_recs = _signal_records("h", 6)
    held_recs[0] = dict(train_recs[3])
    with pytest.raises(SplitLeakError, match="leak"):
        CurateStage().run("demo", rows_from_records(train_recs), rows_from_records(held_recs))


def test_explicit_heldout_empty_text_duplicate_id_is_a_leak() -> None:
    train_recs = _signal_records("t", 12)
    held_recs = _signal_records("h", 6)
    held_recs[1] = dict(held_recs[1], id=train_recs[2]["id"])
    with pytest.raises(SplitLeakError, match="leak"):
        CurateStage().run("demo", rows_from_records(train_recs), rows_from_records(held_recs))


def test_auto_split_empty_text_keeps_heldout_non_empty() -> None:
    rows = rows_from_records(_signal_records("t", 16))
    split = CurateStage(heldout_fraction=0.25, seed=3).run("demo", rows)
    assert split.train and split.heldout
    assert len(split.train) + len(split.heldout) == 16


def test_non_empty_text_behavior_unchanged() -> None:
    a = rows_from_records([{"id": "a", "text": "same words", "labels": ["layer.api"]}])
    b = rows_from_records([{"id": "b", "text": "same words", "labels": ["layer.api"]}])
    with pytest.raises(SplitLeakError):
        CurateStage().run("demo", a + rows_from_records(_signal_records("t", 4, text="x")), b)
    kept, dropped = dedupe(a + b)
    assert len(kept) == 1 and dropped == 1


def _cli_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    cfg = _write_cfg(tmp_path)
    train = tmp_path / "train.jsonl"
    held = tmp_path / "heldout.jsonl"
    _write_jsonl(train, _signal_records("t", 16))
    _write_jsonl(held, _signal_records("h", 8))
    return cfg, train, held


def test_cli_train_include_text_false_empty_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, train, _ = _cli_dataset(tmp_path)
    rc = main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(train), "--json"])
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert json.loads(out.out)["train_items"] == 16


def test_cli_search_include_text_false_empty_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, train, held = _cli_dataset(tmp_path)
    rc = main(
        ["search", "--config", str(cfg), "--classifier", "demo", "--input", str(train),
         "--heldout", str(held), "--trials", "2", "--json"]
    )
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert "leak" not in out.err and "empty" not in out.err


def test_cli_loop_run_include_text_false_empty_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, train, held = _cli_dataset(tmp_path)
    rc = main(
        ["loop", "run", "--config", str(cfg), "--classifier", "demo", "--input", str(train),
         "--heldout", str(held), "--json"]
    )
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert "leak" not in out.err and "empty" not in out.err


def test_cli_loop_run_empty_text_real_leak_still_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, train, held = _cli_dataset(tmp_path)
    leaked = _signal_records("h", 8)
    leaked[0] = dict(_signal_records("t", 16)[5])
    _write_jsonl(held, leaked)
    rc = main(
        ["loop", "run", "--config", str(cfg), "--classifier", "demo", "--input", str(train),
         "--heldout", str(held), "--json"]
    )
    assert rc == 2
    assert "leak" in capsys.readouterr().err


WINDOWS_ILLEGAL = '<>:"/\\|?*'


def test_file_queue_sanitizes_colon_item_ids(tmp_path: Path) -> None:
    judge = FileQueueJudge(tmp_path, poll_timeout_s=0.0)
    item_id = "repo:file:scripts_agent_banner.py"
    req = JudgeRequest(
        classifier="rco_concepts",
        item_id=item_id,
        text="",
        candidate_labels=("a",),
        scores={"a": 0.5},
        profiles=("recall",),
    )
    path = judge._request_path(req.classifier, item_id)
    assert not any(ch in path.name for ch in WINDOWS_ILLEGAL)
    assert path.name.isascii()
    verdict_path = judge._verdict_path(req.classifier, item_id)
    assert not any(ch in verdict_path.name for ch in WINDOWS_ILLEGAL)
    judge._send_one(req)
    written = list((tmp_path / "requests").glob("*.json"))
    assert len(written) == 1
    assert json.loads(written[0].read_text(encoding="utf-8"))["item_id"] == item_id

    verdict_path.write_text(json.dumps({"accepted_labels": ["a"]}), encoding="utf-8")
    result = judge._send_one(req)
    assert len(result.verdicts) == 1
    assert result.verdicts[0].accepted_labels == ("a",)


def test_file_queue_names_stay_distinct_and_plain_ids_unchanged(tmp_path: Path) -> None:
    judge = FileQueueJudge(tmp_path)
    assert judge._request_path("demo", "doc-42").name == "demo__doc-42.json"
    names = {
        judge._request_path("demo", "a:b").name,
        judge._request_path("demo", "a_b").name,
        judge._request_path("demo", "a%3Ab").name,
        judge._request_path("demo", "a?b").name,
    }
    assert len(names) == 4
