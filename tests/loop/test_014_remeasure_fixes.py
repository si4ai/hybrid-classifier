"""0.1.4 pre-ship remeasure fixes: binary daemon wire parity, multiclass loop gate and rollback,
unsupported loop CLI errors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config import load_config, load_config_dict
from hybrid_classifier.daemon import build_server
from hybrid_classifier.daemon.server import DaemonRunner
from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.loop.pipeline import build_loop
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.models import Item
from hybrid_classifier.runtime import ClassifierCatalog

from tests.tasks import test_task_anomaly as anomaly_t
from tests.tasks import test_task_binary as binary_t
from tests.tasks import test_task_cascade as cascade_t
from tests.tasks import test_task_multiclass as multiclass_t


def _out(capsys) -> tuple[str, str]:
    captured = capsys.readouterr()
    return captured.out, captured.err


def test_binary_daemon_url_cli_output_matches_local(tmp_path: Path, capsys) -> None:
    cfg, train, _ = binary_t._write_cli_files(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "spam", "--input", str(train), "--calibrate-bands", "--json"]) == 0
    _out(capsys)
    text = json.loads(train.read_text(encoding="utf-8").splitlines()[0])["text"]
    base = ["--config", str(cfg), "--classifier", "spam", "--text", text,
            "--profile", "recall", "--profile", "balanced", "--profile", "precision", "--no-judge"]
    assert main(["predict", *base, "--json"]) == 0
    local = json.loads(_out(capsys)[0])
    assert local[0]["task"] == "binary"
    assert local[0]["positive_label"] == "spam"
    assert "positive_score" in local[0]

    catalog = ClassifierCatalog(load_config(cfg))
    runner = DaemonRunner(build_server(catalog, host="127.0.0.1", port=0)).start()
    try:
        for command in ("predict", "classify"):
            assert main([command, *base, "--daemon-url", runner.url, "--json"]) == 0
            remote = json.loads(_out(capsys)[0])
            assert remote == local
            assert remote[0]["task"] == "binary"
            assert remote[0]["positive_label"] == "spam"
            assert remote[0]["positive_score"] == local[0]["positive_score"]
    finally:
        runner.stop()


def _labeled(rows, labels=None, *, prefix: str = "") -> list[LabeledRow]:
    out = []
    for idx, (item, gold) in enumerate(rows):
        lab = tuple(labels[idx]) if labels is not None else tuple(gold)
        out.append(LabeledRow(item=item, labels=lab, group=prefix + str(item.metadata.get("group", ""))))
    return out


def test_multiclass_loop_gate_rejects_regressed_candidate_and_rolls_back(tmp_path: Path) -> None:
    catalog = ClassifierCatalog(load_config_dict(multiclass_t._config_dict(tmp_path)))
    loop = build_loop(catalog, "triage")
    rows = multiclass_t._rows(150, 2)
    held_rows = multiclass_t._rows(45, 9)
    held_rows = [
        (Item(id="held-" + it.id, text=it.text + " heldoutmarker", metadata=it.metadata), g)
        for it, g in held_rows
    ]
    held = _labeled(held_rows, prefix="held-")
    classes = multiclass_t.CLASSES

    first = loop.run(_labeled(rows), held).to_dict()
    assert first["task"] == "multiclass"
    assert first["decision"] == "promote"
    assert first["incumbent_version"] is None
    assert first["current_version"] == first["candidate_version"]
    assert 0 < first["split"]["heldout_items"] <= len(held)
    assert first["gate"]["metric"] == "macro_f1"
    assert "protocol_violations" in first
    v1 = first["current_version"]

    rotated = [(classes[(classes.index(g[0]) + 1) % len(classes)],) for _, g in rows]
    second = loop.run(_labeled(rows, rotated), held).to_dict()
    assert second["decision"] == "reject"
    assert second["gate"]["promote"] is False
    assert second["incumbent_version"] == v1
    assert second["current_version"] == v1
    assert second["candidate_version"] != v1

    third = loop.run(_labeled(rows), held).to_dict()
    assert third["decision"] == "promote"
    assert third["current_version"] == third["candidate_version"] != v1

    store = catalog.load("triage").artifacts
    promotions = PromotionStore(store)
    assert second["candidate_version"] not in promotions.promoted_versions()
    assert loop.rollback() == v1
    assert store.current_version() == v1
    with pytest.raises(ValueError, match="never promoted"):
        loop.rollback(second["candidate_version"])
    assert store.current_version() == v1


def test_multiclass_loop_cli_reports_gate_and_rollback(tmp_path: Path, capsys) -> None:
    cfg, train, held = multiclass_t._write_files(tmp_path)
    run = ["loop", "run", "--config", str(cfg), "--classifier", "triage", "--input", str(train), "--json"]
    assert main(run) == 0
    first = json.loads(_out(capsys)[0])
    for key in ("decision", "candidate_version", "incumbent_version", "current_version", "gate", "split", "protocol_violations"):
        assert key in first, key
    assert first["decision"] == "promote"
    assert first["split"]["heldout_items"] > 0
    v1 = first["current_version"]

    # only one promoted version: rollback is refused with exit 2
    assert main(["loop", "rollback", "--config", str(cfg), "--classifier", "triage", "--json"]) == 2
    assert "no previously promoted version" in _out(capsys)[1]

    assert main(run) == 0
    second = json.loads(_out(capsys)[0])
    assert second["decision"] == "promote"
    assert second["incumbent_version"] == v1
    v2 = second["current_version"]
    assert v2 != v1

    assert main(["loop", "rollback", "--config", str(cfg), "--classifier", "triage", "--json"]) == 0
    rolled = json.loads(_out(capsys)[0])
    assert rolled["decision"] == "rollback"
    assert rolled["current_version"] == v1


def test_multiclass_alias_loop_rollback_no_traceback(tmp_path: Path, capsys) -> None:
    cfg, train, held = multiclass_t._write_files(tmp_path)
    text = cfg.read_text(encoding="utf-8").replace('task = "multiclass"', 'task = "multi_class"')
    cfg.write_text(text, encoding="utf-8")
    assert main(["loop", "run", "--config", str(cfg), "--classifier", "triage", "--input", str(train), "--json"]) == 0
    out = json.loads(_out(capsys)[0])
    assert out["task"] == "multiclass" and out["decision"] == "promote"
    assert main(["loop", "rollback", "--config", str(cfg), "--classifier", "triage", "--json"]) == 2
    assert "traceback" not in _out(capsys)[1].lower()


def _anomaly_files(tmp_path: Path, task: str) -> tuple[Path, Path]:
    cfg, train = anomaly_t._write_cli_files(tmp_path)
    cfg.write_text(cfg.read_text(encoding="utf-8").replace('task = "anomaly"', f'task = "{task}"'), encoding="utf-8")
    return cfg, train


def _cascade_files(tmp_path: Path, task: str) -> tuple[Path, Path]:
    cfg, train = cascade_t._write_cli_files(tmp_path)
    if task != "cascade":
        cfg.write_text(cfg.read_text(encoding="utf-8").replace('task = "cascade"', f'task = "{task}"'), encoding="utf-8")
    return cfg, train


@pytest.mark.parametrize(
    ("kind", "task", "name"),
    [
        ("anomaly", "anomaly", "det"),
        ("anomaly", "outlier", "det"),
        ("anomaly", "novelty", "det"),
        ("cascade", "cascade", "hier"),
        ("cascade", "hierarchical", "hier"),
    ],
)
def test_unsupported_loop_cli_reports_json_error_exit_2(tmp_path: Path, capsys, kind: str, task: str, name: str) -> None:
    cfg, train = _anomaly_files(tmp_path, task) if kind == "anomaly" else _cascade_files(tmp_path, task)
    for argv in (
        ["loop", "run", "--config", str(cfg), "--classifier", name, "--input", str(train)],
        ["loop", "rollback", "--config", str(cfg), "--classifier", name],
    ):
        code = main(argv)
        out, err = _out(capsys)
        assert code == 2, (argv, code, out, err)
        assert out == ""
        payload = json.loads(err)
        assert payload["task"] == task
        assert "not supported" in payload["error"]
        assert "traceback" not in err.lower()
