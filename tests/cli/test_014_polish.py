"""0.1.4 polish: task-specific local hc predict output, ranker calibration floor, ranker loop gate."""

from __future__ import annotations

import json
from pathlib import Path

from hybrid_classifier.cli.main import main
from hybrid_classifier.models import Item
from hybrid_classifier.config import load_config
from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.loop.pipeline import build_loop
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks.ranker_task import (
    MIN_CALIBRATED_MARGIN_THRESHOLD,
    calibrate_margin_thresholds,
)

from tests.tasks import test_task_anomaly as anomaly_t
from tests.tasks import test_task_binary as binary_t
from tests.tasks import test_task_cascade as cascade_t
from tests.tasks import test_task_multiclass as multiclass_t
from tests.tasks import test_task_ranker as ranker_t


def _predict_json(capsys, cfg: Path, name: str, text: str) -> dict:
    assert main(["predict", "--config", str(cfg), "--classifier", name, "--text", text, "--no-judge", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1
    return rows[0]


def test_cli_predict_surfaces_ranker_fields(tmp_path: Path, capsys) -> None:
    cfg = ranker_t._config(tmp_path)
    items, gold = ranker_t._rows(120, 1, ambiguous=12)
    train = tmp_path / "train.jsonl"
    ranker_t._write_jsonl(train, items, gold)
    assert main(["train", "--config", str(cfg), "--classifier", "router", "--input", str(train), "--json"]) == 0
    capsys.readouterr()
    row = _predict_json(capsys, cfg, "router", ranker_t.WORDS["route.billing"])
    assert row["task"] == "ranker"
    assert row["ranked"][0][0] == "route.billing"
    assert [s for _, s in row["ranked"]] == sorted((s for _, s in row["ranked"]), reverse=True)
    assert row["margin"] > 0.0
    for dec in row["by_profile"].values():
        assert "top_k" in dec and "margin_threshold" in dec


def test_cli_predict_surfaces_binary_score(tmp_path: Path, capsys) -> None:
    cfg, train, _ = binary_t._write_cli_files(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "spam", "--input", str(train), "--json"]) == 0
    capsys.readouterr()
    text = json.loads(train.read_text(encoding="utf-8").splitlines()[0])["text"]
    row = _predict_json(capsys, cfg, "spam", text)
    assert row["task"] == "binary"
    assert "positive_label" in row
    assert 0.0 <= row["positive_score"] <= 1.0


def test_cli_predict_surfaces_multiclass_top1_and_margin(tmp_path: Path, capsys) -> None:
    cfg, train, held = multiclass_t._write_files(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "triage", "--input", str(train), "--json"]) == 0
    capsys.readouterr()
    text = json.loads(held.read_text(encoding="utf-8").splitlines()[0])["text"]
    row = _predict_json(capsys, cfg, "triage", text)
    assert row["task"] == "multiclass"
    assert row["top1_label"] == max(row["scores"], key=row["scores"].get)
    ordered = sorted(row["scores"].values(), reverse=True)
    assert abs(row["margin"] - (ordered[0] - ordered[1])) < 1e-3


def test_cli_predict_surfaces_anomaly_score(tmp_path: Path, capsys) -> None:
    cfg, train = anomaly_t._write_cli_files(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "det", "--input", str(train), "--json"]) == 0
    capsys.readouterr()
    text = json.loads(train.read_text(encoding="utf-8").splitlines()[0])["text"]
    row = _predict_json(capsys, cfg, "det", text)
    assert row["task"] == "anomaly"
    assert row["anomaly_score"] == row["scores"]["anomaly"]
    assert "distance" in row


def test_cli_predict_surfaces_cascade_stage_details(tmp_path: Path, capsys) -> None:
    cfg, train = cascade_t._write_cli_files(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "hier", "--input", str(train), "--json"]) == 0
    capsys.readouterr()
    text = json.loads(train.read_text(encoding="utf-8").splitlines()[0])["text"]
    row = _predict_json(capsys, cfg, "hier", text)
    assert row["task"] == "cascade"
    for dec in row["by_profile"].values():
        assert "gray_stage" in dec and "coarse_context" in dec


def test_ranker_calibration_floor_keeps_gray_zone() -> None:
    ranked = [[("a", 0.9), ("b", 0.1)], [("b", 0.8), ("a", 0.2)], [("a", 0.7), ("b", 0.3)]]
    gold = [("a",), ("b",), ("a",)]
    tuned = calibrate_margin_thresholds(ranked, gold, ["recall", "balanced", "precision"], source_prefix="calibrated:oof")
    thr = {p: tuned[p][0] for p in tuned}
    assert thr["precision"] >= thr["balanced"] >= thr["recall"] >= MIN_CALIBRATED_MARGIN_THRESHOLD > 0.0
    assert all(tuned[p][1].endswith(":floor") for p in tuned)


def test_ranker_calibration_keeps_thresholds_above_floor_when_needed() -> None:
    ranked = [[("a", 0.55), ("b", 0.45)]] * 5 + [[("a", 0.9), ("b", 0.1)]] * 5
    gold = [("b",)] * 5 + [("a",)] * 5
    tuned = calibrate_margin_thresholds(ranked, gold, ["recall", "balanced", "precision"], source_prefix="calibrated:oof")
    assert tuned["precision"][0] >= tuned["balanced"][0] >= tuned["recall"][0] > 0.0
    assert tuned["precision"][0] > MIN_CALIBRATED_MARGIN_THRESHOLD


def test_ranker_calibrated_artifact_has_nonzero_margin_thresholds(tmp_path: Path) -> None:
    catalog, version = ranker_t._trained(tmp_path, calibrate=True)
    _, _, profiles = catalog.load("router").artifacts.load_version_verified(version)
    lows = {n: p.default_band.low for n, p in profiles.items()}
    assert all(v > 0.0 for v in lows.values()), lows
    assert lows["precision"] >= lows["balanced"] >= lows["recall"]


def _labeled(items, gold, *, prefix: str = "") -> list[LabeledRow]:
    return [
        LabeledRow(item=it, labels=tuple(g), group=prefix + str(it.metadata.get("group", "")))
        for it, g in zip(items, gold)
    ]


def test_ranker_loop_promotes_then_rejects_regressed_candidate_and_rolls_back(tmp_path: Path) -> None:
    catalog = ClassifierCatalog(load_config(ranker_t._config(tmp_path)))
    loop = build_loop(catalog, "router")
    items, gold = ranker_t._rows(160, 1, ambiguous=8)
    held_items, held_gold = ranker_t._rows(48, 7)
    held_items = [
        Item(id="held-" + it.id, text=it.text + " heldoutmarker", metadata=it.metadata) for it in held_items
    ]
    held = _labeled(held_items, held_gold, prefix="held-")

    first = loop.run(_labeled(items, gold), held).to_dict()
    assert first["task"] == "ranker"
    assert first["decision"] == "promote"
    assert first["incumbent_version"] is None
    assert first["current_version"] == first["candidate_version"]
    v1 = first["current_version"]

    # same held-out gold, but training labels rotated to the next route: the candidate regresses
    rotated = [(ranker_t.ROUTES[(ranker_t.ROUTES.index(g[0]) + 1) % len(ranker_t.ROUTES)],) for g in gold]
    second = loop.run(_labeled(items, rotated), held).to_dict()
    assert second["decision"] == "reject"
    assert second["gate"]["promote"] is False
    assert second["incumbent_version"] == v1
    assert second["current_version"] == v1
    assert second["candidate_version"] != v1

    third = loop.run(_labeled(items, gold), held).to_dict()
    assert third["decision"] == "promote"
    assert third["current_version"] == third["candidate_version"] != v1

    store = catalog.load("router").artifacts
    promotions = PromotionStore(store)
    assert second["candidate_version"] not in promotions.promoted_versions()
    target = loop.rollback()
    assert target == v1
    assert store.current_version() == v1
    try:
        loop.rollback(second["candidate_version"])
    except ValueError as exc:
        assert "never promoted" in str(exc)
    else:
        raise AssertionError("rollback to a gate-rejected candidate must be refused")


def test_ranker_loop_cli_reports_gate_decision(tmp_path: Path, capsys) -> None:
    cfg = ranker_t._config(tmp_path)
    items, gold = ranker_t._rows(160, 1, ambiguous=8)
    train = tmp_path / "train.jsonl"
    ranker_t._write_jsonl(train, items, gold)
    assert main(["loop", "run", "--config", str(cfg), "--classifier", "router", "--input", str(train), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "promote"
    assert out["gate"]["metric"] == "top1_accuracy"
    assert out["split"]["heldout_items"] > 0
    assert main(["loop", "rollback", "--config", str(cfg), "--classifier", "router", "--json"]) in (0, 2)
