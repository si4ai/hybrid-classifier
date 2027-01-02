"""binary task type: training, out-of-fold calibration, presets, gray escalation, artifacts, dispatch."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Sequence

import pytest

from hybrid_classifier.config import load_config_dict
from hybrid_classifier.daemon import DaemonClient, build_server
from hybrid_classifier.daemon.server import DaemonRunner
from hybrid_classifier.models import Item, JudgeRequest, JudgeVerdict
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.tasks import default_registry, strategy_for
from hybrid_classifier.tasks.binary_task import BinaryHandle, BinaryPrediction, BinaryTask

PROFILES = ("recall", "balanced", "precision")


class StubJudge:
    """judge that answers every gray item with a fixed positive or negative verdict."""

    judge_id = "stub"

    def __init__(self, positive: bool) -> None:
        self.positive = positive
        self.calls = 0
        self.seen: list[str] = []

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        self.calls += len(requests)
        out = []
        for req in requests:
            self.seen.append(req.item_id)
            label = req.candidate_labels[0] if req.candidate_labels else "spam"
            out.append(
                JudgeVerdict(
                    item_id=req.item_id,
                    accepted_labels=(label,) if self.positive else (),
                    rejected_labels=() if self.positive else (label,),
                    judge_id=self.judge_id,
                )
            )
        return out


def _config(tmp_path: Path, *, judge_mode: str = "off", bands: dict | None = None) -> dict:
    profiles = {}
    for name in PROFILES:
        table: dict = {"preset": name}
        if bands and name in bands:
            table.update(bands[name])
        profiles[name] = table
    return {
        "runtime": {
            "artifact_dir": str(tmp_path / "artifacts"),
            "state_dir": str(tmp_path / "state"),
        },
        "classifiers": {
            "spam": {
                "task": "binary",
                "labels": ["spam"],
                "default_profile": "balanced",
                "active_profiles": list(PROFILES),
                "profiles": profiles,
                "encoder": {"type": "hash_projection", "dims": 64},
                "head": {"type": "linear_logistic", "epochs": 60},
                "judge": {"adapter": "noop", "mode": judge_mode},
            }
        },
    }


def _rows(n: int, seed: int) -> tuple[list[Item], list[list[str]]]:
    rng = random.Random(seed)
    items: list[Item] = []
    gold: list[list[str]] = []
    for i in range(n):
        positive = rng.random() < 0.5
        tokens = ["msg", f"id{i}", f"g{i % 11}"]
        if positive:
            tokens += ["winner", "prize", "claim", rng.choice(["offer", "free"])]
        else:
            tokens += ["meeting", "notes", "agenda", rng.choice(["team", "review"])]
        if rng.random() < 0.15:
            tokens.append("prize" if not positive else "meeting")
        items.append(
            Item(id=f"row-{seed}-{i}", text=" ".join(tokens), metadata={"group": f"g{i % 11}"})
        )
        gold.append(["spam"] if positive else [])
    return items, gold


def _catalog(tmp_path: Path, **kw) -> ClassifierCatalog:
    return ClassifierCatalog(load_config_dict(_config(tmp_path, **kw)))


def test_binary_is_registered_as_its_own_task() -> None:
    registry = default_registry()
    assert "binary" in registry.names()
    strategy = strategy_for("binary")
    assert isinstance(strategy, BinaryTask)
    assert strategy.name == "binary"
    assert strategy.uses_numeric_target() is False
    assert strategy.trainer is not None
    assert strategy.uncertainty is not None
    assert strategy.judge_contract is not None
    assert strategy.evaluator is not None
    doc = (BinaryTask.__doc__ or "") + (__import__("hybrid_classifier.tasks.binary_task", fromlist=["x"]).__doc__ or "")
    lowered = doc.lower()
    assert "false negative" in lowered and "false positive" in lowered
    assert "recall" in lowered and "precision" in lowered and "balanced" in lowered


def test_binary_config_requires_exactly_one_positive_label(tmp_path: Path) -> None:
    raw = _config(tmp_path)
    raw["classifiers"]["spam"]["labels"] = ["spam", "ham"]
    with pytest.raises(ValueError, match="exactly one positive label"):
        load_config_dict(raw)


def test_binary_train_predict_and_evaluate(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    items, gold = _rows(160, seed=1)
    version = catalog.train("spam", items, gold, calibrate_bands=True)
    assert version == "v0001"
    handle = catalog.load("spam")
    assert isinstance(handle, BinaryHandle)
    assert handle.artifact_version == version

    held_items, held_gold = _rows(60, seed=2)
    preds = catalog.predict("spam", held_items, profiles=PROFILES, allow_judge=False)
    assert len(preds) == len(held_items)
    for pred in preds:
        assert isinstance(pred, BinaryPrediction)
        assert pred.task == "binary"
        assert pred.positive_label == "spam"
        assert 0.0 <= pred.positive_score <= 1.0
        assert set(pred.scores) == {"spam"}
        for name in PROFILES:
            decision = pred.for_profile(name)
            assert decision.decisions["spam"] in ("accept", "reject", "gray", "undecided")

    metrics = catalog.evaluate("spam", held_items, held_gold, profiles=PROFILES)
    assert set(metrics) == set(PROFILES)
    for name in PROFILES:
        assert metrics[name].micro_f1 > 0.7


def test_binary_rejects_non_binary_gold(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    items, gold = _rows(20, seed=3)
    bad = [list(g) for g in gold]
    bad[0] = ["ham"]
    with pytest.raises(ValueError, match="unknown label"):
        catalog.train("spam", items, bad)
    bad[0] = ["spam", "spam"]
    with pytest.raises(ValueError, match="binary task"):
        catalog.train("spam", items, bad)
    with pytest.raises(ValueError, match="not an estimator"):
        catalog.train_estimator("spam", items, [0.0] * len(items))


def test_binary_oof_band_calibration_and_temperature(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    items, gold = _rows(180, seed=4)
    version = catalog.train("spam", items, gold, calibrate_bands=True)
    store = ArtifactStore(tmp_path / "artifacts", "spam")
    manifest = json.loads((store.root / version / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task"] == "binary"
    assert manifest["positive_label"] == "spam"
    assert manifest["oof_folds"] >= 2
    assert manifest["temperature"] > 0.0
    _, _, profiles = store.load_version_verified(version)
    for name in PROFILES:
        band = profiles[name].default_band
        assert band.source.startswith("calibrated:oof")
        assert 0.0 <= band.low <= band.high <= 1.0

    plain = _catalog(tmp_path / "plain")
    v2 = plain.train("spam", items, gold, calibrate_bands=False)
    _, _, base_profiles = ArtifactStore(tmp_path / "plain" / "artifacts", "spam").load_version_verified(v2)
    assert base_profiles["recall"].default_band.source.startswith("preset")


def test_binary_presets_order_positive_thresholds(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    items, gold = _rows(180, seed=5)
    catalog.train("spam", items, gold, calibrate_bands=True)
    profiles = catalog.load("spam").profiles
    # recall prefers false positives, so its accept region starts at a lower score
    # than precision, which prefers false negatives and needs a higher score.
    recall_thr = profiles["recall"].default_band.low
    precision_thr = profiles["precision"].default_band.high
    assert recall_thr <= precision_thr
    assert profiles["recall"].gray_fallback == "accept"
    assert profiles["precision"].gray_fallback == "reject"
    assert profiles["balanced"].gray_fallback == "undecided"
    assert profiles["recall"].preferred_error == "false_positive"
    assert profiles["precision"].preferred_error == "false_negative"
    assert profiles["balanced"].preferred_error == "equal"

    held_items, held_gold = _rows(80, seed=6)
    metrics = catalog.evaluate("spam", held_items, held_gold, profiles=PROFILES)
    assert metrics["recall"].recall >= metrics["precision"].recall - 1e-9
    assert metrics["precision"].precision >= metrics["recall"].precision - 1e-9


def test_binary_gray_zone_escalates_to_judge(tmp_path: Path) -> None:
    # A wide explicit band forces every score into the gray zone.
    wide = {name: {"low": 0.0, "high": 1.0} for name in PROFILES}
    catalog = _catalog(tmp_path, judge_mode="sync", bands=wide)
    items, gold = _rows(120, seed=7)
    catalog.train("spam", items, gold)
    judge = StubJudge(positive=True)
    catalog.set_judge("spam", judge)

    held_items, _ = _rows(12, seed=8)
    judged = catalog.predict("spam", held_items, profiles=PROFILES, allow_judge=True)
    assert judge.calls > 0
    for pred in judged:
        for name in PROFILES:
            decision = pred.for_profile(name)
            assert decision.gray_labels == ("spam",)
            assert decision.escalated is True
            assert decision.accepted_labels == ("spam",)
        assert pred.escalations and pred.escalations[0].judge_called

    local = catalog.predict("spam", held_items, profiles=PROFILES, allow_judge=False)
    by_name = {p.item_id: p for p in local}
    for pred in local:
        # without the judge, each preset applies its documented gray fallback.
        assert pred.for_profile("recall").decisions["spam"] == "accept"
        assert pred.for_profile("precision").decisions["spam"] == "reject"
        assert pred.for_profile("balanced").decisions["spam"] == "undecided"
        assert not pred.escalations or not pred.escalations[0].judge_called
    assert by_name


def test_binary_artifact_save_and_load_round_trip(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    items, gold = _rows(150, seed=9)
    version = catalog.train("spam", items, gold, calibrate_bands=True)
    held_items, _ = _rows(30, seed=10)
    before = catalog.predict("spam", held_items, profiles=PROFILES, allow_judge=False)

    reloaded = _catalog(tmp_path)
    handle = reloaded.load("spam")
    assert handle.artifact_version == version
    assert tuple(handle.head.labels) == ("spam",)
    after = reloaded.predict("spam", held_items, profiles=PROFILES, allow_judge=False)
    assert [p.positive_score for p in before] == [p.positive_score for p in after]
    for a, b in zip(before, after):
        for name in PROFILES:
            assert a.for_profile(name).decisions == b.for_profile(name).decisions
    bands_before = {n: catalog.load("spam").profiles[n].default_band for n in PROFILES}
    bands_after = {n: handle.profiles[n].default_band for n in PROFILES}
    assert bands_before == bands_after


def _write_cli_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    cfg_path = tmp_path / "hc.toml"
    art = (tmp_path / "artifacts").as_posix()
    state = (tmp_path / "state").as_posix()
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{art}"
state_dir = "{state}"

[classifiers.spam]
task = "binary"
labels = ["spam"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.spam.encoder]
type = "hash_projection"
dims = 64

[classifiers.spam.judge]
adapter = "noop"
mode = "off"
""",
        encoding="utf-8",
    )
    items, gold = _rows(140, seed=11)
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(
        "\n".join(
            json.dumps({"id": it.id, "text": it.text, "labels": g, "metadata": dict(it.metadata)})
            for it, g in zip(items, gold)
        )
        + "\n",
        encoding="utf-8",
    )
    held_items, held_gold = _rows(30, seed=12)
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        "\n".join(
            json.dumps({"id": it.id, "text": it.text, "labels": g})
            for it, g in zip(held_items, held_gold)
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg_path, train_path, eval_path


def test_binary_cli_train_predict_eval_dispatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from hybrid_classifier.cli.main import main

    cfg_path, train_path, eval_path = _write_cli_files(tmp_path)
    assert main(["train", "--validate-only", "--config", str(cfg_path), "--json"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "train",
                "--config",
                str(cfg_path),
                "--classifier",
                "spam",
                "--input",
                str(train_path),
                "--calibrate-bands", "--json"]
        )
        == 0
    )
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["version"] == "v0001"

    assert (
        main(
            [
                "predict",
                "--config",
                str(cfg_path),
                "--classifier",
                "spam",
                "--input",
                str(eval_path),
                "--profile",
                "recall",
                "--profile",
                "precision",
                "--no-judge", "--json"]
        )
        == 0
    )
    pred_out = json.loads(capsys.readouterr().out)
    assert len(pred_out) == 30
    assert set(pred_out[0]["scores"]) == {"spam"}
    assert set(pred_out[0]["by_profile"]) == {"recall", "precision"}

    assert (
        main(["train", "--eval-only", "--config", str(cfg_path), "--classifier", "spam", "--input", str(eval_path), "--json"])
        == 0
    )
    eval_out = json.loads(capsys.readouterr().out)["test_eval"]["by_profile"]
    assert set(eval_out) == set(PROFILES)


def test_binary_daemon_dispatch_marks_task(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    items, gold = _rows(140, seed=13)
    catalog.train("spam", items, gold, calibrate_bands=True)
    server = build_server(catalog, host="127.0.0.1", port=0)
    runner = DaemonRunner(server).start()
    try:
        client = DaemonClient(runner.url)
        held_items, _ = _rows(8, seed=14)
        remote = client.classify("spam", held_items, profiles=PROFILES, allow_judge=False)
        local = catalog.predict("spam", held_items, profiles=PROFILES, allow_judge=False)
        assert len(remote) == len(local)
        wire = strategy_for("binary").prediction_to_dict(local[0])
        assert wire["task"] == "binary"
        assert wire["positive_label"] == "spam"
        assert 0.0 <= wire["positive_score"] <= 1.0
        for r, p in zip(remote, local):
            assert r.item_id == p.item_id
            assert r.scores["spam"] == pytest.approx(p.scores["spam"], abs=1e-4)
            for name in PROFILES:
                assert r.by_profile[name].decisions == p.for_profile(name).decisions
    finally:
        runner.stop()
