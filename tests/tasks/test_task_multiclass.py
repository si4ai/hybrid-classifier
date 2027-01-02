"""multiclass task: training, out-of-fold gate calibration, top-1/margin gray gating, presets, save/load, CLI and daemon dispatch."""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

from hybrid_classifier.config import load_config, load_config_dict
from hybrid_classifier.daemon import DaemonClient, DaemonRunner, build_server
from hybrid_classifier.loop.pipeline import build_loop
from hybrid_classifier.models import Item, JudgeVerdict
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks import default_registry, strategy_for
from hybrid_classifier.tasks.multiclass_task import (
    DEFAULT_GATES,
    MulticlassGate,
    MulticlassJudgeContract,
    MulticlassLoop,
    MulticlassSoftmaxHead,
    enforce_gate_order,
    top1_margin,
)

CLASSES = ("billing", "shipping", "account")
WORDS = {
    "billing": ["invoice", "payment", "refund", "charge"],
    "shipping": ["delivery", "parcel", "tracking", "courier"],
    "account": ["password", "login", "profile", "username"],
}
PROFILES = ("recall", "balanced", "precision")


def _config_dict(tmp_path: Path, *, labels=CLASSES, judge: dict | None = None) -> dict:
    table: dict = {
        "task": "multiclass",
        "labels": list(labels),
        "default_profile": "balanced",
        "active_profiles": list(PROFILES),
        "profiles": {name: {"preset": name} for name in PROFILES},
        "encoder": {"type": "hash_projection", "dims": 64},
        "head": {"epochs": 120, "learning_rate": 0.5},
    }
    if judge is not None:
        table["judge"] = judge
    return {
        "runtime": {"artifact_dir": str(tmp_path / "artifacts"), "state_dir": str(tmp_path / "state")},
        "classifiers": {"triage": table},
    }


def _rows(n: int, seed: int) -> list[tuple[Item, tuple[str, ...]]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = CLASSES[i % len(CLASSES)]
        words = rng.sample(WORDS[label], 2)
        if rng.random() < 0.15:
            other = rng.choice([c for c in CLASSES if c != label])
            words.append(rng.choice(WORDS[other]))
        words.append(f"tok{rng.randrange(5)}")
        item = Item(id=f"r{seed}-{i}", text=" ".join(words), metadata={"group": f"g{i % 11}"})
        rows.append((item, (label,)))
    return rows


def _trained(tmp_path: Path, *, calibrate: bool = True, judge: dict | None = None):
    cfg = load_config_dict(_config_dict(tmp_path, judge=judge))
    catalog = ClassifierCatalog(cfg)
    rows = _rows(180, 1)
    version = catalog.train("triage", [r[0] for r in rows], [r[1] for r in rows], calibrate_bands=calibrate)
    return cfg, catalog, version


def _saved_gates(tmp_path: Path, version: str) -> dict:
    path = tmp_path / "artifacts" / "triage" / version / "profiles.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_registry_resolves_multiclass_and_alias() -> None:
    registry = default_registry()
    assert "multiclass" in registry.names()
    assert strategy_for("multiclass").name == "multiclass"
    assert strategy_for("multi_class").name == "multiclass"
    assert strategy_for("multiclass").uses_numeric_target() is False


def test_config_requires_two_classes(tmp_path: Path) -> None:
    load_config_dict(_config_dict(tmp_path))
    with pytest.raises(ValueError, match="at least 2"):
        load_config_dict(_config_dict(tmp_path, labels=("only",)))


def test_train_rejects_rows_without_exactly_one_class(tmp_path: Path) -> None:
    catalog = ClassifierCatalog(load_config_dict(_config_dict(tmp_path)))
    items = [Item(id="a", text="invoice"), Item(id="b", text="parcel")]
    with pytest.raises(ValueError, match="exactly one class"):
        catalog.train("triage", items, [("billing", "shipping"), ("shipping",)])
    with pytest.raises(ValueError, match="unknown multiclass class"):
        catalog.train("triage", items, [("billing",), ("nope",)])


def test_training_predicts_normalized_single_winner(tmp_path: Path) -> None:
    _, catalog, version = _trained(tmp_path, calibrate=False)
    assert version.startswith("v")
    held = _rows(60, 7)
    preds = catalog.predict("triage", [r[0] for r in held], profiles=PROFILES, allow_judge=False)
    correct = 0
    for pred, (_, gold) in zip(preds, held):
        assert abs(sum(pred.scores.values()) - 1.0) < 1e-9
        assert set(pred.scores) == set(CLASSES)
        assert getattr(pred, "task") == "multiclass"
        winner = max(pred.scores, key=lambda k: pred.scores[k])
        for name in PROFILES:
            dec = pred.for_profile(name)
            assert len(dec.accepted_labels) <= 1
            if dec.accepted_labels and not dec.gray_labels:
                assert dec.accepted_labels == (winner,)
        if pred.for_profile("balanced").accepted_labels == gold:
            correct += 1
    assert correct / len(held) > 0.8


def test_oof_calibration_records_gates_and_orders_presets(tmp_path: Path) -> None:
    _, _, version = _trained(tmp_path, calibrate=True)
    payload = _saved_gates(tmp_path, version)
    assert payload["task"] == "multiclass"
    assert payload["calibration_source"] == "calibrated:oof"
    gates = payload["gates"]
    assert set(gates) == set(PROFILES)
    for name in PROFILES:
        assert gates[name]["source"] == "calibrated:oof"
    assert gates["recall"]["min_top1"] <= gates["balanced"]["min_top1"] <= gates["precision"]["min_top1"]
    assert gates["recall"]["min_margin"] <= gates["balanced"]["min_margin"] <= gates["precision"]["min_margin"]

    _, _, plain = _trained(tmp_path / "plain", calibrate=False)
    plain_gates = _saved_gates(tmp_path / "plain", plain)["gates"]
    assert plain_gates["precision"]["min_top1"] == DEFAULT_GATES["precision"].min_top1
    assert plain_gates["recall"]["source"] == "preset"


def test_default_gates_document_precision_recall_tradeoff() -> None:
    r, b, p = DEFAULT_GATES["recall"], DEFAULT_GATES["balanced"], DEFAULT_GATES["precision"]
    assert r.min_top1 < b.min_top1 < p.min_top1
    assert r.min_margin < b.min_margin < p.min_margin
    assert r.target_local_accuracy < b.target_local_accuracy < p.target_local_accuracy
    doc = MulticlassGate.__doc__ or ""
    assert "recall" in doc and "precision" in doc and "tradeoff" in doc


def test_gate_order_raises_looser_strict_presets() -> None:
    gates = {
        "recall": MulticlassGate("recall", 0.6, 0.3, "accept"),
        "precision": MulticlassGate("precision", 0.5, 0.1, "reject"),
    }
    out = enforce_gate_order(gates, {"recall": "recall", "precision": "precision"})
    assert out["precision"].min_top1 == 0.6
    assert out["precision"].min_margin == 0.3


def test_top1_and_margin_both_gate_gray_zone(tmp_path: Path) -> None:
    _, catalog, version = _trained(tmp_path, calibrate=False)
    handle = catalog.load("triage")
    labels = CLASSES
    # High top-1 but small margin is gray; low top-1 with large margin is gray; both high is local.
    assert not MulticlassGate("balanced", 0.5, 0.2, "undecided").is_confident(0.50, 0.05)
    first, second, top1, margin = top1_margin({"billing": 0.45, "shipping": 0.40, "account": 0.15}, labels)
    assert (first, second) == ("billing", "shipping")
    assert abs(top1 - 0.45) < 1e-12 and abs(margin - 0.05) < 1e-12

    # Force gates so the same predictions split differently across presets.
    gates = handle._gates()
    assert gates["recall"].min_top1 <= gates["precision"].min_top1
    held = _rows(90, 5)
    preds = catalog.predict("triage", [r[0] for r in held], profiles=PROFILES, allow_judge=False)
    gray = {name: 0 for name in PROFILES}
    for pred in preds:
        first, second, top1, margin = top1_margin(pred.scores, labels)
        for name in PROFILES:
            dec = pred.for_profile(name)
            confident = gates[name].is_confident(top1, margin)
            assert bool(dec.gray_labels) is (not confident)
            if not confident:
                gray[name] += 1
                assert dec.gray_labels == (first, second)
    assert gray["recall"] <= gray["balanced"] <= gray["precision"]


def test_gray_fallback_follows_preset_without_judge(tmp_path: Path) -> None:
    _, catalog, _ = _trained(tmp_path, calibrate=False)
    handle = catalog.load("triage")
    # Make every item gray on every profile.
    handle.snapshot.gates.update(
        {name: MulticlassGate(name, 1.0, 1.0, DEFAULT_GATES[name].gray_fallback) for name in PROFILES}
    )
    preds = catalog.predict(
        "triage", [Item(id="x", text="invoice payment")], profiles=PROFILES, allow_judge=False
    )
    pred = preds[0]
    assert pred.for_profile("recall").accepted_labels  # recall commits the local winner
    assert pred.for_profile("balanced").accepted_labels == ()
    assert pred.for_profile("precision").accepted_labels == ()
    assert all(pred.for_profile(name).gray_labels for name in PROFILES)


def test_judge_verdict_replaces_gray_winner(tmp_path: Path) -> None:
    _, catalog, _ = _trained(tmp_path, calibrate=False, judge={"adapter": "noop", "mode": "gray_only"})
    handle = catalog.load("triage")
    handle.snapshot.gates.update(
        {name: MulticlassGate(name, 1.0, 1.0, DEFAULT_GATES[name].gray_fallback) for name in PROFILES}
    )

    class FixedJudge:
        judge_id = "fixed"

        def judge(self, requests):
            return [
                JudgeVerdict(item_id=r.item_id, accepted_labels=("account",), rejected_labels=(), judge_id="fixed")
                for r in requests
            ]

    handle.judge = FixedJudge()
    pred = catalog.predict("triage", [Item(id="x", text="invoice payment")], profiles=PROFILES)[0]
    for name in PROFILES:
        dec = pred.for_profile(name)
        assert dec.accepted_labels == ("account",)
        assert dec.escalated is True
    contract = MulticlassJudgeContract()
    assert contract.parse_verdict(
        JudgeVerdict(item_id="x", accepted_labels=("a", "b"), rejected_labels=(), judge_id="f")
    ) is None


def test_evaluate_reports_metrics_per_profile(tmp_path: Path) -> None:
    _, catalog, _ = _trained(tmp_path)
    held = _rows(60, 9)
    metrics = catalog.evaluate("triage", [r[0] for r in held], [r[1] for r in held], profiles=PROFILES)
    assert set(metrics) == set(PROFILES)
    for m in metrics.values():
        assert 0.0 <= m.precision <= 1.0
        assert 0.0 <= m.recall <= 1.0
        assert set(m.per_label) == set(CLASSES)
    assert metrics["balanced"].recall > 0.7


def test_save_load_round_trip_across_catalogs(tmp_path: Path) -> None:
    cfg, catalog, version = _trained(tmp_path)
    held = [r[0] for r in _rows(30, 3)]
    before = catalog.predict("triage", held, profiles=PROFILES, allow_judge=False)
    fresh = ClassifierCatalog(cfg)
    handle = fresh.load("triage")
    assert handle.artifact_version == version
    assert isinstance(handle.snapshot.head, MulticlassSoftmaxHead)
    after = fresh.predict("triage", held, profiles=PROFILES, allow_judge=False)
    assert [p.scores for p in before] == [p.scores for p in after]
    assert [dict(p.by_profile) for p in before] == [dict(p.by_profile) for p in after]
    head_json = json.loads((tmp_path / "artifacts" / "triage" / version / "head.json").read_text())
    assert head_json["type"] == "multiclass_softmax"


def test_predict_before_training_fails_cleanly(tmp_path: Path) -> None:
    catalog = ClassifierCatalog(load_config_dict(_config_dict(tmp_path)))
    with pytest.raises(RuntimeError, match="must be fitted"):
        catalog.predict("triage", [Item(id="x", text="invoice")])


def test_loop_dispatch_trains_and_evaluates(tmp_path: Path) -> None:
    from hybrid_classifier.loop.curate import LabeledRow

    catalog = ClassifierCatalog(load_config_dict(_config_dict(tmp_path)))
    loop = build_loop(catalog, "triage")
    assert isinstance(loop, MulticlassLoop)
    rows = [LabeledRow(item=i, labels=g) for i, g in _rows(120, 2)]
    # explicit held-out rows must be disjoint from train (the loop leak check)
    held = [
        LabeledRow(
            item=Item(id="held-" + i.id, text=i.text + " heldoutmarker", metadata=i.metadata),
            labels=g,
        )
        for i, g in _rows(30, 4)
    ]
    result = loop.run(rows, held).to_dict()
    assert result["task"] == "multiclass"
    assert set(result["heldout_eval"]) == set(PROFILES)
    assert result["decision"] in ("promote", "reject")
    assert result["split"]["method"] == "explicit_heldout"


def _write_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    cfg_path = tmp_path / "hc.toml"
    lines = [
        "[runtime]",
        f'artifact_dir = "{(tmp_path / "artifacts").as_posix()}"',
        f'state_dir = "{(tmp_path / "state").as_posix()}"',
        "",
        "[classifiers.triage]",
        'task = "multiclass"',
        'labels = ["billing", "shipping", "account"]',
        'default_profile = "balanced"',
        'active_profiles = ["recall", "balanced", "precision"]',
        "",
        "[classifiers.triage.encoder]",
        'type = "hash_projection"',
        "dims = 64",
        "",
        "[classifiers.triage.head]",
        "epochs = 120",
        "learning_rate = 0.5",
    ]
    for name in PROFILES:
        lines += ["", f"[classifiers.triage.profiles.{name}]", f'preset = "{name}"']
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    train = tmp_path / "train.jsonl"
    train.write_text(
        "\n".join(json.dumps({"id": it.id, "text": it.text, "labels": list(g), "metadata": it.metadata}) for it, g in _rows(180, 1)) + "\n",
        encoding="utf-8",
    )
    held = tmp_path / "held.jsonl"
    held.write_text(
        "\n".join(json.dumps({"id": it.id, "text": it.text, "labels": list(g)}) for it, g in _rows(45, 8)) + "\n",
        encoding="utf-8",
    )
    return cfg_path, train, held


def _hc(*args: str) -> subprocess.CompletedProcess:
    import os

    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = src
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args, "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_train_predict_eval_dispatch(tmp_path: Path) -> None:
    cfg_path, train, held = _write_files(tmp_path)
    load_config(cfg_path)
    res = _hc("train", "--config", str(cfg_path), "--classifier", "triage", "--input", str(train), "--calibrate-bands")
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["version"].startswith("v")

    res = _hc("predict", "--config", str(cfg_path), "--classifier", "triage", "--input", str(held),
              "--profile", "recall", "--profile", "precision", "--no-judge")
    assert res.returncode == 0, res.stderr
    rows = json.loads(res.stdout)
    assert len(rows) == 45
    for row in rows:
        assert set(row["by_profile"]) == {"recall", "precision"}
        assert abs(sum(row["scores"].values()) - 1.0) < 1e-3
        for dec in row["by_profile"].values():
            assert len(dec["accepted_labels"]) <= 1

    res = _hc("train", "--eval-only", "--config", str(cfg_path), "--classifier", "triage", "--input", str(held))
    assert res.returncode == 0, res.stderr
    assert set(json.loads(res.stdout)["test_eval"]["by_profile"]) == set(PROFILES)


def test_daemon_dispatch_matches_in_process(tmp_path: Path) -> None:
    cfg_path, train, held = _write_files(tmp_path)
    res = _hc("train", "--config", str(cfg_path), "--classifier", "triage", "--input", str(train), "--calibrate-bands")
    assert res.returncode == 0, res.stderr
    catalog = ClassifierCatalog(load_config(cfg_path))
    server = build_server(catalog, host="127.0.0.1", port=0)
    runner = DaemonRunner(server).start()
    try:
        items = [r[0] for r in _rows(20, 8)]
        remote = DaemonClient(runner.url).predict("triage", items, profiles=PROFILES, allow_judge=False)
        local = catalog.predict("triage", items, profiles=PROFILES, allow_judge=False)
        assert len(remote) == len(local)
        for r, l in zip(remote, local):
            assert getattr(r, "task") == "multiclass"
            assert r.scores == {k: round(v, 4) for k, v in l.scores.items()}
            for name in PROFILES:
                assert tuple(r.by_profile[name].accepted_labels) == l.by_profile[name].accepted_labels
                assert tuple(r.by_profile[name].gray_labels) == l.by_profile[name].gray_labels
        args = ["--config", str(cfg_path), "--classifier", "triage", "--input", str(held), "--no-judge"]
        a = _hc("predict", *args)
        b = _hc("predict", *args, "--daemon-url", runner.url)
        assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
        assert json.loads(a.stdout) == json.loads(b.stdout)
    finally:
        runner.stop()
