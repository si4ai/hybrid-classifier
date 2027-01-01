"""cascade task: hierarchical coarse-to-fine training, gray gating, presets, save/load, dispatch."""

from __future__ import annotations

import json
from pathlib import Path

from hybrid_classifier.cli.main import main
from hybrid_classifier.config import load_config_dict
from hybrid_classifier.daemon import DaemonClient, DaemonRunner, build_server
from hybrid_classifier.models import Item, JudgeVerdict
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks import default_registry, strategy_for
from hybrid_classifier.tasks.cascade_task import (
    CASCADE_TRADEOFF,
    CascadePrediction,
    resolve_delimiter,
    split_label,
)

LABELS = ["sports/soccer", "sports/tennis", "tech/phones", "tech/laptops"]
WORDS = {
    "sports/soccer": "goal striker league soccer pitch",
    "sports/tennis": "serve racket tennis court ace",
    "tech/phones": "phone screen battery mobile call",
    "tech/laptops": "laptop keyboard processor notebook screen",
}


def _config(tmp_path: Path, *, task: str = "cascade", labels=None, extra=None, judge="off") -> dict:
    table = {
        "task": task,
        "labels": list(labels or LABELS),
        "default_profile": "balanced",
        "active_profiles": ["recall", "balanced", "precision"],
        "profiles": {n: {"preset": n} for n in ("recall", "balanced", "precision")},
        "encoder": {"type": "hash_projection", "dims": 64},
        "head": {"type": "linear_logistic", "epochs": 60},
        "judge": {"adapter": "noop", "mode": judge},
    }
    if extra:
        table.update(extra)
    return {
        "runtime": {"artifact_dir": str(tmp_path / "artifacts"), "state_dir": str(tmp_path / "state")},
        "classifiers": {"hier": table},
    }


def _data(n_per: int = 30, labels=None):
    labels = labels or LABELS
    items, gold = [], []
    for lab in labels:
        for i in range(n_per):
            items.append(
                Item(
                    id=f"{lab}-{i}".replace("/", "-").replace(":", "-"),
                    text=f"{WORDS.get(lab, lab)} sample {i % 5}",
                    metadata={"group": f"g{i % 6}"},
                )
            )
            gold.append([lab])
    return items, gold


class _ScriptedJudge:
    judge_id = "scripted"

    def __init__(self, labels):
        self.labels = tuple(labels)
        self.requests = []

    def judge(self, requests):
        self.requests.extend(requests)
        return [
            JudgeVerdict(
                item_id=r.item_id,
                accepted_labels=self.labels,
                rejected_labels=(),
                judge_id=self.judge_id,
            )
            for r in requests
        ]


def _catalog(tmp_path: Path, **kw) -> ClassifierCatalog:
    return ClassifierCatalog(load_config_dict(_config(tmp_path, **kw)))


def test_cascade_registered_with_alias() -> None:
    reg = default_registry()
    assert "cascade" in reg.names()
    assert strategy_for("cascade").name == "cascade"
    assert strategy_for("hierarchical").name == "cascade"
    assert strategy_for("cascade").uses_numeric_target() is False
    assert set(CASCADE_TRADEOFF) == {"recall", "balanced", "precision"}


def test_delimiter_resolution_and_split() -> None:
    assert resolve_delimiter(["a/b"], None) == "/"
    assert resolve_delimiter(["a:b", "c:d"], None) == ":"
    assert resolve_delimiter(["a:b"], "/") == "/"
    assert split_label("a:b:c", ":") == ("a", "b:c")
    assert split_label("plain", "/") == ("plain", "")


def test_hierarchical_training_predicts_paths_for_all_presets(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    items, gold = _data()
    version = cat.train("hier", items, gold)
    assert version.startswith("v")
    preds = cat.predict("hier", items, profiles=("recall", "balanced", "precision"), allow_judge=False)
    assert len(preds) == len(items)
    assert all(isinstance(p, CascadePrediction) and p.task == "cascade" for p in preds)
    for name in ("recall", "balanced", "precision"):
        correct = sum(
            1 for p, g in zip(preds, gold) if list(p.for_profile(name).accepted_labels) == g
        )
        assert correct / len(items) > 0.8, name
    metrics = cat.evaluate("hier", items, gold, profiles=("recall", "balanced", "precision"))
    for name, m in metrics.items():
        assert m.coarse_accuracy > 0.8
        assert m.fine_accuracy > 0.8
        assert m.micro_f1 > 0.8


def test_colon_delimiter_from_config(tmp_path: Path) -> None:
    labels = [lbl.replace("/", ":") for lbl in LABELS]
    words_backup = dict(WORDS)
    for lbl in LABELS:
        WORDS[lbl.replace("/", ":")] = WORDS[lbl]
    try:
        cat = _catalog(tmp_path, labels=labels, extra={"cascade_delimiter": ":"})
        items, gold = _data(labels=labels)
        cat.train("hier", items, gold)
        handle = cat.load("hier")
        assert handle.delimiter == ":"
        preds = cat.predict("hier", items[:4], allow_judge=False)
        assert any(":" in s for p in preds for s in p.for_profile("balanced").accepted_labels)
    finally:
        WORDS.clear()
        WORDS.update(words_backup)


def test_oof_calibration_records_stage_bands(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    items, gold = _data()
    version = cat.train("hier", items, gold, calibrate_bands=True)
    root = Path(cat.config.runtime.artifact_dir) / "hier" / version
    payload = json.loads((root / "profiles.json").read_text())
    assert payload["task"] == "cascade"
    assert set(payload["fine_bands"]) == {"recall", "balanced", "precision"}
    for prof in payload["profiles"].values():
        assert prof["default_band"]["source"].startswith("calibrated")
    preds = cat.predict("hier", items, profiles=("recall",), allow_judge=False)
    assert len(preds) == len(items)


def _force_gray(cat: ClassifierCatalog, *, coarse: bool) -> None:
    handle = cat.load("hier")
    from hybrid_classifier.models import ThresholdBand

    for name, prof in list(handle.profiles.items()):
        if coarse:
            handle.profiles[name] = prof.__class__(
                **{**prof.__dict__, "default_band": ThresholdBand(low=0.0, high=1.0, source="test")}
            )
        else:
            handle.profiles[name] = prof.__class__(
                **{**prof.__dict__, "default_band": ThresholdBand(low=0.0, high=0.0, source="test")}
            )
            handle.fine_bands[name] = ThresholdBand(low=0.0, high=1.0, source="test")


def test_coarse_gray_marks_stage_one_and_top2_context(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    items, gold = _data()
    cat.train("hier", items, gold)
    _force_gray(cat, coarse=True)
    preds = cat.predict("hier", items[:8], profiles=("recall", "balanced", "precision"), allow_judge=False)
    for p in preds:
        for name in ("recall", "balanced", "precision"):
            d = p.for_profile(name)
            assert d.gray_stage == "coarse"
            assert d.escalated is True
            assert len(d.coarse_context) == 2
            assert d.gray_labels
    # recall preset: top-2 coarse fallback accepts fine labels locally.
    assert any(p.for_profile("recall").top2_fallback_applied for p in preds)
    assert any(p.for_profile("recall").accepted_labels for p in preds)
    # precision and balanced presets do not apply the top-2 fallback.
    for p in preds:
        assert p.for_profile("precision").top2_fallback_applied is False
        assert p.for_profile("precision").accepted_labels == ()
        assert p.for_profile("balanced").accepted_labels == ()


def test_fine_gray_keeps_resolved_coarse_context(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    items, gold = _data()
    cat.train("hier", items, gold)
    _force_gray(cat, coarse=False)
    preds = cat.predict("hier", items, profiles=("balanced", "precision", "recall"), allow_judge=False)
    seen_fine = 0
    for p, g in zip(preds, gold):
        d = p.for_profile("balanced")
        if d.gray_stage == "fine":
            seen_fine += 1
            assert len(d.coarse_context) == 1
            assert d.coarse_context[0] == g[0].split("/")[0]
            assert all(lbl.startswith(d.coarse_context[0] + "/") for lbl in d.gray_labels)
            assert d.accepted_labels == ()
        assert p.for_profile("precision").accepted_labels == () or p.for_profile("precision").gray_stage != "fine"
    assert seen_fine > 0
    # recall fallback accepts gray fine labels.
    assert any(p.for_profile("recall").accepted_labels for p in preds if p.for_profile("recall").gray_stage == "fine")


def test_judge_resolves_gray_with_stage_metadata(tmp_path: Path) -> None:
    cat = _catalog(tmp_path, judge="sync")
    items, gold = _data()
    cat.train("hier", items, gold)
    _force_gray(cat, coarse=False)
    judge = _ScriptedJudge(["tech/phones"])
    cat.set_judge("hier", judge)
    preds = cat.predict("hier", items, profiles=("balanced",), allow_judge=True)
    fine_gray = [p for p in preds if p.for_profile("balanced").gray_stage == "fine"]
    assert fine_gray
    assert judge.requests
    assert all(r.metadata["cascade_stage"] == "fine" for r in judge.requests)
    assert all(len(r.metadata["coarse_context"]) == 1 for r in judge.requests)
    contract = strategy_for("cascade").judge_contract
    prompt = contract.build_prompt(judge.requests[0])
    assert "fine label" in prompt
    judged = [p for p in fine_gray if p.for_profile("balanced").verdict is not None]
    assert judged


def test_save_load_roundtrip_across_catalogs(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    items, gold = _data()
    cat.train("hier", items, gold, calibrate_bands=True)
    before = cat.predict("hier", items, profiles=("recall", "balanced", "precision"), allow_judge=False)
    cat2 = _catalog(tmp_path)
    after = cat2.predict("hier", items, profiles=("recall", "balanced", "precision"), allow_judge=False)
    for a, b in zip(before, after):
        assert a.artifact_version == b.artifact_version
        for name in ("recall", "balanced", "precision"):
            assert a.for_profile(name).accepted_labels == b.for_profile(name).accepted_labels
            assert a.for_profile(name).gray_stage == b.for_profile(name).gray_stage
    head = json.loads(
        (Path(cat.config.runtime.artifact_dir) / "hier" / before[0].artifact_version / "head.json").read_text()
    )
    assert head["task"] == "cascade"
    assert head["delimiter"] == "/"


def _write_cli_files(tmp_path: Path) -> tuple[Path, Path]:
    cfg = tmp_path / "hc.toml"
    lines = [
        "[runtime]",
        f'artifact_dir = "{(tmp_path / "artifacts").as_posix()}"',
        f'state_dir = "{(tmp_path / "state").as_posix()}"',
        "",
        "[classifiers.hier]",
        'task = "cascade"',
        "labels = [" + ", ".join(json.dumps(x) for x in LABELS) + "]",
        'default_profile = "balanced"',
        'active_profiles = ["recall", "balanced", "precision"]',
        "",
        "[classifiers.hier.profiles.recall]",
        'preset = "recall"',
        "[classifiers.hier.profiles.balanced]",
        'preset = "balanced"',
        "[classifiers.hier.profiles.precision]",
        'preset = "precision"',
        "",
        "[classifiers.hier.encoder]",
        'type = "hash_projection"',
        "dims = 64",
    ]
    cfg.write_text("\n".join(lines) + "\n")
    items, gold = _data()
    data = tmp_path / "rows.jsonl"
    data.write_text(
        "\n".join(json.dumps({"id": it.id, "text": it.text, "labels": g}) for it, g in zip(items, gold)) + "\n"
    )
    return cfg, data


def test_cli_train_predict_eval_dispatch(tmp_path: Path, capsys) -> None:
    cfg, data = _write_cli_files(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "hier", "--input", str(data), "--calibrate", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["version"].startswith("v")
    assert main(["classify", "--config", str(cfg), "--classifier", "hier", "--input", str(data), "--no-judge", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 120
    assert "by_profile" in rows[0]
    assert main(["eval", "--config", str(cfg), "--classifier", "hier", "--input", str(data), "--json"]) == 0
    metrics = json.loads(capsys.readouterr().out)
    assert "coarse_accuracy" in metrics["balanced"]
    assert "fine_accuracy" in metrics["balanced"]


def test_daemon_dispatch_serializes_cascade(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    items, gold = _data()
    cat.train("hier", items, gold)
    server = build_server(cat, host="127.0.0.1", port=0)
    runner = DaemonRunner(server).start()
    try:
        client = DaemonClient(runner.url)
        preds = client.classify("hier", items[:6], profiles=["balanced", "recall"])
        assert len(preds) == 6
        assert all(getattr(p, "task", "") == "cascade" for p in preds)
        assert all("balanced" in p.by_profile for p in preds)
        assert hasattr(preds[0].by_profile["balanced"], "gray_stage")
    finally:
        runner.stop()
