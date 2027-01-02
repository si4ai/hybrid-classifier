"""anomaly task type: normal-only and labeled training, calibration, gray band, save/load, CLI and daemon."""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys

from hybrid_classifier.config import load_config_dict
from hybrid_classifier.daemon import DaemonClient, DaemonRunner, build_server
from hybrid_classifier.models import Item, JudgeVerdict
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks import default_registry, strategy_for
from hybrid_classifier.tasks.anomaly_task import (
    AnomalyHandle,
    AnomalyJudgeContract,
    CentroidAnomalyModel,
    is_anomaly_labels,
)

PROFILES = ("recall", "balanced", "precision")
NORMAL_WORDS = ["invoice", "payment", "receipt", "billing", "account", "statement", "ledger"]
ANOMALY_TEXTS = [
    "quantum banana telescope volcano zebra",
    "xylophone glacier nebula kraken obsidian",
    "marmalade comet walrus fjord pixel tornado",
    "sapphire lantern cactus meteor pudding",
]


def _config(tmp_path: Path, *, judge: bool = False, bands: dict | None = None) -> dict:
    profiles = {}
    for name in PROFILES:
        table: dict = {"preset": name}
        if bands and name in bands:
            table.update(bands[name])
        profiles[name] = table
    judge_cfg = {"adapter": "noop", "mode": "off"}
    if judge:
        judge_cfg = {"adapter": "cli_stdio", "mode": "sync", "command": [sys.executable, str(_judge_script(tmp_path))]}
    return {
        "runtime": {"artifact_dir": str(tmp_path / "artifacts"), "state_dir": str(tmp_path / "state")},
        "classifiers": {
            "det": {
                "task": "anomaly",
                "default_profile": "balanced",
                "active_profiles": list(PROFILES),
                "profiles": profiles,
                "encoder": {"type": "hash_projection", "dims": 64},
                "judge": judge_cfg,
            }
        },
    }


def _judge_script(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "judge.py"
    path.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line:\n"
        "        continue\n"
        "    req = json.loads(line)\n"
        "    text = json.dumps(req).lower()\n"
        "    odd = any(w in text for w in ('xylophone', 'quantum', 'marmalade', 'sapphire', 'borderline'))\n"
        "    print(json.dumps({'item_id': req.get('item_id', ''), 'accepted_labels': ['anomaly'] if odd else ['normal'], 'rejected_labels': []}), flush=True)\n",
        encoding="utf-8",
    )
    return path


def _normal_items(n: int, seed: int = 0) -> list[Item]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        words = rng.choices(NORMAL_WORDS, k=6)
        out.append(Item(id=f"n{seed}-{i}", text=" ".join(words)))
    return out


def _anomaly_items() -> list[Item]:
    return [Item(id=f"a{i}", text=t) for i, t in enumerate(ANOMALY_TEXTS)]


def _catalog(tmp_path: Path, **kw) -> ClassifierCatalog:
    return ClassifierCatalog(load_config_dict(_config(tmp_path, **kw)))


def test_registry_registers_anomaly_and_aliases() -> None:
    reg = default_registry()
    assert "anomaly" in reg.names()
    assert strategy_for("anomaly").name == "anomaly"
    assert strategy_for("outlier").name == "anomaly"
    assert strategy_for("novelty").name == "anomaly"
    assert strategy_for("anomaly").uses_numeric_target() is False
    assert is_anomaly_labels(["OUTLIER"]) and not is_anomaly_labels(["normal"])


def test_normal_only_training_resolves_normals_locally_and_flags_outliers(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    train = _normal_items(80)
    version = cat.train("det", train, [[] for _ in train], calibrate_bands=True)
    assert version.startswith("v")
    normals = _normal_items(30, seed=7)
    outliers = _anomaly_items()
    preds = cat.predict("det", normals + outliers, profiles=PROFILES, allow_judge=True)
    handle = cat.load("det")
    assert isinstance(handle, AnomalyHandle)
    for pred in preds:
        assert pred.task == "anomaly"
        assert 0.0 <= pred.scores["anomaly"] <= 1.0
    normal_scores = [p.scores["anomaly"] for p in preds[: len(normals)]]
    outlier_scores = [p.scores["anomaly"] for p in preds[len(normals) :]]
    assert max(normal_scores) < min(outlier_scores)
    for p in preds[len(normals) :]:
        for prof in PROFILES:
            assert "anomaly" in p.for_profile(prof).accepted_labels
            assert not p.for_profile(prof).escalated
    flagged_normals = sum(
        1 for p in preds[: len(normals)] if "anomaly" in p.for_profile("balanced").accepted_labels
    )
    assert flagged_normals <= 3


def test_labeled_training_evaluation_reports_precision_and_recall(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    normals = _normal_items(60)
    anomalies = _anomaly_items() * 3
    items = normals + anomalies
    gold = [["normal"] for _ in normals] + [["anomaly"] for _ in anomalies]
    cat.train("det", items, gold, calibrate_bands=True)
    _, model, profiles = cat.load("det").load()
    assert model.train_mode == "labeled"
    assert model.anomaly_count == len(anomalies)
    test_items = _normal_items(20, seed=3) + _anomaly_items()
    test_gold = [["normal"] for _ in range(20)] + [["novelty"] for _ in ANOMALY_TEXTS]
    metrics = cat.evaluate("det", test_items, test_gold, profiles=PROFILES)
    for prof in PROFILES:
        m = metrics[prof]
        assert m.recall >= 0.75
        assert m.precision >= 0.5
        assert 0.0 <= m.resolved_locally_pct <= 100.0


def test_presets_order_thresholds_by_precision_recall_tradeoff(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    train = _normal_items(100)
    cat.train("det", train, [["normal"] for _ in train], calibrate_bands=True)
    _, _, profiles = cat.load("det").load()
    r, b, p = (profiles[n].default_band for n in PROFILES)
    assert r.high <= b.high <= p.high
    assert r.low <= b.low <= p.low
    assert r.source.startswith("calibrated")
    assert profiles["recall"].preferred_error == "false_positive"
    assert profiles["precision"].preferred_error == "false_negative"
    # Without a judge, gray items follow the preset fallback: recall flags, precision clears.
    items = _normal_items(40, seed=11) + _anomaly_items()
    preds = cat.predict("det", items, profiles=PROFILES, allow_judge=False)
    counts = {
        prof: sum(1 for pr in preds if "anomaly" in pr.for_profile(prof).accepted_labels) for prof in PROFILES
    }
    assert counts["recall"] >= counts["balanced"] >= counts["precision"] or counts["recall"] >= counts["precision"]


def test_gray_band_escalates_to_judge_only_for_borderline_items(tmp_path: Path) -> None:
    cat = _catalog(tmp_path, judge=True, bands={n: {"low": 0.0, "high": 1.0} for n in PROFILES})
    train = _normal_items(50)
    cat.train("det", train, [[] for _ in train])
    _, _, profiles = cat.load("det").load()
    assert profiles["balanced"].default_band.source == "config"
    items = [Item(id="odd", text="borderline xylophone invoice")]
    preds = cat.predict("det", items, profiles=PROFILES, allow_judge=True)
    for prof in PROFILES:
        dec = preds[0].for_profile(prof)
        assert dec.escalated
        assert "anomaly" in dec.accepted_labels
    off = cat.predict("det", items, profiles=PROFILES, allow_judge=False)
    assert not off[0].for_profile("balanced").escalated
    assert off[0].for_profile("recall").decisions["anomaly"] == "accept"
    assert off[0].for_profile("precision").decisions["anomaly"] == "reject"
    assert off[0].for_profile("balanced").decisions["anomaly"] == "undecided"

    # Clear items outside the band never call the judge.
    narrow = _catalog(tmp_path / "narrow", bands={n: {"low": 0.999999, "high": 1.0} for n in PROFILES})
    narrow.train("det", train, [[] for _ in train])
    clear = narrow.predict("det", _normal_items(5, seed=2), profiles=("balanced",), allow_judge=True)
    assert all(not p.for_profile("balanced").escalated for p in clear)
    assert all(p.for_profile("balanced").decisions["anomaly"] == "reject" for p in clear)


def test_judge_contract_parses_anomaly_verdicts() -> None:
    c = AnomalyJudgeContract()
    assert c.parse_verdict(JudgeVerdict("i", ("anomaly",), (), "j")) is True
    assert c.parse_verdict(JudgeVerdict("i", ("normal",), (), "j")) is False
    assert c.parse_verdict(JudgeVerdict("i", (), ("outlier",), "j")) is False
    assert c.parse_verdict(JudgeVerdict("i", (), (), "j")) is None
    assert c.merge_verdict(False, JudgeVerdict("i", ("novelty",), (), "j"), ("anomaly",)) is True


def test_save_load_round_trip_and_reload_in_new_catalog(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    train = _normal_items(40)
    version = cat.train("det", train, [[] for _ in train], calibrate_bands=True)
    items = _normal_items(5, seed=5) + _anomaly_items()
    before = cat.predict("det", items, profiles=PROFILES, allow_judge=False)
    fresh = _catalog(tmp_path)
    after = fresh.predict("det", items, profiles=PROFILES, allow_judge=False)
    assert [p.scores for p in before] == [p.scores for p in after]
    assert all(p.artifact_version == version for p in after)
    v_dir = tmp_path / "artifacts" / "det" / version
    model = CentroidAnomalyModel.load(v_dir)
    assert model.centroid and model.scale > 0
    manifest = json.loads((v_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task"] == "anomaly"


def _write_cli_files(tmp_path: Path) -> tuple[Path, Path]:
    cfg = _config(tmp_path)
    lines = ["[runtime]"]
    for k, v in cfg["runtime"].items():
        lines.append(f'{k} = "{Path(v).as_posix()}"')
    det = cfg["classifiers"]["det"]
    lines += ['[classifiers.det]', 'task = "anomaly"', 'default_profile = "balanced"',
              'active_profiles = ["recall", "balanced", "precision"]',
              '[classifiers.det.encoder]', 'type = "hash_projection"', 'dims = 64']
    for name in PROFILES:
        lines += [f"[classifiers.det.profiles.{name}]", f'preset = "{name}"']
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    train_path = tmp_path / "train.jsonl"
    train_path.write_text(
        "\n".join(json.dumps({"id": it.id, "text": it.text, "labels": []}) for it in _normal_items(60)) + "\n",
        encoding="utf-8",
    )
    return cfg_path, train_path


def _hc(*args: str) -> subprocess.CompletedProcess:
    import os

    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args, "--json"],
        capture_output=True, text=True, env=env, check=False,
    )


def test_cli_train_predict_eval_dispatch_to_anomaly(tmp_path: Path) -> None:
    cfg_path, train_path = _write_cli_files(tmp_path)
    trained = _hc("train", "--config", str(cfg_path), "--classifier", "det", "--input", str(train_path), "--calibrate-bands")
    assert trained.returncode == 0, trained.stderr
    assert json.loads(trained.stdout)["version"].startswith("v")
    pred = _hc("predict", "--config", str(cfg_path), "--classifier", "det", "--text", ANOMALY_TEXTS[0], "--profile", "balanced")
    assert pred.returncode == 0, pred.stderr
    rows = json.loads(pred.stdout)
    assert "anomaly" in rows[0]["by_profile"]["balanced"]["accepted_labels"]
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        "\n".join(
            [json.dumps({"id": it.id, "text": it.text, "labels": ["normal"]}) for it in _normal_items(10, seed=9)]
            + [json.dumps({"id": it.id, "text": it.text, "labels": ["anomaly"]}) for it in _anomaly_items()]
        ) + "\n",
        encoding="utf-8",
    )
    ev = _hc("train", "--eval-only", "--config", str(cfg_path), "--classifier", "det", "--input", str(eval_path))
    assert ev.returncode == 0, ev.stderr
    metrics = json.loads(ev.stdout)["test_eval"]["by_profile"]
    assert set(metrics) == set(PROFILES)
    assert "recall" in metrics["balanced"] and "precision" in metrics["balanced"]


def test_daemon_serves_anomaly_predictions(tmp_path: Path) -> None:
    cat = _catalog(tmp_path)
    train = _normal_items(60)
    cat.train("det", train, [[] for _ in train], calibrate_bands=True)
    server = build_server(cat, host="127.0.0.1", port=0)
    runner = DaemonRunner(server).start()
    try:
        host, port = server.server_address[:2]
        client = DaemonClient(f"http://{host}:{port}")
        items = _normal_items(3, seed=4) + _anomaly_items()[:1]
        remote = client.predict("det", items, profiles=list(PROFILES), allow_judge=False)
        local = cat.predict("det", items, profiles=PROFILES, allow_judge=False)
        assert len(remote) == len(local)
        for r, l in zip(remote, local):
            assert getattr(r, "task", "anomaly") == "anomaly"
            assert r.item_id == l.item_id
            for prof in PROFILES:
                assert tuple(r.for_profile(prof).accepted_labels) == tuple(l.for_profile(prof).accepted_labels)
        assert "anomaly" in remote[-1].for_profile("balanced").accepted_labels
    finally:
        runner.stop()
