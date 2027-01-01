"""regression tests for the rco_concepts and mill_topics dogfood findings on 0.2.0.

covers band-calibration profile ordering, automatic learning-curve recording,
miner path resolution and missing miner files, hc predict escalation logs, and
the file_queue poll_timeout_s setting.
"""

from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path
from urllib import request as urlrequest

import pytest

from hybrid_classifier.calibration.bands import BandCalibrator, _score_threshold
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.config.presets import BUILTIN_PRESETS
from hybrid_classifier.dashboard.learning import learning_dir, read_learning_curves
from hybrid_classifier.miners.escalation_log import EscalationLogMiner
from hybrid_classifier.models import OperatingProfile


def _profile(preset: str) -> OperatingProfile:
    fallback = {"recall": "accept", "balanced": "undecided", "precision": "reject"}[preset]
    return OperatingProfile(
        name=preset,
        preset=preset,
        default_band=BUILTIN_PRESETS[preset].default_band,
        gray_fallback=fallback,
    )


def _accept_threshold(band, preset: str) -> float:
    # recall accepts gray (decides at low); balanced and precision decide at high.
    return band.low if preset == "recall" else band.high


def _bands(scores, gold):
    cal = BandCalibrator()
    return {p: cal.calibrate_band(scores, gold, _profile(p)) for p in ("recall", "balanced", "precision")}


def _weak_multilabel(seed: int = 7, n: int = 240, k: int = 20):
    rng = random.Random(seed)
    labels = [f"c{i}" for i in range(k)]
    scores, gold = [], []
    for _ in range(n):
        on = [lab for lab in labels if rng.random() < 0.08]
        row = {}
        for lab in labels:
            row[lab] = min(0.95, max(0.01, rng.gauss(0.42 if lab in on else 0.22, 0.12)))
        scores.append(row)
        gold.append(on)
    return scores, gold


def _separable(seed: int = 3, n: int = 200):
    rng = random.Random(seed)
    scores, gold = [], []
    for _ in range(n):
        pos = rng.random() < 0.5
        scores.append({"pos": min(0.99, max(0.01, rng.gauss(0.75 if pos else 0.25, 0.12)))})
        gold.append(["pos"] if pos else [])
    return scores, gold


@pytest.mark.parametrize("dataset", ["weak_multilabel", "separable"])
def test_calibrated_profiles_keep_recall_balanced_precision_order(dataset: str) -> None:
    scores, gold = _weak_multilabel() if dataset == "weak_multilabel" else _separable()
    bands = _bands(scores, gold)
    t = {p: _accept_threshold(b, p) for p, b in bands.items()}
    assert t["recall"] <= t["balanced"] <= t["precision"], t
    _, rec_r, _ = _score_threshold(scores, gold, t["recall"])
    prec_p, rec_p, _ = _score_threshold(scores, gold, t["precision"])
    prec_r, _, _ = _score_threshold(scores, gold, t["recall"])
    assert rec_r >= rec_p
    assert prec_p >= prec_r


def test_weak_multilabel_floors_no_longer_invert_profiles() -> None:
    scores, gold = _weak_multilabel()
    bands = _bands(scores, gold)
    # the recall profile must not sit in the high-threshold region that crushed recall.
    assert _accept_threshold(bands["recall"], "recall") <= _accept_threshold(bands["precision"], "precision")
    _, rec_r, _ = _score_threshold(scores, gold, bands["recall"].low)
    assert rec_r >= 0.5


def _write_cfg(tmp_path: Path, extra: str = "", judge: str = "") -> Path:
    cfg = tmp_path / "hc.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "recall"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64

[classifiers.demo.profiles.recall]
preset = "recall"
low = 0.30
high = 0.55

[classifiers.demo.profiles.balanced]
preset = "balanced"
low = 0.40
high = 0.65

[classifiers.demo.profiles.precision]
preset = "precision"
low = 0.55
high = 0.80
{judge}
{extra}
""",
        encoding="utf-8",
    )
    return cfg


TRAIN = [
    {"id": "t1", "text": "http api rest endpoint json", "labels": ["layer.api"]},
    {"id": "t2", "text": "fastapi route controller api", "labels": ["layer.api"]},
    {"id": "t3", "text": "react button dom widget ui", "labels": ["layer.ui"]},
    {"id": "t4", "text": "css modal stylesheet view ui", "labels": ["layer.ui"]},
    {"id": "t5", "text": "http route json handler api", "labels": ["layer.api"]},
    {"id": "t6", "text": "button widget css ui view", "labels": ["layer.ui"]},
    {"id": "t7", "text": "rest json api endpoint handler", "labels": ["layer.api"]},
    {"id": "t8", "text": "dom css widget button view", "labels": ["layer.ui"]},
    {"id": "t9", "text": "api json route endpoint", "labels": ["layer.api"]},
    {"id": "t10", "text": "widget css button dom", "labels": ["layer.ui"]},
]


def _rows(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_train_records_learning_curve_served_by_dashboard(tmp_path: Path, capsys) -> None:
    from hybrid_classifier.daemon import DaemonRunner, build_server
    from hybrid_classifier.runtime import ClassifierCatalog

    cfg = _write_cfg(tmp_path)
    train = _rows(tmp_path / "train.jsonl", TRAIN)
    assert cli_main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(train), "--calibrate-bands", "--json"]) == 0
    capsys.readouterr()
    path = learning_dir(tmp_path / "state") / "demo.json"
    assert path.is_file()
    rec = read_learning_curves(tmp_path / "state")["demo"]
    assert rec["points"] and rec["points"][-1]["n_samples"] == len(TRAIN)
    assert rec["points"][-1]["source"] == "train"
    assert rec["points"][-1]["train_f1"] is not None

    catalog = ClassifierCatalog(load_config(cfg))
    runner = DaemonRunner(build_server(catalog, port=0, preload=False)).start()
    try:
        with urlrequest.urlopen(runner.url + "/api/dashboard/learning-curves?classifier=demo", timeout=10) as resp:
            payload = json.loads(resp.read())
    finally:
        runner.stop()
    assert payload["classifier"] == "demo"
    assert payload["points"]


def test_loop_records_learning_curve_point(tmp_path: Path, capsys) -> None:
    cfg = _write_cfg(tmp_path)
    train = _rows(tmp_path / "train.jsonl", TRAIN)
    held = _rows(tmp_path / "held.jsonl", [
        {"id": "h1", "text": "json api endpoint", "labels": ["layer.api"]},
        {"id": "h2", "text": "css widget view", "labels": ["layer.ui"]},
        {"id": "h3", "text": "rest route handler", "labels": ["layer.api"]},
        {"id": "h4", "text": "button dom modal", "labels": ["layer.ui"]},
    ])
    rc = cli_main(["loop", "run", "--config", str(cfg), "--classifier", "demo", "--input", str(train), "--heldout", str(held), "--json"])
    capsys.readouterr()
    assert rc == 0
    rec = read_learning_curves(tmp_path / "state")["demo"]
    loop_points = [p for p in rec["points"] if p.get("source") == "loop"]
    assert loop_points
    assert loop_points[-1]["val_f1"] is not None


def test_search_records_learning_curve_points(tmp_path: Path, capsys) -> None:
    cfg = _write_cfg(tmp_path)
    train = _rows(tmp_path / "train.jsonl", TRAIN)
    rc = cli_main(["search", "--config", str(cfg), "--classifier", "demo", "--input", str(train), "--trials", "2", "--json"])
    capsys.readouterr()
    assert rc == 0
    rec = read_learning_curves(tmp_path / "state")["demo"]
    search_points = [p for p in rec["points"] if p.get("source") == "search"]
    assert search_points
    assert all(p.get("trial") for p in search_points)


def test_relative_miner_path_falls_back_to_cwd(tmp_path: Path, monkeypatch) -> None:
    conf = tmp_path / "conf"
    conf.mkdir()
    cfg = _write_cfg(conf, extra='\n[[classifiers.demo.miners]]\ntype = "escalation_log"\npath = "mined/escalations.jsonl"\n')
    work = tmp_path / "work"
    (work / "mined").mkdir(parents=True)
    (work / "mined" / "escalations.jsonl").write_text("", encoding="utf-8")
    monkeypatch.chdir(work)
    loaded = load_config(cfg)
    assert Path(loaded.classifiers["demo"].miners[0].path) == (work / "mined" / "escalations.jsonl").resolve()


def test_relative_miner_path_prefers_config_directory(tmp_path: Path, monkeypatch) -> None:
    conf = tmp_path / "conf"
    (conf / "mined").mkdir(parents=True)
    (conf / "mined" / "escalations.jsonl").write_text("", encoding="utf-8")
    cfg = _write_cfg(conf, extra='\n[[classifiers.demo.miners]]\ntype = "escalation_log"\npath = "mined/escalations.jsonl"\n')
    work = tmp_path / "work"
    (work / "mined").mkdir(parents=True)
    (work / "mined" / "escalations.jsonl").write_text("", encoding="utf-8")
    monkeypatch.chdir(work)
    loaded = load_config(cfg)
    assert Path(loaded.classifiers["demo"].miners[0].path) == conf / "mined" / "escalations.jsonl"


def test_missing_configured_miner_mines_zero_rows(tmp_path: Path, capsys) -> None:
    cfg = _write_cfg(tmp_path, extra='\n[[classifiers.demo.miners]]\ntype = "escalation_log"\npath = "mined/none.jsonl"\n')
    train = _rows(tmp_path / "train.jsonl", TRAIN)
    held = _rows(tmp_path / "held.jsonl", [
        {"id": "h1", "text": "json api endpoint", "labels": ["layer.api"]},
        {"id": "h2", "text": "css widget view", "labels": ["layer.ui"]},
    ])
    with pytest.warns(UserWarning, match="mining 0 rows"):
        rc = cli_main(["loop", "run", "--config", str(cfg), "--classifier", "demo", "--input", str(train), "--heldout", str(held), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["split"]["mined_items"] == 0


def test_predict_writes_escalation_log_miners_can_read(tmp_path: Path, capsys) -> None:
    judge = """
[classifiers.demo.judge]
adapter = "noop"
mode = "off"
"""
    cfg = _write_cfg(tmp_path, judge=judge)
    train = _rows(tmp_path / "train.jsonl", TRAIN)
    assert cli_main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(train), "--json"]) == 0
    capsys.readouterr()
    pool = _rows(tmp_path / "pool.jsonl", [
        {"id": "p1", "text": "api widget json button", "labels": ["layer.api"]},
        {"id": "p2", "text": "route css endpoint dom", "labels": ["layer.ui"]},
        {"id": "p3", "text": "http handler rest", "labels": ["layer.api"]},
    ])
    log = tmp_path / "mined" / "escalations.jsonl"
    rc = cli_main([
        "predict", "--config", str(cfg), "--classifier", "demo", "--input", str(pool),
        "--threshold-low", "0.0", "--threshold-high", "0.99",
        "--escalation-log", str(log), "--json"])
    capsys.readouterr()
    assert rc == 0
    assert log.is_file()
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    for row in rows:
        assert row["text"]
        assert row["escalated"] is True
        assert "item_id" in row
    mined = EscalationLogMiner(log, classifier="demo", only_escalated=True, require_verdict=False).mine_items()
    assert len(mined) == len(rows)


def test_file_queue_poll_timeout_loaded_from_config(tmp_path: Path) -> None:
    judge = """
[classifiers.demo.judge]
adapter = "file_queue"
mode = "sync"
queue_dir = "q"
poll_timeout_s = 1.5
"""
    cfg = _write_cfg(tmp_path, judge=judge)
    loaded = load_config(cfg)
    assert loaded.classifiers["demo"].judge.poll_timeout_s == 1.5
    default = load_config(_write_cfg(tmp_path / "d" if (tmp_path / "d").mkdir() is None else tmp_path))
    assert default.classifiers["demo"].judge.poll_timeout_s == 0.0


def test_file_queue_poll_timeout_waits_for_verdict(tmp_path: Path) -> None:
    from hybrid_classifier.judges.file_queue import FileQueueJudge
    from hybrid_classifier.models import JudgeRequest

    judge = FileQueueJudge(tmp_path / "q", poll_timeout_s=2.0, poll_interval_s=0.02)
    req = JudgeRequest(
        classifier="demo",
        item_id="x1",
        text="hello",
        candidate_labels=("a",),
        scores={"a": 0.5},
        profiles=("recall",),
        metadata={},
    )

    def answer() -> None:
        time.sleep(0.2)
        vdir = tmp_path / "q" / "verdicts"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "demo__x1.json").write_text(json.dumps({"accepted_labels": ["a"], "rejected_labels": []}), encoding="utf-8")

    thread = threading.Thread(target=answer)
    thread.start()
    result = judge._send_one(req)
    thread.join()
    assert result.verdicts and result.verdicts[0].accepted_labels == ("a",)

    fast = FileQueueJudge(tmp_path / "q2", poll_timeout_s=0.0)
    result2 = fast._send_one(req)
    assert result2.verdicts == ()
