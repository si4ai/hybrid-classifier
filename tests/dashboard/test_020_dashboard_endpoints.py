"""unit and HTTP tests for the read-only hc serve dashboard search, learning-curve, and progress fields."""

from __future__ import annotations

import json
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.daemon import DaemonRunner, build_server
from hybrid_classifier.dashboard.leaderboard import search_rows
from hybrid_classifier.dashboard.learning import (
    diagnose_learning_curve,
    read_learning_curves,
    record_learning_curve,
)
from hybrid_classifier.dashboard.recorder import RunJournal, journal_run, report_progress
from hybrid_classifier.runtime import ClassifierCatalog

CONFIG = """
[runtime]
artifact_dir = "{artifacts}"
state_dir = "{state}"

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "recall"
active_profiles = ["recall", "balanced", "precision"]
preload = true

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64

[classifiers.demo.profiles.recall]
preset = "recall"
low = 0.30
high = 0.55
"""

TRAIN = [
    {"id": "t1", "text": "http api rest endpoint json", "labels": ["layer.api"]},
    {"id": "t2", "text": "fastapi route controller api", "labels": ["layer.api"]},
    {"id": "t3", "text": "react button dom widget ui", "labels": ["layer.ui"]},
    {"id": "t4", "text": "css modal stylesheet view ui", "labels": ["layer.ui"]},
    {"id": "t5", "text": "http route json handler api", "labels": ["layer.api"]},
    {"id": "t6", "text": "button widget css ui view", "labels": ["layer.ui"]},
    {"id": "t7", "text": "rest json api endpoint handler", "labels": ["layer.api"]},
    {"id": "t8", "text": "dom css widget button view", "labels": ["layer.ui"]},
]

ROW_KEYS = {
    "trial_id",
    "rank",
    "is_pareto",
    "encoder",
    "head",
    "profile",
    "hyperparams",
    "objectives",
    "status",
}
NEW_PATHS = ("/api/dashboard/search", "/api/dashboard/learning-curves")


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "hc.toml"
    cfg.write_text(
        CONFIG.format(
            artifacts=(tmp_path / "artifacts").as_posix(),
            state=(tmp_path / "state").as_posix(),
        ),
        encoding="utf-8",
    )
    rows = tmp_path / "train.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in TRAIN), encoding="utf-8")
    return cfg


def _request(url: str, method: str = "GET") -> tuple[int, bytes]:
    req = urlrequest.Request(url, data=b"{}" if method != "GET" else None, method=method)
    try:
        with urlrequest.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urlerror.HTTPError as exc:
        return exc.code, exc.read()


def _json(url: str) -> dict:
    status, body = _request(url)
    assert status == 200, (url, status, body)
    return json.loads(body)


@pytest.fixture
def served(tmp_path: Path):
    cfg = _config(tmp_path)
    from hybrid_classifier.config import load_config

    catalog = ClassifierCatalog(load_config(cfg))
    runner = DaemonRunner(build_server(catalog, port=0, preload=False)).start()
    try:
        yield runner.url, cfg, tmp_path
    finally:
        runner.stop()


def _search(cfg: Path, tmp_path: Path) -> None:
    rc = cli_main(
        ["search", "--config", str(cfg), "--classifier", "demo", "--input", str(tmp_path / "train.jsonl"), "--trials", "3", "--json"]
    )
    assert rc == 0


# --- leaderboard rows -------------------------------------------------------


def _trial(tid: str, f1: float, latency: float, gray: float, status: str = "ok", rung: int = 0) -> dict:
    return {
        "trial_id": tid,
        "config_key": tid,
        "rung": rung,
        "status": status,
        "metrics": {"micro_f1": f1, "latency_ms": latency, "gray_zone_rate": gray},
        "spec": {
            "encoder": {"type": "hash_projection"},
            "head": {"type": "linear"},
            "profile": "balanced",
            "hyperparams": {"l2": 0.01},
        },
    }


def test_search_rows_follow_wall_ui_shape() -> None:
    report = {
        "trials": [
            _trial("a", 0.9, 1.0, 0.1),
            _trial("b", 0.5, 5.0, 0.5),
            _trial("c", 0.0, 0.0, 0.0, status="failed"),
        ],
        "pareto_frontier": [{"trial_id": "a", "rank": 1, "is_frontier": True}],
    }
    rows = search_rows(report)
    board = rows["leaderboard"]
    assert [r["trial_id"] for r in board] == ["a", "b", "c"]
    for row in board:
        assert set(row) == ROW_KEYS
        assert {"micro_f1", "latency_ms", "gray_zone_rate"} <= set(row["objectives"])
    assert board[0]["rank"] == 1 and board[0]["is_pareto"] is True
    assert board[1]["is_pareto"] is False
    assert board[0]["encoder"] == {"type": "hash_projection"}
    assert board[0]["hyperparams"] == {"l2": 0.01}
    assert board[2]["status"] == "failed" and board[2]["rank"] is None
    assert [r["trial_id"] for r in rows["pareto_frontier"]] == ["a"]


# --- search endpoint --------------------------------------------------------


def test_search_endpoint_empty_state(served) -> None:
    url, _, _ = served
    assert _json(url + "/api/dashboard/search") == {
        "run_key": None,
        "leaderboard": [],
        "pareto_frontier": [],
    }
    assert _json(url + "/api/dashboard/search?run_key=missing")["leaderboard"] == []


def test_search_runs_persist_leaderboard_and_pareto(served) -> None:
    url, cfg, tmp_path = served
    _search(cfg, tmp_path)
    runs = _json(url + "/api/dashboard/runs")
    search = next(r for r in runs["recent"] if r["kind"] == "search")
    assert search["leaderboard"], search
    assert isinstance(search["pareto_frontier"], list) and search["pareto_frontier"]
    for row in search["leaderboard"]:
        assert set(row) == ROW_KEYS
    assert all(r["is_pareto"] for r in search["pareto_frontier"])

    latest = _json(url + "/api/dashboard/search")
    assert latest["run_key"] == search["run_key"]
    assert latest["leaderboard"] == search["leaderboard"]
    assert latest["pareto_frontier"] == search["pareto_frontier"]
    by_key = _json(url + "/api/dashboard/search?run_key=" + search["run_key"])
    assert by_key == latest
    missing = _json(url + "/api/dashboard/search?run_key=nope")
    assert missing == {"run_key": None, "leaderboard": [], "pareto_frontier": []}


def test_search_endpoint_defaults_to_most_recent_search(served) -> None:
    url, _, tmp_path = served
    runs_dir = tmp_path / "state" / "dashboard" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for key, finished, tid in (("old", "2026-01-01T00:00:00+00:00", "o1"), ("new", "2026-02-01T00:00:00+00:00", "n1")):
        (runs_dir / f"{key}.json").write_text(
            json.dumps(
                {
                    "run_key": key,
                    "kind": "search",
                    "classifier": "demo",
                    "status": "completed",
                    "finished_at": finished,
                    "leaderboard": [{"trial_id": tid}],
                    "pareto_frontier": [{"trial_id": tid}],
                }
            ),
            encoding="utf-8",
        )
    assert _json(url + "/api/dashboard/search")["run_key"] == "new"
    old = _json(url + "/api/dashboard/search?run_key=old")
    assert old["run_key"] == "old" and old["leaderboard"] == [{"trial_id": "o1"}]


# --- learning curves --------------------------------------------------------


def _points(vals: list[tuple[float, float, float]]) -> list[dict]:
    return [
        {"fraction": f, "n_samples": int(f * 100), "train_f1": tr, "val_f1": va, "gray_zone_rate": 0.1}
        for f, tr, va in vals
    ]


@pytest.mark.parametrize(
    "vals,expected",
    [
        ([(0.25, 0.9, 0.6), (0.5, 0.9, 0.7), (1.0, 0.92, 0.8)], "data_limited"),
        ([(0.25, 0.95, 0.7), (1.0, 0.95, 0.7)], "data_limited"),
        ([(0.25, 0.55, 0.51), (1.0, 0.56, 0.52)], "capacity_limited"),
        ([(0.25, 0.93, 0.9), (1.0, 0.94, 0.91)], "balanced"),
        ([(1.0, 0.9, 0.8)], "insufficient_data"),
        ([], "insufficient_data"),
    ],
)
def test_learning_curve_diagnosis(vals, expected: str) -> None:
    diagnosis, rationale = diagnose_learning_curve(_points(vals))
    assert diagnosis == expected
    assert isinstance(rationale, str) and rationale


def test_learning_curves_endpoint_empty_state(served) -> None:
    url, _, _ = served
    payload = _json(url + "/api/dashboard/learning-curves")
    assert payload["classifier"] is None
    assert payload["diagnosis"] == "insufficient_data"
    assert payload["points"] == []
    assert payload["rationale"]
    named = _json(url + "/api/dashboard/learning-curves?classifier=demo")
    assert named["classifier"] == "demo" and named["diagnosis"] == "insufficient_data"


def test_learning_curves_endpoint_reads_recorded_curves(served) -> None:
    url, _, tmp_path = served
    state = tmp_path / "state"
    record_learning_curve(state, "demo", _points([(1.0, 0.94, 0.91), (0.25, 0.93, 0.9)]))
    record_learning_curve(state, "other", _points([(0.25, 0.5, 0.4), (1.0, 0.9, 0.85)]))
    assert set(read_learning_curves(state)) == {"demo", "other"}

    demo = _json(url + "/api/dashboard/learning-curves?classifier=demo")
    assert demo["classifier"] == "demo"
    assert demo["diagnosis"] == "balanced"
    assert demo["generated_at"] and demo["rationale"]
    assert [p["fraction"] for p in demo["points"]] == [0.25, 1.0]
    assert set(demo["points"][0]) == {"fraction", "n_samples", "train_f1", "val_f1", "gray_zone_rate"}
    assert set(demo["classifiers"]) == {"demo", "other"}

    other = _json(url + "/api/dashboard/learning-curves?classifier=other")
    assert other["diagnosis"] == "data_limited"
    top = _json(url + "/api/dashboard/learning-curves")
    assert top["classifier"] in {"demo", "other"}
    assert {"classifier", "generated_at", "diagnosis", "rationale", "points"} <= set(top)
    unknown = _json(url + "/api/dashboard/learning-curves?classifier=nope")
    assert unknown["diagnosis"] == "insufficient_data" and unknown["points"] == []


# --- active run progress ----------------------------------------------------


def test_update_progress_persists_on_active_marker(served) -> None:
    url, _, tmp_path = served
    state = tmp_path / "state"
    journal = RunJournal(state, kind="train", classifier="demo")
    journal.start()
    active = _json(url + "/api/dashboard/runs")["active"]
    row = next(r for r in active if r["run_key"] == journal.run_key)
    assert "stage" not in row and "progress_pct" not in row

    journal.update_progress(stage="encode", progress_pct=35, stage_detail="encoding 8 items")
    for path in ("/api/dashboard/runs", "/api/dashboard/summary"):
        payload = _json(url + path)
        active = payload["active"] if path.endswith("runs") else payload["runs"]["active"]
        row = next(r for r in active if r["run_key"] == journal.run_key)
        assert row["stage"] == "encode"
        assert row["progress_pct"] == 35
        assert row["stage_detail"] == "encoding 8 items"
    journal.update_progress(stage="train", progress_pct=140)
    row = next(r for r in _json(url + "/api/dashboard/runs")["active"] if r["run_key"] == journal.run_key)
    assert row["progress_pct"] == 100
    journal.finish("completed")
    journal.update_progress(stage="late", progress_pct=1)
    assert not journal.marker.exists()


def test_report_progress_outside_a_run_is_a_noop(tmp_path: Path) -> None:
    report_progress(stage="train", progress_pct=10)
    with journal_run(tmp_path, kind="loop", classifier="demo") as journal:
        assert journal is not None
        report_progress(stage="curate", progress_pct=10, stage_detail="splitting")
        marker = json.loads(journal.marker.read_text(encoding="utf-8"))
        assert marker["stage"] == "curate" and marker["progress_pct"] == 10
    report_progress(stage="after", progress_pct=99)


def _observe_progress(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    seen: list[dict] = []
    original = RunJournal.update_progress

    def spy(self, **kwargs):
        original(self, **kwargs)
        if self.marker.is_file():
            seen.append(json.loads(self.marker.read_text(encoding="utf-8")))

    monkeypatch.setattr(RunJournal, "update_progress", spy)
    return seen


def test_train_loop_and_search_emit_stage_progress(served, monkeypatch: pytest.MonkeyPatch) -> None:
    _, cfg, tmp_path = served
    data = str(tmp_path / "train.jsonl")
    seen = _observe_progress(monkeypatch)

    assert cli_main(["train", "--config", str(cfg), "--classifier", "demo", "--input", data, "--json"]) == 0
    train_stages = [m["stage"] for m in seen if m["kind"] == "train"]
    assert {"load", "encode", "train", "publish"} <= set(train_stages)

    seen.clear()
    assert cli_main(["loop", "run", "--config", str(cfg), "--classifier", "demo", "--input", data, "--json"]) == 0
    loop_stages = [m["stage"] for m in seen if m["kind"] == "loop"]
    assert {"curate", "train", "calibrate", "evaluate", "promote"} <= set(loop_stages)

    seen.clear()
    _search(cfg, tmp_path)
    search_markers = [m for m in seen if m["kind"] == "search"]
    assert any(str(m["stage"]).startswith("trial ") for m in search_markers)
    pcts = [m["progress_pct"] for m in search_markers if m["progress_pct"] is not None]
    assert pcts == sorted(pcts) and pcts[-1] == 100


# --- read-only enforcement --------------------------------------------------


@pytest.mark.parametrize("path", NEW_PATHS)
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_new_dashboard_endpoints_reject_writes(served, path: str, method: str) -> None:
    url, _, tmp_path = served
    state = tmp_path / "state"
    before = sorted(p.name for p in state.rglob("*")) if state.exists() else []
    status, _ = _request(url + path, method)
    assert status in (404, 405, 501), (method, path, status)
    after = sorted(p.name for p in state.rglob("*")) if state.exists() else []
    assert before == after
