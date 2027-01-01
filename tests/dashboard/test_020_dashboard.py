"""unit and HTTP integration tests for the hc serve live operations dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import re
from urllib import error as urlerror
from urllib import request as urlrequest

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.daemon import DaemonRunner, build_server
from hybrid_classifier.dashboard.api import DashboardRoutes
from hybrid_classifier.dashboard.recorder import RunJournal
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
]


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


def _get(url: str) -> tuple[int, str, bytes]:
    try:
        with urlrequest.urlopen(url, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urlerror.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


def _post(url: str, payload: dict[str, object]) -> int:
    req = urlrequest.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urlrequest.urlopen(req, timeout=10) as resp:
        return resp.status


@pytest.fixture
def served(tmp_path: Path):
    cfg = _config(tmp_path)
    assert cli_main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(tmp_path / "train.jsonl"), "--json"]) == 0
    from hybrid_classifier.config import load_config

    catalog = ClassifierCatalog(load_config(cfg))
    runner = DaemonRunner(build_server(catalog, port=0)).start()
    try:
        yield runner.url, cfg, tmp_path
    finally:
        runner.stop()


def test_dashboard_html_is_self_contained_and_ascii(served) -> None:
    url, _, _ = served
    status, ctype, body = _get(url + "/dashboard")
    assert status == 200
    assert ctype.startswith("text/html")
    text = body.decode("ascii")
    assert "<title>hc serve dashboard</title>" in text
    assert "/api/dashboard/summary" in text and "setInterval(refresh" in text
    assert not re.search(r"(src|href)=\"(https?:)?//", text)
    assert "cdn" not in text.lower()
    assert _get(url + "/dashboard/")[0] == 200


@pytest.mark.parametrize(
    "path", ["/api/dashboard/summary", "/api/dashboard/runs", "/api/dashboard/resources"]
)
def test_dashboard_json_endpoints(served, path: str) -> None:
    url, _, _ = served
    status, ctype, body = _get(url + path)
    assert status == 200
    assert ctype == "application/json"
    payload = json.loads(body)
    assert isinstance(payload, dict)
    body.decode("ascii")


def test_summary_shows_presets_runs_predictions_and_resources(served) -> None:
    url, cfg, tmp_path = served
    assert cli_main(["loop", "run", "--config", str(cfg), "--classifier", "demo", "--input", str(tmp_path / "train.jsonl"), "--json"]) == 0
    assert _post(url + "/classify", {"classifier_id": "demo", "items": [{"id": "q", "text": "http api json"}]}) == 200
    summary = json.loads(_get(url + "/api/dashboard/summary")[2])
    demo = next(c for c in summary["classifiers"] if c["classifier"] == "demo")
    recall = next(p for p in demo["profiles"] if p["profile"] == "recall")
    assert recall["preset"] == "recall"
    assert recall["low"] == 0.30 and recall["high"] == 0.55
    assert "preferred_error" in recall and "gray_fallback" in recall
    kinds = {r["kind"] for r in summary["runs"]["recent"]}
    assert {"train", "loop"} <= kinds
    assert summary["predictions"]["total_predictions"] == 1
    prof = summary["predictions"]["classifiers"]["demo"]["profiles"]
    assert prof and all("gray_zone_rate" in p and "escalation_rate" in p for p in prof.values())
    assert "bottleneck" in summary["resources"]
    assert summary["bottleneck"] == summary["resources"]["bottleneck"]


def test_runs_lists_search_best_recipe_and_active_marker(served) -> None:
    url, cfg, tmp_path = served
    rc = cli_main(
        ["search", "--config", str(cfg), "--classifier", "demo", "--input", str(tmp_path / "train.jsonl"), "--trials", "2", "--json"]
    )
    assert rc == 0
    runs = json.loads(_get(url + "/api/dashboard/runs")[2])
    search = next(r for r in runs["recent"] if r["kind"] == "search")
    assert search["status"] == "completed"
    assert search["best_recipe"]
    assert "bottleneck" in search

    journal = RunJournal(tmp_path / "state", kind="loop", classifier="demo")
    journal.start()
    runs = json.loads(_get(url + "/api/dashboard/runs")[2])
    assert any(r["run_key"] == journal.run_key and r["status"] == "running" for r in runs["active"])
    journal.finish("completed")
    runs = json.loads(_get(url + "/api/dashboard/runs")[2])
    assert not any(r["run_key"] == journal.run_key for r in runs["active"])


def test_interrupted_run_marker_is_reported(served) -> None:
    url, _, tmp_path = served
    active = tmp_path / "state" / "dashboard" / "active"
    active.mkdir(parents=True, exist_ok=True)
    (active / "dead.json").write_text(
        json.dumps({"run_key": "dead", "kind": "train", "classifier": "demo", "pid": 2**22 + 12345, "status": "running"}),
        encoding="utf-8",
    )
    runs = json.loads(_get(url + "/api/dashboard/runs")[2])
    assert any(r["run_key"] == "dead" and r["status"] == "interrupted" for r in runs["recent"])


def test_existing_routes_unchanged_and_dashboard_is_read_only(served) -> None:
    url, _, _ = served
    for path in ("/health", "/metrics", "/models"):
        assert _get(url + path)[0] == 200
    assert _get(url + "/api/dashboard/unknown")[0] == 404
    req = urlrequest.Request(url + "/api/dashboard/summary", data=b"{}", method="POST")
    with pytest.raises(urlerror.HTTPError) as exc:
        urlrequest.urlopen(req, timeout=10)
    assert exc.value.code == 404


def test_route_table_paths() -> None:
    assert DashboardRoutes.paths() == (
        "/dashboard",
        "/api/dashboard/summary",
        "/api/dashboard/runs",
        "/api/dashboard/resources",
        "/api/dashboard/search",
        "/api/dashboard/learning-curves",
        "/api/dashboard/loops",
        "/api/dashboard/token-efficiency",
    )
