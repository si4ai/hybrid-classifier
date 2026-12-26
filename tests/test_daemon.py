"""Integration tests for the optional local HTTP daemon on a real localhost server."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib import error as urlerror
from urllib import request as urlrequest

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.daemon import DaemonClient, DaemonClientError, DaemonRunner, build_server
from hybrid_classifier.daemon.protocol import ProtocolError, parse_classify_request
from hybrid_classifier.models import Item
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

[classifiers.lazy]
labels = ["wake.urgent"]
default_profile = "precision"
active_profiles = ["precision"]
preload = false
"""

TRAIN = [
    {"id": "t1", "text": "http api rest endpoint json", "labels": ["layer.api"]},
    {"id": "t2", "text": "fastapi route controller api", "labels": ["layer.api"]},
    {"id": "t3", "text": "react button dom widget ui", "labels": ["layer.ui"]},
    {"id": "t4", "text": "css modal stylesheet view ui", "labels": ["layer.ui"]},
]


def _setup(tmp_path: Path) -> tuple[Path, ClassifierCatalog]:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        CONFIG.format(
            artifacts=(tmp_path / "artifacts").as_posix(),
            state=(tmp_path / "state").as_posix(),
        ),
        encoding="utf-8",
    )
    from hybrid_classifier.config import load_config

    catalog = ClassifierCatalog(load_config(cfg_path))
    train_path = tmp_path / "train.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in TRAIN) + "\n", encoding="utf-8")
    items, labels = [], []
    from hybrid_classifier.cli.main import _load_jsonl_items

    items, labels = _load_jsonl_items(train_path)
    catalog.train("demo", items, labels)
    return cfg_path, catalog


@pytest.fixture()
def daemon(tmp_path: Path):
    cfg_path, catalog = _setup(tmp_path)
    server = build_server(catalog, host="127.0.0.1", port=0)
    runner = DaemonRunner(server).start()
    try:
        yield cfg_path, catalog, runner
    finally:
        runner.stop()


def test_health_metrics_models(daemon) -> None:
    _, _, runner = daemon
    client = DaemonClient(runner.url)
    health = client.health()
    assert health["status"] == "ok"
    metrics = client.metrics()
    assert "resources" in metrics and "bottleneck" in metrics["resources"]
    assert metrics["daemon"]["requests"] >= 2
    models = client.models()
    by_id = {row["classifier_id"]: row for row in models["classifiers"]}
    assert by_id["demo"]["warm"] is True
    assert by_id["demo"]["artifact_version"] == "v0001"
    assert by_id["lazy"]["warm"] is False
    assert models["warm_count"] == 1
    assert models["encoders"]


def test_classify_matches_in_process_for_concurrent_profiles(daemon) -> None:
    _, catalog, runner = daemon
    client = DaemonClient(runner.url)
    items = [Item(id="q1", text="http api endpoint"), Item(id="q2", text="css ui widget")]
    profiles = ["recall", "balanced", "precision"]
    remote = client.predict("demo", items, profiles=profiles)
    local = catalog.predict("demo", items, profiles=profiles)
    assert [r.item_id for r in remote] == [p.item_id for p in local]
    for r, p in zip(remote, local):
        assert set(r.by_profile) == set(profiles)
        for name in profiles:
            assert list(r.by_profile[name].accepted_labels) == list(
                p.by_profile[name].accepted_labels
            )
        assert r.scores == {k: round(v, 4) for k, v in p.scores.items()}


def test_classify_single_text_and_profile(daemon) -> None:
    _, _, runner = daemon
    req = urlrequest.Request(
        runner.url + "/classify",
        data=json.dumps(
            {"classifier_id": "demo", "text": "fastapi route api", "profile": "precision"}
        ).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urlrequest.urlopen(req, timeout=5) as resp:
        body = json.loads(resp.read())
    assert body["single"] is True
    assert len(body["predictions"]) == 1
    assert list(body["predictions"][0]["by_profile"]) == ["precision"]


def test_classify_errors(daemon) -> None:
    _, _, runner = daemon
    client = DaemonClient(runner.url)
    with pytest.raises(DaemonClientError) as unknown:
        client.classify("missing", [Item(id="x", text="a")])
    assert unknown.value.status == 404
    with pytest.raises(DaemonClientError) as bad_profile:
        client.classify("demo", [Item(id="x", text="a")], profiles=["nope"])
    assert bad_profile.value.status == 404
    req = urlrequest.Request(
        runner.url + "/classify", data=b"{not json", method="POST"
    )
    with pytest.raises(urlerror.HTTPError) as bad_json:
        urlrequest.urlopen(req, timeout=5)
    assert bad_json.value.code == 400
    with pytest.raises(urlerror.HTTPError) as missing:
        urlrequest.urlopen(runner.url + "/nope", timeout=5)
    assert missing.value.code == 404
    with pytest.raises(DaemonClientError):
        DaemonClient("http://127.0.0.1:9", timeout_s=1.0).health()


def test_concurrent_requests(daemon) -> None:
    _, _, runner = daemon
    client = DaemonClient(runner.url)
    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(5):
                preds = client.classify("demo", [Item(id="c", text="api endpoint")])
                assert len(preds) == 1
        except Exception as exc:  # pragma: no cover - reported via errors
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_protocol_validation() -> None:
    with pytest.raises(ProtocolError):
        parse_classify_request({"text": "x"})
    with pytest.raises(ProtocolError):
        parse_classify_request({"classifier_id": "a", "text": "x", "items": []})
    parsed = parse_classify_request(
        {"classifier": "a", "items": ["x", {"id": "b", "text": "y"}], "profiles": "recall,balanced"}
    )
    assert parsed.profiles == ("recall", "balanced")
    assert [i.id for i in parsed.items] == ["req-1", "b"]
    assert parsed.single is False


def test_cli_classify_via_daemon_matches_in_process(
    daemon, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path, _, runner = daemon
    args = ["--config", str(cfg_path), "--classifier", "demo", "--text", "http api endpoint"]
    assert main(["classify", *args, "--profile", "recall", "--profile", "precision", "--json"]) == 0
    local = json.loads(capsys.readouterr().out)
    assert (
        main(
            [
                "classify",
                *args,
                "--profile",
                "recall",
                "--profile",
                "precision",
                "--daemon-url",
                runner.url, "--json"]
        )
        == 0
    )
    remote = json.loads(capsys.readouterr().out)
    assert remote == local


def test_cli_serve_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--host" in out and "--port" in out and "--config" in out


def test_cli_serve_port_in_use_reports_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import socket

    cfg_path, _ = _setup(tmp_path)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        port = holder.getsockname()[1]
        code = main(
            ["serve", "--config", str(cfg_path), "--host", "127.0.0.1", "--port", str(port)]
        )
    captured = capsys.readouterr()
    assert code == 2
    assert "Traceback" not in captured.err
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert "cannot bind hc serve" in payload["error"]
    assert str(port) in payload["error"]
    assert captured.out == ""
