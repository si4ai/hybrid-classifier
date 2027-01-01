"""estimator mode and hc serve artifact integrity tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config.loader import load_config, load_config_dict
from hybrid_classifier.daemon.client import DaemonClient
from hybrid_classifier.daemon.server import DaemonRunner, build_server
from hybrid_classifier.estimators.ridge import RidgeEnsemble, RidgeRegressor
from hybrid_classifier.models import Item, JudgeVerdict
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.telemetry.violations import ManifestHashMismatchError

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _rows(n: int = 60, seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        size = rng.uniform(1, 10)
        depth = rng.uniform(0, 5)
        cost = 3.0 * size + 2.0 * depth + rng.gauss(0, 0.5)
        rows.append(
            {
                "id": f"job-{seed}-{i}",
                "text": f"job size {int(size)} depth {int(depth)} sample {seed}-{i}",
                "cost": round(cost, 3),
                "metadata": {"size": round(size, 3), "depth": round(depth, 3)},
                "group": f"g{seed}-{i}",
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return path


def _config(tmp_path: Path, *, judge_mode: str = "off", extra: str = "") -> Path:
    cfg = tmp_path / "est.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"

[classifiers.job_cost]
task = "estimator"
target = "cost"
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]
preload = true

[classifiers.job_cost.features]
type = "dict_signals"
signal_keys = ["size", "depth"]

[classifiers.job_cost.estimator]
type = "ridge_ensemble"
members = 5

[classifiers.job_cost.profiles.recall]
preset = "recall"

[classifiers.job_cost.profiles.balanced]
preset = "balanced"

[classifiers.job_cost.profiles.precision]
preset = "precision"

[classifiers.job_cost.buckets]
edges = [20.0, 50.0]
labels = ["small", "medium", "large"]

[classifiers.job_cost.judge]
adapter = "noop"
mode = "{judge_mode}"
{extra}
""",
        encoding="utf-8",
    )
    return cfg


def _items(rows: list[dict]) -> list[Item]:
    return [Item(id=r["id"], text=r["text"], metadata=dict(r["metadata"])) for r in rows]


def test_ridge_recovers_linear_signal() -> None:
    rng = random.Random(1)
    xs = [[rng.uniform(-3, 3), rng.uniform(-3, 3)] for _ in range(200)]
    ys = [2.0 * x[0] - 1.0 * x[1] + 5.0 for x in xs]
    model = RidgeRegressor(l2=0.01)
    model.fit(xs, ys)
    assert model.predict_one([1.0, 1.0]) == pytest.approx(6.0, abs=0.05)
    assert model.predict_one([0.0, 0.0]) == pytest.approx(5.0, abs=0.05)


def test_ensemble_is_deterministic_and_roundtrips(tmp_path: Path) -> None:
    rng = random.Random(2)
    xs = [[rng.uniform(0, 1), rng.uniform(0, 1)] for _ in range(40)]
    ys = [x[0] + 2 * x[1] for x in xs]
    a = RidgeEnsemble(members=4, seed=9)
    b = RidgeEnsemble(members=4, seed=9)
    a.fit(xs, ys)
    b.fit(xs, ys)
    assert a.predict_one(xs[0]) == b.predict_one(xs[0])
    a.save(tmp_path)
    loaded = RidgeEnsemble.load(tmp_path)
    assert loaded.predict_one(xs[3]) == pytest.approx(a.predict_one(xs[3]))
    assert loaded.residual_std == pytest.approx(a.residual_std)
    single = RidgeEnsemble(kind="ridge", members=7)
    assert single.members == 1


def test_config_task_and_mode_alias_and_presets() -> None:
    base = {
        "classifiers": {
            "e": {
                "mode": "estimator",
                "default_profile": "balanced",
                "active_profiles": ["recall", "balanced", "precision"],
                "profiles": {"precision": {"preset": "precision", "max_relative_width": 0.9}},
            }
        }
    }
    cfg = load_config_dict(base)
    spec = cfg.classifiers["e"]
    assert spec.is_estimator
    assert spec.estimator_profiles["recall"].max_relative_width == 0.25
    assert spec.estimator_profiles["balanced"].max_relative_width == 0.40
    assert spec.estimator_profiles["precision"].max_relative_width == 0.9
    assert spec.estimator_profiles["precision"].source == "config"
    assert spec.estimator_profiles["recall"].preferred_error == "false_escalation"
    assert spec.estimator_profiles["precision"].preferred_error == "missed_escalation"
    with pytest.raises(ValueError):
        load_config_dict({"classifiers": {"e": {"task": "estimator", "mode": "classifier"}}})
    with pytest.raises(ValueError):
        load_config_dict({"classifiers": {"e": {"task": "oracle"}}})
    # existing classifier configs keep task = classifier.
    plain = load_config(EXAMPLES / "hybrid-classifier.toml")
    assert all(c.task == "classifier" for c in plain.classifiers.values())
    example = load_config(EXAMPLES / "hybrid-estimator.toml")
    assert example.classifiers["job_cost"].is_estimator


def test_library_train_predict_eval_and_manifest_hashes(tmp_path: Path) -> None:
    cfg = load_config(_config(tmp_path))
    catalog = ClassifierCatalog(cfg)
    rows = _rows()
    version = catalog.train_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    assert version == "v0001"
    store = ArtifactStore(cfg.runtime.artifact_dir, "job_cost")
    manifest = store.verify_version(version)
    assert manifest["task"] == "estimator"
    assert set(manifest["files"]) == {"head.json", "profiles.json"}
    assert len(manifest["manifest_sha256"]) == 64

    preds = catalog.predict("job_cost", _items(rows[:5]), profiles=["recall", "precision"])
    assert all(p.task == "estimator" for p in preds)
    for p, r in zip(preds, rows[:5]):
        assert abs(p.value - r["cost"]) < 12.0
        assert p.interval_low <= p.local_value <= p.interval_high
        assert p.by_profile["recall"].bucket in {"small", "medium", "large"}
        # recall escalates at least as often as precision.
        assert p.by_profile["recall"].escalated or not p.by_profile["precision"].escalated

    metrics = catalog.evaluate_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    assert set(metrics) == {"recall", "balanced", "precision"}
    assert metrics["balanced"].r2 > 0.5
    assert metrics["balanced"].mae < 5.0
    assert metrics["recall"].escalation_rate >= metrics["precision"].escalation_rate
    assert metrics["balanced"].bucket_accuracy is not None
    with pytest.raises(ValueError):
        catalog.train("job_cost", _items(rows), [["x"]] * len(rows))


def test_tampered_estimator_artifact_fails_closed(tmp_path: Path) -> None:
    cfg = load_config(_config(tmp_path))
    catalog = ClassifierCatalog(cfg)
    rows = _rows()
    catalog.train_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    catalog.predict("job_cost", _items(rows[:2]))
    head = Path(cfg.runtime.artifact_dir) / "job_cost" / "v0001" / "head.json"
    payload = json.loads(head.read_text())
    payload["models"][0]["bias"] += 100.0
    head.write_text(json.dumps(payload))
    with pytest.raises(ManifestHashMismatchError):
        catalog.predict("job_cost", _items(rows[:2]))


class _EstimateJudge:
    judge_id = "estimate-stub"

    def __init__(self) -> None:
        self.calls = 0

    def judge(self, requests):
        self.calls += len(requests)
        return [
            JudgeVerdict(
                item_id=r.item_id,
                accepted_labels=(),
                rejected_labels=(),
                judge_id=self.judge_id,
                notes="estimate=42.5",
            )
            for r in requests
        ]


def test_gray_zone_escalates_to_judge_once_per_item(tmp_path: Path) -> None:
    cfg = load_config(_config(tmp_path, judge_mode="sync"))
    catalog = ClassifierCatalog(cfg)
    rows = _rows()
    catalog.train_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    judge = _EstimateJudge()
    catalog.set_judge("job_cost", judge)
    far = [Item(id="far", text="totally different extrapolation", metadata={"size": 500.0, "depth": 90.0})]
    preds = catalog.predict("job_cost", far, profiles=["recall", "balanced", "precision"])
    p = preds[0]
    assert all(d.gray for d in p.by_profile.values())
    assert "out_of_range" in p.by_profile["balanced"].reasons
    assert judge.calls == 1
    assert p.judge_value == 42.5
    assert p.value == 42.5
    assert p.escalation_status == "judged"
    assert p.by_profile["balanced"].source == "judge"
    # allow_judge=False keeps the local estimate.
    local = catalog.predict("job_cost", far, profiles=["balanced"], allow_judge=False)[0]
    assert local.value == local.local_value
    assert local.escalation_status == "unescalated:judge_off"


def test_cli_end_to_end_train_predict_eval_loop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _config(tmp_path)
    data = _write_jsonl(tmp_path / "train.jsonl", _rows(80))
    heldout = _write_jsonl(tmp_path / "heldout.jsonl", _rows(20, seed=11))
    assert main(["train", "--config", str(cfg), "--classifier", "job_cost", "--input", str(data), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["task"] == "estimator" and out["version"] == "v0001"

    assert (
        main(
            [
                "predict",
                "--config",
                str(cfg),
                "--classifier",
                "job_cost",
                "--input",
                str(heldout),
                "--profile",
                "balanced", "--json"]
        )
        == 0
    )
    preds = json.loads(capsys.readouterr().out)
    assert len(preds) == 20 and preds[0]["task"] == "estimator"
    assert "value" in preds[0] and "balanced" in preds[0]["by_profile"]

    assert main(["eval", "--config", str(cfg), "--classifier", "job_cost", "--input", str(heldout), "--json"]) == 0
    metrics = json.loads(capsys.readouterr().out)
    for key in ("mae", "rmse", "r2", "escalation_rate"):
        assert key in metrics["balanced"]
    assert math.isfinite(metrics["balanced"]["rmse"])

    code = main(
        [
            "loop",
            "run",
            "--config",
            str(cfg),
            "--classifier",
            "job_cost",
            "--input",
            str(data),
            "--heldout",
            str(heldout), "--json"]
    )
    assert code == 0
    loop = json.loads(capsys.readouterr().out)
    assert loop["task"] == "estimator"
    assert loop["decision"] in {"promote", "reject"}
    assert loop["gate"]["metric"] == "mae"

    bad = _write_jsonl(tmp_path / "bad.jsonl", [{"id": "x", "text": "no target"}])
    assert main(["train", "--config", str(cfg), "--classifier", "job_cost", "--input", str(bad), "--json"]) == 2
    assert "target" in capsys.readouterr().err


def test_daemon_serves_estimator_and_cli_daemon_url(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = _config(tmp_path)
    cfg = load_config(cfg_path)
    rows = _rows()
    ClassifierCatalog(cfg).train_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    server = build_server(ClassifierCatalog(load_config(cfg_path)), host="127.0.0.1", port=0)
    with DaemonRunner(server) as runner:
        client = DaemonClient(runner.url)
        preds = client.predict("job_cost", _items(rows[:3]), profiles=["balanced"])
        assert preds and all(p["task"] == "estimator" for p in preds)
        assert (
            main(
                [
                    "classify",
                    "--config",
                    str(cfg_path),
                    "--classifier",
                    "job_cost",
                    "--text",
                    "job size 3 depth 1",
                    "--daemon-url",
                    runner.url, "--json"]
            )
            == 0
        )
        out = json.loads(capsys.readouterr().out)
        assert out[0]["task"] == "estimator"


def _classifier_setup(tmp_path: Path) -> tuple[Path, Path]:
    cfg = tmp_path / "clf.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"

[classifiers.demo]
labels = ["a", "b"]
default_profile = "balanced"
preload = true

[classifiers.demo.profiles.balanced]
preset = "balanced"
""",
        encoding="utf-8",
    )
    rows = []
    for i in range(20):
        rows.append({"id": f"a{i}", "text": f"alpha apple apricot {i}", "labels": ["a"]})
        rows.append({"id": f"b{i}", "text": f"beta berry banana {i}", "labels": ["b"]})
    return cfg, _write_jsonl(tmp_path / "clf.jsonl", rows)


def _tamper(path: Path) -> None:
    payload = json.loads(path.read_text())
    payload["biases"] = {k: v + 3.0 for k, v in payload["biases"].items()}
    path.write_text(json.dumps(payload))


def test_serve_startup_on_tampered_artifact_exits_cleanly(tmp_path: Path) -> None:
    cfg, data = _classifier_setup(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--json"]) == 0
    _tamper(tmp_path / "artifacts" / "demo" / "v0001" / "head.json")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hybrid_classifier.cli.main",
            "serve",
            "--config",
            str(cfg),
            "--port",
            "0",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 2
    assert "most recent call last" not in proc.stderr
    err = json.loads(proc.stderr.strip().splitlines()[-1])
    assert err["code"] == "manifest_hash_mismatch"
    assert "artifact integrity check failed" in err["error"]


def test_running_serve_reverifies_cached_version(tmp_path: Path) -> None:
    cfg, data = _classifier_setup(tmp_path)
    assert main(["train", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--json"]) == 0
    catalog = ClassifierCatalog(load_config(cfg))
    server = build_server(catalog, host="127.0.0.1", port=0)
    with DaemonRunner(server) as runner:
        client = DaemonClient(runner.url)
        assert client.predict("demo", [Item(id="q", text="alpha apple")])
        _tamper(tmp_path / "artifacts" / "demo" / "v0001" / "head.json")
        with pytest.raises(Exception) as info:
            client.predict("demo", [Item(id="q", text="alpha apple")])
        assert "hash mismatch" in str(info.value) or "manifest" in str(info.value)
        req = urllib.request.Request(
            runner.url + "/classify",
            data=json.dumps({"classifier_id": "demo", "text": "alpha apple"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_info:
            urllib.request.urlopen(req, timeout=10)
        assert http_info.value.code == 500
        body = json.loads(http_info.value.read().decode())
        assert body["error"]["code"] == "artifact_integrity"


def test_single_ridge_width_escalation_uses_leave_one_out_spread(tmp_path: Path) -> None:
    cfg_path = _config(tmp_path)
    text = cfg_path.read_text(encoding="utf-8").replace(
        'type = "ridge_ensemble"', 'type = "ridge"'
    )
    cfg_path.write_text(text, encoding="utf-8")
    cfg = load_config(cfg_path)
    catalog = ClassifierCatalog(cfg)
    rows = [json.loads(line) for line in (EXAMPLES / "job_cost.estimator.jsonl").read_text().splitlines()]
    catalog.train_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    preds = catalog.predict(
        "job_cost", _items(rows), profiles=["recall", "balanced", "precision"], allow_judge=False
    )
    # the single ridge in-sample residual gave a constant relative width of about
    # 0.018, below every preset limit, so width-based escalation never fired.
    assert all(p.disagreement == 0.0 for p in preds)
    assert all(p.relative_width > 0.25 for p in preds)
    wide = {
        name: sum(
            1
            for p in preds
            if "wide_interval" in p.by_profile[name].reasons
        )
        for name in ("recall", "balanced", "precision")
    }
    assert wide["recall"] > 0
    assert wide["recall"] >= wide["balanced"] >= wide["precision"]


def test_judged_value_replaces_only_gray_profiles(tmp_path: Path) -> None:
    cfg = load_config(_config(tmp_path, judge_mode="sync"))
    catalog = ClassifierCatalog(cfg)
    rows = [json.loads(line) for line in (EXAMPLES / "job_cost.estimator.jsonl").read_text().splitlines()]
    catalog.train_estimator("job_cost", _items(rows), [r["cost"] for r in rows])
    judge = _EstimateJudge()
    catalog.set_judge("job_cost", judge)
    profiles = ["recall", "balanced", "precision"]
    preds = catalog.predict("job_cost", _items(rows), profiles=profiles)
    mixed = [
        p
        for p in preds
        if any(d.gray for d in p.by_profile.values())
        and not all(d.gray for d in p.by_profile.values())
    ]
    assert mixed, "expected items gray under some but not all profiles"
    # one judge call per gray item, never once per profile.
    gray_items = sum(1 for p in preds if any(d.gray for d in p.by_profile.values()))
    assert judge.calls == gray_items
    for p in mixed:
        assert p.judge_value == 42.5
        for d in p.by_profile.values():
            if d.gray:
                assert d.source == "judge" and d.value == 42.5
            else:
                assert d.source == "local" and d.value == p.local_value
        # default profile is balanced: the top-level value follows it.
        assert p.value == p.by_profile["balanced"].value
    assert any(not p.by_profile["balanced"].gray and p.value == p.local_value for p in mixed)


def test_loop_eval_reports_bucket_accuracy_and_coverage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _config(tmp_path)
    data = _write_jsonl(tmp_path / "train.jsonl", _rows(80))
    heldout_rows = _rows(20, seed=11)
    heldout = _write_jsonl(tmp_path / "heldout.jsonl", heldout_rows)
    base = ["--config", str(cfg), "--classifier", "job_cost"]
    assert main(["loop", "run", *base, "--input", str(data), "--heldout", str(heldout), "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert main(["loop", "run", *base, "--input", str(data), "--heldout", str(heldout), "--json"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["incumbent_eval"] is not None
    for result in (first, second):
        for key in ("candidate_eval", "incumbent_eval"):
            ev = result[key]
            if ev is None:
                continue
            assert ev["bucket_accuracy"] is not None
            assert 0.0 <= ev["bucket_accuracy"] <= 1.0
            assert ev["interval_coverage"] > 0.0
    # bucket accuracy matches hc eval on the same held-out rows for the promoted model.
    assert main(["eval", *base, "--input", str(heldout), "--profile", "balanced", "--json"]) == 0
    metrics = json.loads(capsys.readouterr().out)
    if second["decision"] == "promote":
        assert second["candidate_eval"]["bucket_accuracy"] == metrics["balanced"]["bucket_accuracy"]
    else:
        assert second["incumbent_eval"]["bucket_accuracy"] == metrics["balanced"]["bucket_accuracy"]
