"""Tests for unified hc ledger (status, record, run, eval-suite, shadow) and 0.4.0 docs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.ledger import runner
from hybrid_classifier.ledger.runner import EXIT_OK, EXIT_PAUSED, EXIT_THROTTLED, run_ledger_waves
from hybrid_classifier.ledger.store import LedgerError, record_wave


def _make_artifact(root: Path, classifier: str = "demo_clf", version: str = "v0001") -> Path:
    v_dir = root / classifier / version
    v_dir.mkdir(parents=True, exist_ok=True)
    head = {
        "type": "linear_logistic",
        "dims": 4,
        "labels": ["pos"],
        "weights": {"pos": [1.5, -1.0, 0.75, -0.5]},
        "biases": {"pos": 0.1},
    }
    profiles = {
        "balanced": {
            "default_band": {"low": 0.3, "high": 0.7},
            "preferred_error": "balanced",
        }
    }
    manifest = {"classifier": classifier, "version": version}
    (v_dir / "head.json").write_text(json.dumps(head), encoding="utf-8")
    (v_dir / "profiles.json").write_text(json.dumps(profiles), encoding="utf-8")
    (v_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return v_dir


def test_ledger_record_collate_hash_verification_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger_path = tmp_path / "ledger.json"
    test_file = tmp_path / "test.jsonl"
    test_file.write_text('{"id":"1","text":"hello","label":"pos"}\n', encoding="utf-8")
    test_sha = hashlib.sha256(test_file.read_bytes()).hexdigest()

    collate_dir = tmp_path / "waves"
    collate_dir.mkdir()
    (collate_dir / "host_a.json").write_text(
        json.dumps(
            {
                "cycle_id": "cycle_1_cpu",
                "host": "host_a",
                "primary_metric": "micro_f1",
                "heldout_score": 0.88,
                "delta_vs_baseline": 0.04,
                "n_test": 100,
                "latency_ms_p50": 0.35,
                "artifact_bytes": 4096,
                "hardware_target": "cpu-fp32",
                "test_sha256": test_sha,
                "gates_passed": True,
            }
        ),
        encoding="utf-8",
    )
    (collate_dir / "host_b.json").write_text(
        json.dumps(
            {
                "cycle_id": "cycle_1_gpu",
                "host": "host_b",
                "primary_metric": "micro_f1",
                "heldout_score": 0.86,
                "delta_vs_baseline": 0.02,
                "n_test": 100,
                "hardware_target": "gpu-fp32",
                "test_sha256": test_sha,
                "gates_passed": True,
            }
        ),
        encoding="utf-8",
    )

    rc = hc_main(
        [
            "ledger",
            "record",
            "--ledger",
            str(ledger_path),
            "--classifier",
            "alpha_clf",
            "--collate",
            str(collate_dir),
            "--test-data",
            str(test_file),
            "--json",
        ]
    )
    assert rc == 0
    rec_out = json.loads(capsys.readouterr().out)
    assert rec_out["promoted"] is True
    assert rec_out["waves_merged"] == 2
    assert rec_out["test_sha256"] == test_sha
    assert (tmp_path / "ledger.md").is_file()

    # Verify locked test-split SHA-256 fails closed if test file is tampered
    test_file.write_text('{"id":"1","text":"tampered","label":"pos"}\n', encoding="utf-8")
    with pytest.raises(LedgerError, match="SHA-256 mismatch"):
        record_wave(
            ledger_path,
            "alpha_clf",
            wave={"cycle_id": "cycle_2", "heldout_score": 0.90, "delta_vs_baseline": 0.02},
            test_data_path=test_file,
        )

    # Non-positive delta automatically marks paused_for_debug (exit 1)
    bad_wave = tmp_path / "bad_wave.json"
    bad_wave.write_text(
        json.dumps(
            {
                "cycle_id": "cycle_2_cpu",
                "heldout_score": 0.87,
                "delta_vs_baseline": -0.01,
                "test_sha256": test_sha,
                "gates_passed": True,
            }
        ),
        encoding="utf-8",
    )
    rc2 = hc_main(
        [
            "ledger",
            "record",
            "--ledger",
            str(ledger_path),
            "--classifier",
            "alpha_clf",
            "--wave-json",
            str(bad_wave),
            "--json",
        ]
    )
    assert rc2 == 1
    rec2 = json.loads(capsys.readouterr().out)
    assert rec2["rollout_state"] == "paused_for_debug"
    assert "heldout_delta_non_positive" in rec2["blocker_reason"]
    assert (tmp_path / "ledger.json.bak").is_file()

    # hc ledger status returns champions, CPU fallback, 6-field stat block, and host headroom
    rc3 = hc_main(["ledger", "status", "--ledger", str(ledger_path), "--classifier", "alpha_clf", "--json"])
    assert rc3 == 0
    st = json.loads(capsys.readouterr().out)
    assert st["count"] == 1
    clf = st["classifiers"][0]
    assert clf["champion"]["cycle_id"] == "cycle_1_cpu"
    assert clf["cpu_fallback"]["cycle_id"] == "cycle_1_cpu"
    assert clf["rollout_state"] == "paused_for_debug"
    sb = clf["stat_block"]
    assert set(sb.keys()) == {
        "primary_metric",
        "heldout_score",
        "delta_vs_baseline",
        "n_test",
        "latency_ms_p50",
        "artifact_bytes",
    }
    assert "cpu_percent" in st["host_headroom"]
    assert "ram_available_mb" in st["host_headroom"]
    assert "disk_free_mb" in st["host_headroom"]


def test_ledger_run_auto_export_hooks_and_throttle(tmp_path: Path) -> None:
    art_dir = _make_artifact(tmp_path / "artifacts", classifier="beta_clf", version="v0001")
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(
        json.dumps(
            {
                "schema": "hc-loops-ledger/1",
                "loops": {
                    "beta_clf": {
                        "classifier": "beta_clf",
                        "rollout_state": "shadow_pending",
                        "run": {"config": "dummy.toml"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    events_log = tmp_path / "events.jsonl"
    hook_script = tmp_path / "hook.py"
    hook_script.write_text(
        "import sys, pathlib\n"
        f"p = pathlib.Path({str(events_log)!r})\n"
        "p.open('a', encoding='utf-8').write(sys.stdin.read().strip() + '\\n')\n",
        encoding="utf-8",
    )
    hook_cmd = f'"{sys.executable}" "{hook_script}"'

    def fake_exec(clf: str, entry: dict, ldir: Path) -> dict:
        del entry, ldir
        return {
            "cycle_id": "cycle_1_cpu",
            "artifact_dir": str(art_dir),
            "primary_metric": "micro_f1",
            "heldout_score": 0.91,
            "delta_vs_baseline": 0.05,
            "n_test": 120,
            "hardware_target": "cpu-fp32",
            "gates_passed": True,
        }

    code, res = run_ledger_waves(
        ledger_path,
        max_waves=1,
        auto_export=True,
        export_dir=tmp_path / "exported",
        export_format="linear",
        export_license="Apache-2.0",
        on_event=hook_cmd,
        min_free_ram_mb=1.0,
        max_cpu_pct=100.0,
        min_free_disk_mb=1.0,
        wave_executor=fake_exec,
    )
    assert code == EXIT_OK
    assert len(res["waves_run"]) == 1
    assert res["waves_run"][0]["export"]["verification"]["verified"] is True
    assert (tmp_path / "exported" / "beta_clf" / "manifest.json").is_file()

    assert all(event["dispatched"] for event in res["events"]), res["events"]
    logged = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    event_names = [e["event"] for e in logged]
    assert "promotion" in event_names
    assert "queue_complete" in event_names

    # Resource throttle test (unreachable RAM threshold -> exit 3 + resource_throttle hook)
    code_t, res_t = run_ledger_waves(
        ledger_path,
        max_waves=1,
        on_event=hook_cmd,
        min_free_ram_mb=10**9,
        wave_executor=fake_exec,
    )
    assert code_t == EXIT_THROTTLED
    assert res_t["status"] == "resource_throttle"

    # Paused for debug test
    def fail_exec(clf: str, entry: dict, ldir: Path) -> dict:
        del clf, entry, ldir
        return {
            "cycle_id": "cycle_2_cpu",
            "heldout_score": 0.80,
            "delta_vs_baseline": -0.05,
            "gates_passed": False,
            "gate_failures": ["min_precision_failed"],
        }

    code_p, res_p = run_ledger_waves(
        ledger_path,
        max_waves=1,
        on_event=hook_cmd,
        min_free_ram_mb=1.0,
        max_cpu_pct=100.0,
        min_free_disk_mb=1.0,
        wave_executor=fail_exec,
    )
    assert code_p == EXIT_PAUSED
    assert res_p["status"] == "paused_for_debug"


def test_ledger_eval_suite_pass_and_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "hc.toml"
    art_root = tmp_path / "artifacts"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{art_root.as_posix()}"

[classifiers.demo]
labels = ["pos", "neg"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 32

[classifiers.demo.head]
type = "linear_logistic"

[classifiers.demo.profiles.balanced]
low = 0.35
high = 0.65
""".strip()
        + "\n",
        encoding="utf-8",
    )
    data_path = tmp_path / "data.jsonl"
    rows = []
    for i in range(12):
        rows.append({"id": f"p{i}", "text": f"alpha signal positive match {i}", "label": "pos"})
        rows.append({"id": f"n{i}", "text": f"omega noise negative miss {i}", "label": "neg"})
    data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Fit and promote an artifact so Catalog.predict works
    from hybrid_classifier.config.loader import load_config
    from hybrid_classifier.models import Item
    from hybrid_classifier.runtime.catalog import ClassifierCatalog

    cfg = load_config(cfg_path)
    cat = ClassifierCatalog(cfg)
    items = [Item(id=r["id"], text=r["text"]) for r in rows]
    labels = [[r["label"]] for r in rows]
    cat.train("demo", items, labels)

    suite_ok = tmp_path / "suite_ok.toml"
    suite_ok.write_text(
        f"""
name = "generic_smoke"
max_regression = 0.05

[[packs]]
name = "demo_pack"
config = "{cfg_path.as_posix()}"
classifier = "demo"
input = "{data_path.as_posix()}"
[packs.baseline_metrics]
micro_f1 = 0.50
""".strip()
        + "\n",
        encoding="utf-8",
    )
    rc = hc_main(["ledger", "eval-suite", "--suite", str(suite_ok), "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True
    assert rep["passed"] == 1

    suite_fail = tmp_path / "suite_fail.toml"
    suite_fail.write_text(
        f"""
name = "strict_fail"
max_regression = 0.0

[[packs]]
name = "demo_pack"
config = "{cfg_path.as_posix()}"
classifier = "demo"
input = "{data_path.as_posix()}"
[packs.baseline_metrics]
micro_f1 = 1.10
""".strip()
        + "\n",
        encoding="utf-8",
    )
    rc2 = hc_main(["ledger", "eval-suite", "--suite", str(suite_fail), "--json"])
    assert rc2 == 1
    rep2 = json.loads(capsys.readouterr().out)
    assert rep2["ok"] is False


def test_ledger_shadow_gates_and_ledger_update(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shadow_file = tmp_path / "shadow.jsonl"
    rows = [
        {"classifier": "clf_a", "pred": "yes", "gold": "yes", "band": "accept", "latency_ms": 1.2},
        {"classifier": "clf_a", "pred": "yes", "gold": "yes", "band": "accept", "latency_ms": 1.5},
        {"classifier": "clf_a", "pred": "no", "gold": "no", "band": "reject", "latency_ms": 1.1},
        {"classifier": "clf_a", "pred": "no", "gold": "no", "band": "reject", "latency_ms": 1.8},
    ]
    shadow_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ledger_path = tmp_path / "ledger.json"

    rc = hc_main(
        [
            "ledger",
            "shadow",
            "--input",
            str(shadow_file),
            "--classifier",
            "clf_a",
            "--positive-label",
            "yes",
            "--min-samples",
            "4",
            "--min-per-class",
            "2",
            "--min-precision",
            "0.95",
            "--min-recall",
            "0.95",
            "--max-fpr",
            "0.05",
            "--max-gray-rate",
            "0.10",
            "--max-p95-latency-ms",
            "5.0",
            "--ledger",
            str(ledger_path),
            "--update-ledger",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["promote_ready"] is True
    assert out["ledger_updated"] is True
    saved = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert saved["loops"]["clf_a"]["rollout_state"] == "active"

    # Failing gate returns exit 1
    rc_fail = hc_main(
        [
            "ledger",
            "shadow",
            "--input",
            str(shadow_file),
            "--classifier",
            "clf_a",
            "--min-samples",
            "100",
            "--json",
        ]
    )
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["promote_ready"] is False
    assert any("min_samples" in g for g in out_fail["failed_gates"])


def test_ledger_product_boundary_and_040_docs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ledger_pkg = repo_root / "src" / "hybrid_classifier" / "ledger"
    forbidden = ("si4ai", "box" + "watch", "aws-mill", "the-mill")
    for py in ledger_pkg.glob("*.py"):
        lower = py.read_text(encoding="utf-8").lower()
        for token in forbidden:
            assert token not in lower, f"hardcoded token {token!r} found in {py.name}"

    mig = (repo_root / "MIGRATION-0.4.md").read_text(encoding="utf-8")
    for removed in (
        "validate-config",
        "hc list",
        "hc eval",
        "hc monitor",
        "hc loop",
        "hc budget",
        "hc collate",
        "hc wave-verify",
        "hc search",
        "hc augment",
        "hc export-onnx",
        "hc telemetry",
    ):
        assert removed in mig

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "https://github.com/si4ai/hybrid-classifier/issues" in readme
    assert "hc train" in readme and "hc export" in readme and "hc ledger" in readme
    assert "si4ai ecosystem" in readme


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            r"C:\tools\python.exe C:\temp\hook.py",
            [r"C:\tools\python.exe", r"C:\temp\hook.py"],
        ),
        (
            r'"C:\Program Files\Python\python.exe" "C:\temp dir\hook.py" --label="two words"',
            [r"C:\Program Files\Python\python.exe", r"C:\temp dir\hook.py", "--label=two words"],
        ),
        (
            r"""'\\server\share name\notify.exe' 'C:\temp dir\' --empty "" ''""",
            [r"\\server\share name\notify.exe", "C:\\temp dir\\", "--empty", "", ""],
        ),
        (
            r"""notify "C:\shared\owner's\hook.py" '"' pre"fix" """.strip(),
            ["notify", r"C:\shared\owner's\hook.py", '"', "prefix"],
        ),
        (
            "C:\\temp\\\t/opt/tools/notify\n",
            ["C:\\temp\\", "/opt/tools/notify"],
        ),
        (" \t\r\n", []),
    ],
)
@pytest.mark.parametrize("platform", ["nt", "posix"])
def test_ledger_hook_parsing_is_portable(
    monkeypatch: pytest.MonkeyPatch, command: str, expected: list[str], platform: str
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(list(argv))
        assert not kwargs.get("shell", False)
        return subprocess.CompletedProcess(argv, 0, "", "")

    os_proxy = SimpleNamespace(**{**vars(os), "name": platform})
    monkeypatch.setattr(runner, "os", os_proxy)
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=fake_run))

    assert runner.parse_command(command) == expected
    result = runner.dispatch_event_hook(command, "queue_complete", {})
    if expected:
        assert result["dispatched"] is True
        assert calls == [expected]
        calls.clear()
        for argv in (expected, tuple(expected)):
            assert runner.dispatch_event_hook(argv, "queue_complete", {})["dispatched"] is True
        assert calls == [expected, expected]
    else:
        assert result["dispatched"] is False
        assert calls == []


def test_ledger_hook_posix_quoted_and_invalid_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["/opt/tool dir/notify", r"C:\temp dir\\", "it's", 'say "hello"', "", "#literal"]
    assert runner.parse_command(shlex.join(args)) == args

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid hook must not start a process")

    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=unexpected))
    with pytest.raises(ValueError, match="closing quotation"):
        runner.dispatch_event_hook('notify "unterminated', "queue_complete", {})
    with pytest.raises(LedgerError, match="arguments must be strings"):
        runner.dispatch_event_hook(["notify", 3], "queue_complete", {})  # type: ignore[list-item]
    assert runner.dispatch_event_hook([], "queue_complete", {})["dispatched"] is False


@pytest.mark.parametrize("form", ["quoted", "list", "tuple"])
def test_ledger_runs_hook_with_spaces(tmp_path: Path, form: str) -> None:
    folder = tmp_path / "hook directory with spaces"
    folder.mkdir()
    ledger = folder / "ledger.json"
    ledger.write_text(json.dumps({"schema": "hc-loops-ledger/1", "loops": {}}), encoding="utf-8")
    output = folder / "events.json"
    script = folder / "record event.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "pathlib.Path(sys.argv[1]).write_text("
        "json.dumps({'args': sys.argv[2:], 'event': json.load(sys.stdin)}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    extra = [r"C:\temp dir\\", r"\\server\share\file", "", "it's"]
    argv = [sys.executable, str(script), str(output), *extra]
    quoted = " ".join(
        "'" + arg + "'" if "'" not in arg else '"' + arg + '"'
        for arg in argv
    )
    hook = quoted if form == "quoted" else (list(argv) if form == "list" else (sys.executable, script, output, *extra))
    code, result = run_ledger_waves(ledger, on_event=hook)  # type: ignore[arg-type]
    assert code == EXIT_OK
    assert result["events"][0]["dispatched"] is True, result["events"]
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["args"] == extra
    assert saved["event"]["event"] == "queue_complete"


@pytest.mark.parametrize("form", ["string", "list", "tuple"])
def test_ledger_training_extra_args_preserve_windows_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    extra = ["--data", r"C:\data dir\train.jsonl", "--output", "D:\\models\\", ""]
    value = " ".join('"' + arg + '"' for arg in extra) if form == "string" else (
        list(extra) if form == "list" else tuple(extra)
    )
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "{}", "")

    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=fake_run))
    runner._default_wave_executor(
        "demo_clf", {"run": {"config": str(tmp_path / "hc.toml"), "extra_args": value}}, tmp_path
    )
    assert len(calls) == 1
    assert calls[0][0] == sys.executable
    assert calls[0][-len(extra):] == extra
