"""regression tests for the 0.1.5 pre-ship remeasure findings (blocker and seven nits)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.daemon import DaemonRunner, build_server
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.telemetry.bundles import RunEnvelope, collate_inputs, write_run_bundle


def _dump(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _pairs(n_groups: int = 8) -> list[dict]:
    rows: list[dict] = []
    for i in range(n_groups):
        rows.append(
            {
                "id": f"sim-{i}",
                "left": f"auth token expired during login attempt {i}",
                "right": f"login attempt {i} failed because auth token expired",
                "labels": ["similar"],
                "group": f"g-sim-{i}",
            }
        )
        rows.append(
            {
                "id": f"dif-{i}",
                "left": f"auth token expired during login attempt {i}",
                "right": f"quarterly revenue forecast spreadsheet {i}",
                "labels": [],
                "group": f"g-dif-{i}",
            }
        )
    return rows


def _pairwise_cfg(tmp_path: Path, task: str = "pairwise") -> Path:
    cfg = tmp_path / "pairwise.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'pw-artifacts').as_posix()}"
state_dir = "{(tmp_path / 'pw-state').as_posix()}"
max_workers = 2

[classifiers.dup_check]
task = "{task}"
labels = ["similar"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.dup_check.encoder]
type = "hash_projection"
encoder_id = "hash-pw-v1"
dims = 64

[classifiers.dup_check.head]
type = "linear_logistic"
learning_rate = 0.3
epochs = 120
l2 = 0.01

[classifiers.dup_check.judge]
adapter = "noop"
mode = "off"

[classifiers.dup_check.profiles.recall]
preset = "recall"

[classifiers.dup_check.profiles.balanced]
preset = "balanced"

[classifiers.dup_check.profiles.precision]
preset = "precision"
""",
        encoding="utf-8",
    )
    return cfg


def _label_cfg(tmp_path: Path, name: str = "triage", extra: str = "", task: str | None = None) -> Path:
    task_line = f'task = "{task}"\n' if task else ""
    labels = "" if task == "anomaly" else 'labels = ["ops", "billing"]\n'
    cfg = tmp_path / f"{name}.toml"
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / (name + '-artifacts')).as_posix()}"
state_dir = "{(tmp_path / (name + '-state')).as_posix()}"
max_workers = 2

[classifiers.{name}]
{task_line}{labels}default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.{name}.encoder]
type = "hash_projection"
dims = 64

[classifiers.{name}.profiles.recall]
preset = "recall"

[classifiers.{name}.profiles.balanced]
preset = "balanced"

[classifiers.{name}.profiles.precision]
preset = "precision"
{extra}
""",
        encoding="utf-8",
    )
    return cfg


def _label_rows() -> tuple[list[dict], list[dict]]:
    train = [
        {"id": f"tr-ops-{i}", "text": f"server outage pod restart node {i}", "labels": ["ops"], "group": f"g-tr-{i}"}
        for i in range(6)
    ] + [
        {"id": f"tr-bill-{i}", "text": f"invoice payment charge receipt {i}", "labels": ["billing"], "group": f"g-tb-{i}"}
        for i in range(6)
    ]
    held = [
        {"id": "ho-0", "text": "server outage pod crash heldout", "labels": ["ops"], "group": "g-heldout-0"},
        {"id": "ho-1", "text": "invoice payment refund heldout", "labels": ["billing"], "group": "g-heldout-1"},
    ]
    return train, held


def _escalations() -> list[dict]:
    return [
        {"classifier": "triage", "item_id": "mined-1", "text": "mined gateway retry storm alert", "escalated": True, "accepted_labels": ["ops"], "group": "g-mined-1"},
        {"classifier": "triage", "item_id": "mined-2", "text": "mined billing dispute notice", "escalated": True, "verdict": {"accepted_labels": ["billing"]}, "group": "g-mined-2"},
    ]


# -- blocker: pairwise through the daemon CLI path -----------------------------


@pytest.mark.parametrize("task", ["pairwise", "similarity"])
def test_pairwise_daemon_url_matches_local_for_all_input_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], task: str
) -> None:
    cfg = _pairwise_cfg(tmp_path, task=task)
    pairs = _dump(tmp_path / "pairs.jsonl", _pairs())
    held = _dump(tmp_path / "held.jsonl", _pairs(3))
    assert cli_main(["train", "--config", str(cfg), "--classifier", "dup_check", "--input", str(pairs), "--json"]) == 0
    capsys.readouterr()

    catalog = ClassifierCatalog(load_config(cfg))
    runner = DaemonRunner(build_server(catalog, host="127.0.0.1", port=0)).start()
    try:
        modes = {
            "left_right": ["--left", "auth token expired during login", "--right", "login failed because auth token expired"],
            "input": ["--input", str(held)],
            "text": ["--text", "auth token expired during login || login failed because auth token expired"],
        }
        for command in ("classify", "predict"):
            for mode, extra in modes.items():
                base = [command, "--config", str(cfg), "--classifier", "dup_check", *extra, "--no-judge", "--json"]
                assert cli_main(base) == 0, (command, mode)
                local = json.loads(capsys.readouterr().out)
                assert cli_main([*base, "--daemon-url", runner.url]) == 0, (command, mode)
                remote = json.loads(capsys.readouterr().out)
                assert remote == local, (command, mode)
                assert remote[0]["task"] == "pairwise"
                assert "similarity_score" in remote[0] and "cosine_similarity" in remote[0]
    finally:
        runner.stop()


# -- nit 1: hc search on estimator or anomaly, and all-failed exit --------------






# -- nit 2: collate duplicate inputs ------------------------------------------


def test_collate_counts_a_repeated_bundle_once(tmp_path: Path) -> None:
    b1 = tmp_path / "workstation.json"
    write_run_bundle(
        b1,
        envelope=RunEnvelope(env_id="env-workstation", run_id="run-a"),
        summary={"bundle_kind": "search_trials"},
        records=[{"record_kind": "note", "n": i} for i in range(4)],
    )
    merged = collate_inputs([b1, b1])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 4
    assert merged["environments"]["env-workstation"]["bundles"] == 1

    copy = tmp_path / "copy.json"
    shutil.copyfile(b1, copy)
    merged = collate_inputs([b1, copy, tmp_path])
    assert merged["bundle_count"] == 1
    assert merged["record_count"] == 4

    b2 = tmp_path / "cloud.json"
    write_run_bundle(
        b2,
        envelope=RunEnvelope(env_id="env-cloud", run_id="run-b"),
        summary={"bundle_kind": "search_trials"},
        records=[{"record_kind": "note", "n": i} for i in range(3)],
    )
    merged = collate_inputs([b1, b2, b1])
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 7


# -- nits 3, 4, 5: miner config validation, missing paths, relative paths -------


def _loop(cfg: Path, train: Path, held: Path, *extra: str) -> list[str]:
    return ["loop", "run", "--config", str(cfg), "--classifier", "triage", "--input", str(train), "--heldout", str(held), *extra, "--json"]








# -- nit 6: --miner-log on estimator ------------------------------------------




# -- nit 7: --left/--right on non-pairwise classifiers -------------------------


def test_left_right_rejected_on_non_pairwise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train, _ = _label_rows()
    data = _dump(tmp_path / "train.jsonl", train)
    cfg = _label_cfg(tmp_path)
    assert cli_main(["train", "--config", str(cfg), "--classifier", "triage", "--input", str(data), "--json"]) == 0
    capsys.readouterr()
    for command in ("classify", "predict"):
        rc = cli_main([command, "--config", str(cfg), "--classifier", "triage", "--left", "http api rest", "--right", "endpoint", "--no-judge"])
        captured = capsys.readouterr()
        assert rc == 2
        assert "--left/--right are only supported for pairwise" in captured.err
        assert captured.out == ""
