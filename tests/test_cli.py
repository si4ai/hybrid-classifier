"""Smoke tests for the hc / hybrid-classifier CLI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from hybrid_classifier.cli.main import main


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"
max_workers = 2

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "recall"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64
""",
        encoding="utf-8",
    )

    train_path = tmp_path / "train.jsonl"
    train_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "t1", "text": "http api rest endpoint json", "labels": ["layer.api"]}),
                json.dumps({"id": "t2", "text": "fastapi route controller api", "labels": ["layer.api"]}),
                json.dumps({"id": "t3", "text": "react button dom widget ui", "labels": ["layer.ui"]}),
                json.dumps({"id": "t4", "text": "css modal stylesheet view ui", "labels": ["layer.ui"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert main(["validate-config", "--config", str(cfg_path), "--json"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["valid"] is True

    assert main(["list", "--config", str(cfg_path), "--json"]) == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out[0]["name"] == "demo"

    assert (
        main(
            [
                "train",
                "--config",
                str(cfg_path),
                "--classifier",
                "demo",
                "--input",
                str(train_path),
                "--calibrate-bands", "--json"]
        )
        == 0
    )
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["version"] == "v0001"

    assert (
        main(
            [
                "predict",
                "--config",
                str(cfg_path),
                "--classifier",
                "demo",
                "--profile",
                "recall",
                "--profile",
                "balanced",
                "--profile",
                "precision",
                "--text",
                "http rest api endpoint", "--json"]
        )
        == 0
    )
    pred_out = json.loads(capsys.readouterr().out)
    assert set(pred_out[0]["by_profile"].keys()) == {"recall", "balanced", "precision"}

    assert (
        main(
            [
                "eval",
                "--config",
                str(cfg_path),
                "--classifier",
                "demo",
                "--input",
                str(train_path),
                "--profile",
                "recall",
                "--profile",
                "precision", "--json"]
        )
        == 0
    )
    eval_out = json.loads(capsys.readouterr().out)
    assert "precision" in eval_out["recall"]
    assert "recall" in eval_out["recall"]

    assert main(["monitor", "--stage", "smoke", "--no-gpu", "--json"]) == 0
    mon_out = json.loads(capsys.readouterr().out)
    assert mon_out["stage"] == "smoke"
