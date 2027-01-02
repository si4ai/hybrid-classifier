"""regression tests for predict and eval before any artifact is promoted."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main as cli_main


def _config(tmp_path: Path) -> Path:
    cfg = tmp_path / "hc.toml"
    cfg.write_text(
        "[runtime]\n"
        f'artifact_dir = "{(tmp_path / "artifacts").as_posix()}"\n'
        f'state_dir = "{(tmp_path / "state").as_posix()}"\n'
        "max_workers = 2\n\n"
        "[classifiers.wake]\n"
        'labels = ["wake"]\n'
        'default_profile = "precision"\n'
        'active_profiles = ["recall", "balanced", "precision"]\n\n'
        "[classifiers.wake.encoder]\n"
        'type = "hash_projection"\n'
        "dims = 64\n\n"
        "[classifiers.wake.head]\n"
        'type = "linear_logistic"\n',
        encoding="utf-8",
    )
    return cfg


def _rows(path: Path, n: int, offset: int) -> Path:
    rows = []
    for i in range(n):
        k = i + offset
        if k % 3 == 0:
            rows.append({"id": f"r{k}", "text": f"urgent wake alert incident {k} action needed", "labels": ["wake"], "group": f"g{k}"})
        else:
            rows.append({"id": f"r{k}", "text": f"routine status heartbeat digest {k}", "labels": [], "group": f"g{k}"})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _assert_unfitted_error(code: int, err: str, command: str) -> None:
    assert code == 2
    assert "traceback" not in err.casefold()
    payload = json.loads(err.strip().splitlines()[-1])
    assert payload["command"] == command
    assert "no promoted artifact" in payload["error"]
    assert "wake" in payload["error"]
    assert "hc train" in payload["hint"]


def test_predict_never_trained_returns_exit_2_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _config(tmp_path)
    code = cli_main(["predict", "--config", str(cfg), "--classifier", "wake", "--text", "urgent wake alert", "--json"])
    captured = capsys.readouterr()
    _assert_unfitted_error(code, captured.err, "hc predict")
    assert captured.out == ""




