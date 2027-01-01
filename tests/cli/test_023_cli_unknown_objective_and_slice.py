"""regression tests: hc search --objective and hc eval --slice-by reject unknown names with exit 2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.search.cli import SEARCH_OBJECTIVES


def _write_config(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        "\n".join(
            [
                "[runtime]",
                f"artifact_dir = {json.dumps(str(tmp_path / 'artifacts'))}",
                f"state_dir = {json.dumps(str(tmp_path / 'state'))}",
                "max_workers = 1",
                "",
                "[classifiers.router]",
                'labels = ["escalate"]',
                'default_profile = "balanced"',
                'active_profiles = ["balanced"]',
                "",
                "[classifiers.router.encoder]",
                'type = "hash_projection"',
                "dims = 32",
                "",
                "[classifiers.router.head]",
                'type = "linear_logistic"',
                "",
                "[classifiers.router.profiles.balanced]",
                'preset = "balanced"',
                "low = 0.45",
                "high = 0.55",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return cfg_path


def _write_rows(path: Path, *, partial_source: bool = False) -> None:
    rows = []
    for i in range(12):
        meta: dict[str, str] = {"channel": "chat" if i % 2 else "mail"}
        if not partial_source or i % 3:
            meta["source"] = "src_alpha" if i % 2 else "src_beta"
        rows.append(
            {
                "id": f"p-{i}",
                "text": f"urgent escalate error {i}",
                "labels": ["escalate"],
                "group": f"g-{i}",
                "metadata": meta,
            }
        )
        rows.append(
            {
                "id": f"n-{i}",
                "text": f"routine ok normal {i}",
                "labels": [],
                "group": f"h-{i}",
                "metadata": dict(meta),
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _train(cfg: Path, data: Path) -> None:
    assert hc_main(["train", "--config", str(cfg), "--classifier", "router", "--input", str(data)]) == 0


def test_search_unknown_objective_exits_2_and_lists_valid_objectives(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path)
    data = tmp_path / "data.jsonl"
    _write_rows(data)
    capsys.readouterr()
    rc = hc_main(
        [
            "search", "--config", str(cfg), "--classifier", "router",
            "--input", str(data), "--trials", "2", "--workers", "1",
            "--objective", "bogus_metric", "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out.strip() == ""
    err = json.loads(captured.err.strip().splitlines()[-1])
    assert "unknown search objective 'bogus_metric'" in err["error"]
    for name in SEARCH_OBJECTIVES:
        assert name in err["error"]


@pytest.mark.parametrize("objective", ["micro_f1", "roc_auc", "latency_ms"])
def test_search_known_objective_still_succeeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], objective: str
) -> None:
    cfg = _write_config(tmp_path)
    data = tmp_path / "data.jsonl"
    _write_rows(data)
    capsys.readouterr()
    rc = hc_main(
        [
            "search", "--config", str(cfg), "--classifier", "router",
            "--input", str(data), "--trials", "2", "--workers", "1",
            "--objective", objective, "--json",
        ]
    )
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["completed_trials"] >= 1


def test_eval_unknown_slice_field_exits_2_and_lists_available_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path)
    data = tmp_path / "data.jsonl"
    _write_rows(data)
    _train(cfg, data)
    capsys.readouterr()
    rc = hc_main(
        [
            "eval", "--config", str(cfg), "--classifier", "router",
            "--input", str(data), "--slice-by", "unknown_field", "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    err = json.loads(captured.err.strip().splitlines()[-1])
    assert "unknown slice field 'unknown_field'" in err["error"]
    assert "source" in err["error"]
    assert "channel" in err["error"]


def test_eval_partial_missing_slice_field_still_reports_missing_slice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _write_config(tmp_path)
    data = tmp_path / "data.jsonl"
    _write_rows(data, partial_source=True)
    _train(cfg, data)
    capsys.readouterr()
    rc = hc_main(
        [
            "eval", "--config", str(cfg), "--classifier", "router",
            "--input", str(data), "--slice-by", "source", "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    values = {s["slice_value"] for s in out["slice_breakdown"]["balanced"]["slices"]}
    assert "<missing>" in values
    assert {"src_alpha", "src_beta"} <= values
