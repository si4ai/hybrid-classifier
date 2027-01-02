"""regression tests for cards 1667 (search champion persistence, held-out promotion gate)
and 1670 (binary fine-tune fit, search preset floors, band tuning with calibration none)."""

from __future__ import annotations

import io
import contextlib
import json
from pathlib import Path
import random

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config import load_config_dict
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.search.champion import CHAMPION_STATUS
from hybrid_classifier.search.runner import _tune_calibrated_profiles

from tests.tasks.test_task_binary import _config as _binary_config
from tests.tasks.test_task_binary import _rows as _binary_rows
from tests.calibration.test_val_calibration_complementarity import _make_dataset, _write_config, _write_jsonl


def _search(args: list[str]) -> tuple[int, dict]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        # search prints compact markdown by default since the --format md|json change;
        # these tests parse the report, so ask for JSON explicitly.
        code = cli_main(["search", *args, "--json"])
    out = buf.getvalue()
    return code, json.loads(out)


def _demo(tmp_path: Path, *, calibration_method: str = "none", extra: str = "") -> Path:
    cfg = _write_config(
        tmp_path / "hc.toml",
        state_dir=tmp_path / "state",
        artifact_dir=tmp_path / "artifacts",
        calibration_method=calibration_method,
    )
    if extra:
        cfg.write_text(cfg.read_text() + extra, encoding="utf-8")
    return cfg


def _shifted(rows: list[dict[str, object]], tag: str, *, swap: bool = False) -> list[dict[str, object]]:
    out = []
    for r in rows:
        labels = list(r["labels"])  # type: ignore[arg-type]
        if swap:
            labels = ["layer.ui"] if labels == ["layer.api"] else ["layer.api"]
        out.append(
            dict(r, id=f"{tag}-{r['id']}", text=f"{r['text']} {tag}", group=f"{tag}-{r['group']}", labels=labels)
        )
    return out


# --- card 1667 -------------------------------------------------------------












# --- card 1670 -------------------------------------------------------------


def test_binary_train_fits_projection_finetune_and_saves_checkpoint(tmp_path: Path) -> None:
    cfg = _binary_config(tmp_path)
    ckpt = tmp_path / "ckpt"
    cfg["classifiers"]["spam"]["encoder"] = {
        "type": "projection_finetune",
        "strategy": "projection_finetune",
        "base_encoder": "hash_projection",
        "input_dims": 64,
        "dims": 32,
        "epochs": 5,
        "checkpoint_dir": str(ckpt),
    }
    catalog = ClassifierCatalog(load_config_dict(cfg))
    items, gold = _binary_rows(120, seed=1)
    version = catalog.train("spam", items, gold)
    assert version == "v0001"
    assert (ckpt / "projection_finetune.json").is_file()


def _band_fixture() -> tuple[dict, list[dict[str, float]], list[list[str]]]:
    rng = random.Random(3)
    scores: list[dict[str, float]] = []
    gold: list[list[str]] = []
    for _ in range(200):
        pos = rng.random() < 0.5
        s = min(0.99, max(0.01, rng.gauss(0.65 if pos else 0.35, 0.18)))
        scores.append({"a": s})
        gold.append(["a"] if pos else [])
    profiles = {"recall": {"preset": "recall"}, "balanced": {"preset": "balanced"}, "precision": {"preset": "precision"}}
    return profiles, scores, gold


def test_search_band_tuning_honors_toml_preset_floor_overrides() -> None:
    profiles, scores, gold = _band_fixture()
    base_cfg = load_config_dict({"classifiers": {"c": {"labels": ["a"], "profiles": profiles}}})
    over_cfg = load_config_dict(
        {
            "presets": {"precision": {"recall_floor": 0.99}},
            "classifiers": {"c": {"labels": ["a"], "profiles": profiles}},
        }
    )
    profs = dict(base_cfg.classifiers["c"].profiles)
    base = _tune_calibrated_profiles(profs, scores, gold, fit_split="val", presets=base_cfg.presets)
    over = _tune_calibrated_profiles(profs, scores, gold, fit_split="val", presets=over_cfg.presets)
    assert over["precision"].default_band != base["precision"].default_band
    assert over["balanced"].default_band == base["balanced"].default_band






def test_loop_pipeline_calibration_comment_matches_fit_split() -> None:
    src = Path(__file__).resolve().parents[2] / "src" / "hybrid_classifier" / "loop" / "pipeline.py"
    text = src.read_text(encoding="utf-8")
    assert "calibrate profiles on train scores only" not in text
    assert "calibrate profiles on val scores when a val split exists" in text
