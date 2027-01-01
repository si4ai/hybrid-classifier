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


def test_search_persists_champion_artifact_recorded_in_bundle(tmp_path: Path) -> None:
    data = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(60))
    cfg = _demo(tmp_path)
    bundle = tmp_path / "bundle.json"
    code, rep = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data), "--trials", "3",
         "--workers", "1", "--out-bundle", str(bundle)]
    )
    assert code == 0
    champ = rep["champion_artifact"]
    v_dir = Path(champ["path"])
    assert v_dir.is_dir()
    assert champ["status"] == CHAMPION_STATUS
    assert champ["current_unchanged"] is True
    summary = json.loads(bundle.read_text(encoding="utf-8"))["summary"]
    assert summary["champion_artifact"] == champ

    store = ArtifactStore(tmp_path / "artifacts", "demo")
    manifest = store.verify_version(champ["version"])
    assert manifest["status"] == CHAMPION_STATUS
    assert manifest["trial_id"] == champ["trial_id"]
    # search never changes what serving loads.
    assert store.read_current_target() is None
    # the saved head and profiles reload and score.
    version, head, profiles = store.load_version_verified(champ["version"])
    assert version == champ["version"]
    assert profiles
    assert head.labels
    reloaded = ArtifactStore(tmp_path / "artifacts", "demo")
    _, head_again, profiles_again = reloaded.load_version_verified(champ["version"])
    assert head_again.labels == head.labels
    assert sorted(profiles_again) == sorted(profiles)
    recipe = json.loads((v_dir / "recipe.json").read_text(encoding="utf-8"))
    assert recipe["trial_id"] == champ["trial_id"]


def test_search_persists_finetuned_encoder_checkpoint_with_champion(tmp_path: Path) -> None:
    data = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(60))
    cfg = _demo(tmp_path)
    text = cfg.read_text(encoding="utf-8")
    text = text.replace(
        'type = "hash_projection"\ndims = 64',
        'type = "projection_finetune"\nstrategy = "projection_finetune"\n'
        'base_encoder = "hash_projection"\ninput_dims = 64\ndims = 32\nepochs = 3',
    )
    cfg.write_text(text, encoding="utf-8")
    code, rep = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data), "--trials", "2", "--workers", "1"]
    )
    assert code == 0
    champ = rep["champion_artifact"]
    ckpt = Path(champ["encoder_checkpoint"])
    assert (ckpt / "projection_finetune.json").is_file()
    manifest = ArtifactStore(tmp_path / "artifacts", "demo").verify_version(champ["version"])
    assert "encoder_checkpoint/projection_finetune.json" in manifest["files"]


def test_search_champion_does_not_replace_existing_current(tmp_path: Path) -> None:
    data = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(60))
    cfg = _demo(tmp_path)
    loaded = load_config(cfg)
    items, gold = [], []
    for row in _make_dataset(40):
        from hybrid_classifier.models import Item

        items.append(Item(id=str(row["id"]), text=str(row["text"])))
        gold.append(list(row["labels"]))  # type: ignore[arg-type]
    trained = ClassifierCatalog(loaded).train("demo", items, gold)
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    assert store.read_current_target() == trained
    code, rep = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data), "--trials", "2", "--workers", "1"]
    )
    assert code == 0
    assert rep["champion_artifact"]["version"] != trained
    assert store.read_current_target() == trained


def test_search_promotion_gates_on_heldout_test_when_val_split_exists(tmp_path: Path) -> None:
    train = _write_jsonl(tmp_path / "train.jsonl", _make_dataset(60))
    val = _write_jsonl(tmp_path / "val.jsonl", _shifted(_make_dataset(20), "val"))
    held = _write_jsonl(tmp_path / "held.jsonl", _shifted(_make_dataset(20), "held", swap=True))
    cfg = _demo(tmp_path, extra=(
        "\n[search]\npromotion_margin = 0.5\n"
        'encoders = [{ type = "hash_projection", dims = 64 }]\n'
        'heads = [{ type = "linear_logistic" }]\n'
        'profiles = ["balanced"]\n'
    ))
    code, rep = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(train), "--val", str(val),
         "--heldout", str(held), "--trials", "3", "--workers", "1"]
    )
    assert code == 0
    assert rep["split_mode"] == "train_val_test"
    winner = next(t for t in rep["trials"] if t["trial_id"] == rep["promotion"]["challenger_id"])
    val_f1 = winner["metrics"]["micro_f1"]
    test_f1 = rep["test_evaluation"]["metrics"]["micro_f1"]
    assert val_f1 > 0.5 > test_f1
    assert rep["promotion_split"] == "test"
    assert rep["promotion"]["delta_estimate"] == round(test_f1, 6)
    assert rep["promotion"]["promote"] is False
    assert "held-out test" in rep["promotion"]["reason"]


def test_search_promotion_without_val_split_reports_heldout_gate(tmp_path: Path) -> None:
    data = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(60))
    cfg = _demo(tmp_path)
    code, rep = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data), "--trials", "2", "--workers", "1"]
    )
    assert code == 0
    assert rep["split_mode"] == "train_heldout"
    assert rep["promotion_split"] == "heldout"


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


def test_search_cli_band_tuning_uses_config_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hybrid_classifier.search.runner as runner_mod

    seen: list[float | None] = []
    original = runner_mod._tune_calibrated_profiles

    def spy(*args, **kwargs):
        presets = kwargs.get("presets")
        seen.append(presets["precision"].recall_floor if presets is not None else None)
        return original(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "_tune_calibrated_profiles", spy)
    data = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(60))
    cfg = _demo(tmp_path, calibration_method="temperature", extra="\n[presets.precision]\nrecall_floor = 0.99\n")
    code, _ = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data), "--val-fraction", "0.25",
         "--trials", "2", "--workers", "1"]
    )
    assert code == 0
    assert seen
    assert all(v == 0.99 for v in seen)


def test_search_calibration_none_still_tunes_bands(tmp_path: Path) -> None:
    data = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(60))
    cfg = _demo(tmp_path, calibration_method="none")
    code, rep = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data), "--val-fraction", "0.25",
         "--calibration", "none", "--trials", "2", "--workers", "1"]
    )
    assert code == 0
    for trial in rep["trials"]:
        assert trial["calibration"]["method"] == "none"
        tuned = trial["calibration"]["tuned_thresholds"]
        assert tuned
        assert all(str(v["source"]).startswith("calibrated:val") for v in tuned.values())

    code2, rep2 = _search(
        ["--config", str(cfg), "--classifier", "demo", "--input", str(data),
         "--calibration", "none", "--trials", "2", "--workers", "1"]
    )
    assert code2 == 0
    for trial in rep2["trials"]:
        tuned = trial["calibration"]["tuned_thresholds"]
        assert tuned
        assert all(str(v["source"]).startswith("calibrated:train") for v in tuned.values())


def test_loop_pipeline_calibration_comment_matches_fit_split() -> None:
    src = Path(__file__).resolve().parents[2] / "src" / "hybrid_classifier" / "loop" / "pipeline.py"
    text = src.read_text(encoding="utf-8")
    assert "calibrate profiles on train scores only" not in text
    assert "calibrate profiles on val scores when a val split exists" in text
