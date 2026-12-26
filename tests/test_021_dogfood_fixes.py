"""regression tests for 0.2.1 dogfood calibration, profile selection, split counts, and snapshot guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hybrid_classifier.augmentation.hard_negatives import SyntheticInEvalError
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.curate import CurateStage, LabeledRow
from hybrid_classifier.loop.pipeline import build_loop
from hybrid_classifier.loop.promote import PromotionGate
from hybrid_classifier.loop.tracks import build_dataset_snapshot
from hybrid_classifier.models import Item
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.search.monte_carlo import MonteCarloStrategy
from hybrid_classifier.search.protocol import SearchSpace
from hybrid_classifier.search.runner import ClassifierTrialEvaluator, ParallelSearchRunner


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _make_imbalanced_binary_rows(n_pos: int, n_neg: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n_pos):
        rows.append(
            {
                "id": f"{prefix}-pos-{i}",
                "text": f"urgent wake escalation alert blocker incident {prefix} {i} action needed",
                "labels": ["wake"],
                "group": f"{prefix}-g-pos-{i}",
            }
        )
    for i in range(n_neg):
        rows.append(
            {
                "id": f"{prefix}-neg-{i}",
                "text": f"routine status heartbeat digest summary archive log {prefix} {i}",
                "labels": [],
                "group": f"{prefix}-g-neg-{i}",
            }
        )
    return rows


def _make_multilabel_rows(n_per_class: int, prefix: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n_per_class):
        rows.append(
            {
                "id": f"{prefix}-a-{i}",
                "text": f"alpha parser ast syntax token graph symbol {prefix} {i}",
                "labels": ["alpha"],
                "group": f"{prefix}-ga-{i}",
            }
        )
        rows.append(
            {
                "id": f"{prefix}-b-{i}",
                "text": f"beta deploy release wheel packaging version {prefix} {i}",
                "labels": ["beta"],
                "group": f"{prefix}-gb-{i}",
            }
        )
        rows.append(
            {
                "id": f"{prefix}-n-{i}",
                "text": f"neutral chatter greeting coffee weather note {prefix} {i}",
                "labels": [],
                "group": f"{prefix}-gn-{i}",
            }
        )
    return rows


def _write_imbalanced_config(tmp_path: Path, default_profile: str = "precision") -> Path:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"
max_workers = 2

[classifiers.wake]
labels = ["wake"]
default_profile = "{default_profile}"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.wake.encoder]
type = "hash_projection"
encoder_id = "hash-proj-v1"
revision = "1"
device = "cpu"
dtype = "float32"
dims = 128

[classifiers.wake.head]
type = "linear_logistic"
learning_rate = 0.2
epochs = 80
l2 = 0.01

[classifiers.wake.profiles.recall]
preset = "recall"
low = 0.30
high = 0.60
gray_fallback = "accept"
preferred_error = "false_positive"

[classifiers.wake.profiles.balanced]
preset = "balanced"
low = 0.45
high = 0.65
gray_fallback = "undecided"
preferred_error = "equal"

[classifiers.wake.profiles.precision]
preset = "precision"
low = 0.60
high = 0.85
gray_fallback = "reject"
preferred_error = "false_negative"
""",
        encoding="utf-8",
    )
    return cfg_path


def _write_multilabel_config(tmp_path: Path, default_profile: str = "recall") -> Path:
    cfg_path = tmp_path / "hc_ml.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"
max_workers = 2

[classifiers.concepts]
labels = ["alpha", "beta"]
default_profile = "{default_profile}"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.concepts.encoder]
type = "hash_projection"
encoder_id = "hash-proj-v1"
revision = "1"
device = "cpu"
dtype = "float32"
dims = 128

[classifiers.concepts.head]
type = "linear_logistic"
learning_rate = 0.2
epochs = 80
l2 = 0.01

[classifiers.concepts.profiles.recall]
preset = "recall"
low = 0.35
high = 0.65
gray_fallback = "accept"
preferred_error = "false_positive"

[classifiers.concepts.profiles.balanced]
preset = "balanced"
low = 0.45
high = 0.65
gray_fallback = "undecided"
preferred_error = "equal"

[classifiers.concepts.profiles.precision]
preset = "precision"
low = 0.60
high = 0.85
gray_fallback = "reject"
preferred_error = "false_negative"
""",
        encoding="utf-8",
    )
    return cfg_path


@pytest.mark.parametrize("method", ["platt", "temperature", "isotonic"])
def test_calibrated_imbalanced_binary_retunes_thresholds_and_preserves_recall(
    tmp_path: Path, method: str
) -> None:
    cfg_path = _write_imbalanced_config(tmp_path, default_profile="precision")
    cfg = load_config(cfg_path)
    cls_cfg = cfg.classifiers["wake"]

    train_raw = _make_imbalanced_binary_rows(10, 90, "tr")
    val_raw = _make_imbalanced_binary_rows(6, 54, "va")
    test_raw = _make_imbalanced_binary_rows(6, 54, "te")

    from hybrid_classifier.loop.curate import rows_from_records

    split = CurateStage(seed=0).run(
        "wake",
        rows_from_records(train_raw),
        rows_from_records(test_raw),
        rows_from_records(val_raw),
    )
    space = SearchSpace(
        classifier="wake",
        encoders=({"type": "hash_projection", "encoder_id": "hash-proj-v1", "dims": 128},),
        heads=({"type": "linear_logistic", "learning_rate": 0.2, "epochs": 80, "l2": 0.01},),
        profiles=("precision",),
        rungs=(1.0,),
    )
    evaluator = ClassifierTrialEvaluator(
        classifier_cfg=cls_cfg,
        split=split,
        calibration_method=method,
        target_profile="precision",
    )
    runner = ParallelSearchRunner(evaluator=evaluator, max_workers=1, max_workers_cap=2)
    report = runner.run(space, MonteCarloStrategy(), max_trials=2, seed=0)

    assert report.completed_trials == 2
    assert report.test_evaluation is not None
    te = report.test_evaluation
    assert te["profile"] == "precision"
    assert te["metrics"]["recall"] > 0.0, f"{method} collapsed recall to 0: {te}"
    assert te["metrics"]["micro_f1"] > 0.0
    tuned = te["calibration"]["tuned_thresholds"]["precision"]
    assert tuned["source"].startswith("calibrated:val:")
    assert te["thresholds"]["high"] == tuned["high"]
    assert set(te["profile_metrics"].keys()) >= {"recall", "balanced", "precision"}


def test_calibrated_multilabel_retunes_and_respects_default_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_multilabel_config(tmp_path, default_profile="recall")
    train_path = _write_jsonl(tmp_path / "train.jsonl", _make_multilabel_rows(15, "tr"))
    test_path = _write_jsonl(tmp_path / "test.jsonl", _make_multilabel_rows(10, "te"))
    bundle_path = tmp_path / "bundle.json"

    space_path = tmp_path / "space.toml"
    space_path.write_text(
        """
[search]
profiles = ["recall", "balanced", "precision"]
rungs = [1.0]

[[search.encoders]]
type = "hash_projection"
encoder_id = "hash-proj-v1"
dims = 128

[[search.heads]]
type = "linear_logistic"
learning_rate = 0.2
epochs = 80
l2 = 0.01
""",
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "search",
            "--config",
            str(cfg_path),
            "--classifier",
            "concepts",
            "--input",
            str(train_path),
            "--heldout",
            str(test_path),
            "--val-fraction",
            "0.25",
            "--space",
            str(space_path),
            "--strategy",
            "grid",
            "--trials",
            "3",
            "--workers",
            "1",
            "--calibration",
            "platt",
            "--out-bundle",
            str(bundle_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["test_evaluation"]["profile"] == "recall"
    assert payload["test_evaluation"]["metrics"]["recall"] > 0.0
    for trial in payload["trials"]:
        assert set(trial["profile_metrics"].keys()) >= {"recall", "balanced", "precision"}
        assert "tuned_thresholds" in trial["calibration"]

    # cli --profile overrides default_profile cleanly.
    rc2 = cli_main(
        [
            "search",
            "--config",
            str(cfg_path),
            "--classifier",
            "concepts",
            "--input",
            str(train_path),
            "--heldout",
            str(test_path),
            "--val-fraction",
            "0.25",
            "--space",
            str(space_path),
            "--strategy",
            "grid",
            "--trials",
            "3",
            "--workers",
            "1",
            "--profile",
            "balanced",
            "--calibration",
            "platt",
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["test_evaluation"]["profile"] == "balanced"


def test_search_emits_explicit_split_counts_and_dedup_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_multilabel_config(tmp_path, default_profile="recall")
    base_rows = _make_multilabel_rows(10, "tr")
    # add 2 exact duplicate rows to verify n_deduped > 0.
    dup_rows = base_rows + [dict(base_rows[0], id="dup-1"), dict(base_rows[1], id="dup-2")]
    train_path = _write_jsonl(tmp_path / "train_dups.jsonl", dup_rows)
    test_path = _write_jsonl(tmp_path / "test.jsonl", _make_multilabel_rows(5, "te"))
    bundle_path = tmp_path / "split_bundle.json"

    rc = cli_main(
        [
            "search",
            "--config",
            str(cfg_path),
            "--classifier",
            "concepts",
            "--input",
            str(train_path),
            "--heldout",
            str(test_path),
            "--val-fraction",
            "0.2",
            "--trials",
            "2",
            "--workers",
            "1",
            "--out-bundle",
            str(bundle_path),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    for key in ("n_train", "n_val", "n_test", "n_deduped"):
        assert key in out
    assert out["n_deduped"] == 2
    assert out["n_test"] == 15
    assert out["n_train"] + out["n_val"] == 30
    assert out["n_val"] > 0

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    summary = bundle["summary"]
    assert summary["n_train"] == out["n_train"]
    assert summary["n_val"] == out["n_val"]
    assert summary["n_test"] == out["n_test"]
    assert summary["n_deduped"] == out["n_deduped"]


def test_loop_artifact_persists_calibrator_and_tuned_thresholds(tmp_path: Path) -> None:
    cfg_path = _write_imbalanced_config(tmp_path, default_profile="balanced")
    cfg = load_config(cfg_path)
    catalog = ClassifierCatalog(cfg)

    from hybrid_classifier.loop.curate import rows_from_records

    train_rows = rows_from_records(_make_imbalanced_binary_rows(12, 48, "tr"))
    val_rows = rows_from_records(_make_imbalanced_binary_rows(6, 24, "va"))
    test_rows = rows_from_records(_make_imbalanced_binary_rows(6, 24, "te"))

    loop = build_loop(
        catalog,
        "wake",
        calibration_method="platt",
        gate=PromotionGate(min_balanced_f1=0.1),
    )
    result = loop.run(train_rows, heldout_rows=test_rows, val_rows=val_rows)
    assert result.decision == "promote"
    ver = result.current_version
    assert ver is not None

    # verify calibrator.json is saved and hashed in manifest.json.
    v_dir = Path(cfg.runtime.artifact_dir) / "wake" / ver
    assert (v_dir / "calibrator.json").is_file()
    manifest = json.loads((v_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "calibrator.json" in manifest["files"]

    # fresh catalog loads calibrator + tuned profiles and produces identical calibrated scores.
    fresh_catalog = ClassifierCatalog(load_config(cfg_path))
    handle = fresh_catalog.load("wake")
    assert handle.calibrator is not None
    assert handle.calibrator.name == "platt"
    preds = fresh_catalog.predict("wake", [r.item for r in test_rows], profiles=["balanced"], allow_judge=False)
    pos_hits = sum(1 for p in preds if "wake" in p.for_profile("balanced").accepted_labels)
    assert pos_hits > 0


def test_build_dataset_snapshot_rejects_synthetic_in_val_or_eval() -> None:
    clean_row = LabeledRow(
        item=Item(id="r1", text="clean example", metadata={}),
        labels=("alpha",),
    )
    synth_row = LabeledRow(
        item=Item(id="s1", text="synthetic negative", metadata={"source": "llm_hard_negative", "synthetic": True}),
        labels=(),
    )
    synth_dict = {
        "id": "s2",
        "text": "synthetic dict negative",
        "labels": [],
        "metadata": {"split_policy": "train_only"},
    }

    # synthetic in train is allowed.
    snap = build_dataset_snapshot(
        1,
        train_rows=[clean_row, synth_row],
        val_rows=[clean_row],
        eval_rows=[clean_row],
        hard_negative_count=1,
    )
    assert snap.row_counts["train"] == 2

    # synthetic in val raises SyntheticInEvalError.
    with pytest.raises(SyntheticInEvalError):
        build_dataset_snapshot(
            1,
            train_rows=[clean_row],
            val_rows=[synth_row],
            eval_rows=[clean_row],
        )

    # synthetic in eval (dict form) raises SyntheticInEvalError.
    with pytest.raises(SyntheticInEvalError):
        build_dataset_snapshot(
            1,
            train_rows=[clean_row],
            eval_rows=[synth_dict],
        )
