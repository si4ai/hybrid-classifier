"""task registry seam and multi-label gray-zone calibration regression tests."""

from __future__ import annotations

from pathlib import Path
import random

from hybrid_classifier.calibration.bands import BandCalibrator, apply_gray_controls, item_gray_rate
from hybrid_classifier.config import load_config_dict
from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.loop.pipeline import LoopPipeline, build_loop
from hybrid_classifier.models import Item, OperatingProfile, ThresholdBand
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks import TaskRegistry, default_registry, strategy_for
from hybrid_classifier.tasks.base import TaskStrategy
from hybrid_classifier.tasks.classifier_task import ClassifierTask


def _config(tmp_path: Path, *, controls: bool) -> dict:
    labels = ["common.a", "common.b", "common.c"] + [f"rare.{i}" for i in range(9)]
    profiles = {}
    for name in ("recall", "balanced", "precision"):
        table: dict = {"preset": name}
        if controls:
            table["min_support_for_band"] = 8
            table["max_gray_rate"] = 0.40
        profiles[name] = table
    return {
        "runtime": {
            "artifact_dir": str(tmp_path / "artifacts"),
            "state_dir": str(tmp_path / "state"),
        },
        "classifiers": {
            "demo": {
                "labels": labels,
                "default_profile": "recall",
                "active_profiles": ["recall", "balanced", "precision"],
                "profiles": profiles,
                "encoder": {"type": "hash_projection", "dims": 64},
                "head": {"type": "linear_logistic", "epochs": 40},
            }
        },
    }


def _rows(n: int, seed: int) -> list[LabeledRow]:
    rng = random.Random(seed)
    labels_common = ["common.a", "common.b", "common.c"]
    rare = [f"rare.{i}" for i in range(9)]
    rows: list[LabeledRow] = []
    for i in range(n):
        tokens = ["doc", f"seed{seed}", f"id{i}"]
        gold: list[str] = []
        for lab in labels_common:
            if rng.random() < 0.45:
                gold.append(lab)
                tokens.extend([lab, lab, "signal"])
            else:
                tokens.append("other")
        for lab in rare:
            if rng.random() < 0.025:
                gold.append(lab)
                tokens.append(lab)
        rows.append(
            LabeledRow(
                item=Item(id=f"row-{seed}-{i}", text=" ".join(tokens), metadata={"group": f"seed{seed}-g{i % 17}"}),
                labels=tuple(gold),
                group=f"seed{seed}-g{i % 17}",
            )
        )
    return rows


def test_registry_lists_builtin_tasks_and_aliases() -> None:
    registry = default_registry()
    assert "classifier" in registry.names()
    assert "estimator" in registry.names()
    assert strategy_for("classifier").name == "classifier"
    assert strategy_for("estimator").uses_numeric_target() is True
    assert strategy_for("classifier").uses_numeric_target() is False
    for strategy in registry.list():
        assert strategy.trainer is not None
        assert strategy.uncertainty is not None
        assert strategy.judge_contract is not None
        assert strategy.evaluator is not None

    local = TaskRegistry()
    task = ClassifierTask()
    task.aliases = ("binary",)
    local.register(task)
    assert local.get("binary").name == "classifier"


def test_build_loop_dispatches_by_task(tmp_path: Path) -> None:
    cfg = load_config_dict(_config(tmp_path, controls=False))
    catalog = ClassifierCatalog(cfg)
    loop = build_loop(catalog, "demo")
    assert isinstance(loop, LoopPipeline)


def test_profile_controls_load_from_toml(tmp_path: Path) -> None:
    cfg = load_config_dict(_config(tmp_path, controls=True))
    prof = cfg.classifiers["demo"].profiles["recall"]
    assert prof.min_support_for_band == 8
    assert prof.max_gray_rate == 0.40
    plain = load_config_dict(_config(tmp_path / "plain", controls=False))
    assert plain.classifiers["demo"].profiles["recall"].min_support_for_band is None
    assert plain.classifiers["demo"].profiles["recall"].max_gray_rate is None


def test_rare_class_controls_cut_item_gray_rate() -> None:
    rng = random.Random(1)
    labels = [f"c{i}" for i in range(12)]
    scores: list[dict[str, float]] = []
    gold: list[list[str]] = []
    for _ in range(180):
        row: dict[str, float] = {}
        labels_on: list[str] = []
        for j, lab in enumerate(labels):
            pos = rng.random() < (0.35 if j < 3 else 0.03)
            if pos:
                labels_on.append(lab)
                row[lab] = min(0.95, max(0.05, rng.gauss(0.62, 0.12)))
            elif j >= 3:
                row[lab] = min(0.95, max(0.05, rng.gauss(0.45, 0.08)))
            else:
                row[lab] = min(0.95, max(0.05, rng.gauss(0.25, 0.10)))
        scores.append(row)
        gold.append(labels_on)

    calibrator = BandCalibrator()
    profile = OperatingProfile(
        name="precision",
        preset="precision",
        default_band=ThresholdBand(low=0.55, high=0.80),
        gray_fallback="reject",
    )
    band = calibrator.calibrate_band(scores, gold, profile, source_prefix="calibrated:oof")
    before = item_gray_rate(
        scores,
        OperatingProfile(
            name="precision",
            preset="precision",
            default_band=band,
            gray_fallback="reject",
        ),
    )
    controlled = OperatingProfile(
        name="precision",
        preset="precision",
        default_band=ThresholdBand(low=0.55, high=0.80),
        gray_fallback="reject",
        min_support_for_band=8,
        max_gray_rate=0.40,
    )
    new_band, class_bands = apply_gray_controls(
        scores, gold, controlled, band, calibrator, source_prefix="calibrated:oof"
    )
    after = item_gray_rate(
        scores,
        OperatingProfile(
            name="precision",
            preset="precision",
            default_band=new_band,
            class_bands=class_bands,
            gray_fallback="reject",
        ),
    )
    # the precision band now sits at or above the balanced threshold, so its gray
    # band starts higher; the precondition only needs a mostly-gray baseline.
    assert before >= 0.80
    assert after <= 0.40
    assert after < before
    low_support = [b for b in class_bands.values() if "low_support" in b.source]
    assert low_support
    assert all(b.low == b.high for b in low_support)


def _heldout_local_resolution(tmp_path: Path, *, controls: bool) -> dict[str, float]:
    cfg = load_config_dict(_config(tmp_path, controls=controls))
    catalog = ClassifierCatalog(cfg)
    rows = _rows(220, seed=3)
    heldout = _rows(80, seed=9)
    result = LoopPipeline(catalog, "demo", seed=0).run(rows, heldout)
    if catalog.load("demo").artifact_version == "unfitted":
        from hybrid_classifier.runtime.artifacts import ArtifactStore
        store = ArtifactStore(cfg.runtime.artifact_dir, "demo")
        version = result.candidate_version
        assert version is not None
        _, head, profiles = store.load_version_verified(version)
        handle = catalog.load("demo")
        handle.head = head
        handle.profiles = profiles
        handle.artifact_version = version
        handle._scorer = handle._make_scorer(head, profiles, version)
    items = [row.item for row in heldout]
    preds = catalog.predict(
        "demo",
        items,
        profiles=("recall", "balanced", "precision"),
        allow_judge=False,
    )
    out: dict[str, float] = {}
    for name in ("recall", "balanced", "precision"):
        local = 0
        gray_items = 0
        for pred in preds:
            if pred.for_profile(name).gray_labels:
                gray_items += 1
            else:
                local += 1
        out[name] = 100.0 * local / len(preds)
        out[name + ":item_gray"] = gray_items / len(preds)
    # Item is resolved locally only when no active profile leaves a gray label.
    any_gray = 0
    for pred in preds:
        if any(pred.for_profile(name).gray_labels for name in ("recall", "balanced", "precision")):
            any_gray += 1
    out["resolved_locally_pct"] = 100.0 * (len(preds) - any_gray) / len(preds)
    out["any_profile_item_gray"] = any_gray / len(preds)
    return out


def test_multilabel_rare_classes_resolve_locally_after_calibration(tmp_path: Path) -> None:
    baseline = _heldout_local_resolution(tmp_path / "base", controls=False)
    fixed = _heldout_local_resolution(tmp_path / "fixed", controls=True)
    # Baseline: rare classes leave almost every held-out item gray on recall and precision.
    assert baseline["recall:item_gray"] >= 0.90
    assert baseline["precision:item_gray"] >= 0.90
    assert fixed["resolved_locally_pct"] > 0.0
    assert fixed["any_profile_item_gray"] < 1.0
    for name in ("recall", "balanced", "precision"):
        assert fixed[name] > 0.0
        assert fixed[name + ":item_gray"] < baseline[name + ":item_gray"]
