"""tests for 3-way train/val/test split, probability calibration, complementarity, and top misses."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from hybrid_classifier.calibration import (
    CALIBRATION_METHODS,
    IsotonicCalibrator,
    NoopCalibrator,
    PlattCalibrator,
    ProbabilityCalibrator,
    TemperatureCalibrator,
    calibrator_from_dict,
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
    make_calibrator,
)
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config_dict
from hybrid_classifier.loop.curate import CurateStage, LabeledRow, SplitLeakError
from hybrid_classifier.loop.error_analysis import (
    build_error_signature,
    collect_top_misses,
    strip_error_analysis_text,
)
from hybrid_classifier.models import Item, OperatingProfile, Prediction, ProfileDecision, ThresholdBand
from hybrid_classifier.search.complementarity import analyze_complementarity, format_collate_markdown
from hybrid_classifier.search.protocol import TrialResult
from hybrid_classifier.telemetry.bundles import collate_inputs


def _make_dataset(n: int = 36, secret_prefix: str = "SECRET_PAYLOAD") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(n):
        if i % 2 == 0:
            rows.append(
                {
                    "id": f"api-{i:03d}",
                    "text": f"{secret_prefix} http router rest api endpoint json controller {i}",
                    "labels": ["layer.api"],
                    "group": f"repo-{i // 2}",
                }
            )
        else:
            rows.append(
                {
                    "id": f"ui-{i:03d}",
                    "text": f"{secret_prefix} button render react component modal layout css {i}",
                    "labels": ["layer.ui"],
                    "group": f"repo-{i // 2}",
                }
            )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_config(
    path: Path,
    *,
    state_dir: Path,
    artifact_dir: Path,
    calibration_method: str = "none",
    include_text: bool = True,
) -> Path:
    cfg_text = f"""
[runtime]
artifact_dir = "{artifact_dir.as_posix()}"
state_dir = "{state_dir.as_posix()}"
max_workers = 2

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64

[classifiers.demo.features]
type = "text"
include_text = {"true" if include_text else "false"}

[classifiers.demo.head]
type = "linear_logistic"
learning_rate = 0.4
epochs = 40
l2 = 0.01

[classifiers.demo.calibration]
method = "{calibration_method}"
bins = 10

[classifiers.demo.profiles.recall]
preset = "recall"

[classifiers.demo.profiles.balanced]
preset = "balanced"

[classifiers.demo.profiles.precision]
preset = "precision"
"""
    path.write_text(cfg_text.strip() + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. 3-way train / val / untouched test split
# ---------------------------------------------------------------------------


def test_curate_three_way_stratified_keeps_heldout_untouched() -> None:
    raw = _make_dataset(36)
    rows = [
        LabeledRow(
            item=Item(id=str(r["id"]), text=str(r["text"])),
            labels=tuple(str(x) for x in r["labels"]),  # type: ignore[arg-type]
            group=str(r["group"]),
        )
        for r in raw
    ]
    two_way = CurateStage(heldout_fraction=0.25, seed=7).run("demo", rows)
    three_way = CurateStage(heldout_fraction=0.25, val_fraction=0.25, seed=7).run("demo", rows)

    assert not two_way.has_val
    assert two_way.val_split_method == "none"
    assert three_way.has_val
    assert three_way.val_split_method == "stratified_group"
    # untouched test/heldout split must be identical to the 2-way heldout split.
    assert [r.item.id for r in three_way.heldout] == [r.item.id for r in two_way.heldout]
    # train + val together equal the original 2-way train split, with zero group overlap.
    assert {r.item.id for r in three_way.train} | {r.item.id for r in three_way.val} == {
        r.item.id for r in two_way.train
    }
    train_groups = {r.group for r in three_way.train}
    val_groups = {r.group for r in three_way.val}
    held_groups = {r.group for r in three_way.heldout}
    assert not (train_groups & val_groups)
    assert not (val_groups & held_groups)
    assert not (train_groups & held_groups)


def test_curate_explicit_val_rejects_train_and_heldout_leaks() -> None:
    raw = _make_dataset(12)
    rows = [
        LabeledRow(
            item=Item(id=str(r["id"]), text=str(r["text"])),
            labels=tuple(str(x) for x in r["labels"]),  # type: ignore[arg-type]
            group=str(r["group"]),
        )
        for r in raw
    ]
    train = rows[:6]
    val = rows[6:8]
    heldout = rows[8:]

    split = CurateStage().run("demo", train, heldout, val)
    assert split.has_val
    assert split.val_split_method == "explicit_val"
    assert len(split.train) == 6
    assert len(split.val) == 2
    assert len(split.heldout) == 4

    with pytest.raises(SplitLeakError, match="val leak into train"):
        CurateStage().run("demo", train, heldout, [train[0], val[0]])

    with pytest.raises(SplitLeakError, match="held-out leak into val"):
        CurateStage().run("demo", train, heldout, [val[0], heldout[0]])


# ---------------------------------------------------------------------------
# 2. probability calibration strategies + ECE / brier + config validation
# ---------------------------------------------------------------------------


def test_calibration_strategies_protocol_roundtrip_and_quality() -> None:
    # overconfident raw probabilities: true rate is ~0.65 for high scores and ~0.35 for low scores.
    scores: list[dict[str, float]] = []
    gold: list[list[str]] = []
    for i in range(40):
        if i < 20:
            scores.append({"a": 0.96, "b": 0.04})
            gold.append(["a"] if i % 3 != 0 else ["b"])
        else:
            scores.append({"a": 0.05, "b": 0.95})
            gold.append(["b"] if i % 3 != 0 else ["a"])

    raw_ece = compute_ece(scores, gold)
    raw_brier = compute_brier_score(scores, gold)
    assert raw_ece > 0.15

    for method in CALIBRATION_METHODS:
        cal = make_calibrator(method)
        assert isinstance(cal, ProbabilityCalibrator)
        cal.fit(scores, gold)
        out = cal.transform(scores)
        assert len(out) == len(scores)
        for row in out:
            for p in row.values():
                assert 0.0 <= p <= 1.0

        # round-trip serialization.
        restored = calibrator_from_dict(cal.to_dict())
        assert restored.name == method
        for got, exp in zip(restored.transform(scores[:3]), out[:3]):
            assert got == pytest.approx(exp, abs=1e-4)

        metrics = compute_calibration_metrics(out, gold, method=method, raw_scores=scores)
        assert metrics.ece_before == raw_ece
        assert metrics.brier_before == raw_brier
        if method != "none":
            assert metrics.ece < raw_ece
            assert metrics.brier_score < raw_brier


def test_isotonic_calibrator_is_monotonic_and_platt_handles_single_class() -> None:
    scores = [{"a": p / 10.0} for p in range(1, 10)]
    gold = [["a"] if p in (3, 5, 6, 8, 9) else [] for p in range(1, 10)]
    iso = IsotonicCalibrator().fit(scores, gold)
    grid = [{"a": i / 20.0} for i in range(21)]
    vals = [r["a"] for r in iso.transform(grid)]
    assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))

    # single-class validation slice must not crash or produce NaNs.
    platt = PlattCalibrator().fit([{"a": 0.8}, {"a": 0.4}], [["a"], ["a"]])
    out = platt.transform([{"a": 0.8}, {"a": 0.4}])
    assert out[0]["a"] == pytest.approx(0.8, abs=1e-5)


def test_config_calibration_validation_and_cli_valid_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="unknown calibration.method"):
        load_config_dict(
            {
                "classifiers": {
                    "demo": {
                        "labels": ["a", "b"],
                        "default_profile": "balanced",
                        "calibration": {"method": "bogus"},
                        "profiles": {"balanced": {"preset": "balanced"}},
                    }
                }
            }
        )

    with pytest.raises(SystemExit) as exc:
        cli_main(["search", "--calibration", "bogus"])
    assert exc.value.code == 2
    err = json.loads(capsys.readouterr().err)
    assert err["valid_options"] == ["none", "temperature", "platt", "isotonic"]


# ---------------------------------------------------------------------------
# 3. error complementarity analysis + hc collate json & markdown
# ---------------------------------------------------------------------------


def test_complementarity_identifies_hybrid_ensemble_and_per_class_router() -> None:
    # 6 items: trial A misses i4,i5 (strong on layer.api), trial B misses i0,i1 (strong on layer.ui).
    t_a = TrialResult(
        trial_id="t-hash",
        config_key="k-hash",
        env_id="env-cpu",
        host_class="workstation",
        rung=0,
        data_fraction=1.0,
        status="ok",
        metrics={"micro_f1": 0.67},
        spec={"encoder": {"type": "hash_projection"}, "head": {"type": "linear_logistic"}},
        error_signature={
            "split": "val",
            "split_hash": "abc123",
            "n_items": 6,
            "missed_count": 2,
            "missed_ids": ["i4", "i5"],
            "per_label_f1": {"layer.api": 1.0, "layer.ui": 0.4},
        },
    )
    t_b = TrialResult(
        trial_id="t-st",
        config_key="k-st",
        env_id="env-gpu",
        host_class="workstation",
        rung=0,
        data_fraction=1.0,
        status="ok",
        metrics={"micro_f1": 0.67},
        spec={"encoder": {"type": "sentence_transformer"}, "head": {"type": "prototype"}},
        error_signature={
            "split": "val",
            "split_hash": "abc123",
            "n_items": 6,
            "missed_count": 2,
            "missed_ids": ["i0", "i1"],
            "per_label_f1": {"layer.api": 0.4, "layer.ui": 1.0},
        },
    )

    comp = analyze_complementarity([t_a, t_b])
    assert comp["available"] is True
    assert comp["n_items"] == 6
    top = comp["top_pairs"][0]
    assert top["diversity"] == "different_encoder_and_head"
    assert top["oracle_combined_accuracy"] == pytest.approx(1.0)
    assert top["best_single_accuracy"] == pytest.approx(4 / 6, abs=1e-5)
    assert top["complementary_gain"] == pytest.approx(2 / 6, abs=1e-5)
    assert top["disagreement_rate"] == pytest.approx(4 / 6, abs=1e-5)
    assert comp["recommendation"]["kind"] == "hybrid_ensemble"
    assert comp["per_class_winners"]["layer.api"]["trial_id"] == "t-hash"
    assert comp["per_class_winners"]["layer.ui"]["trial_id"] == "t-st"
    assert comp["per_class_routing"]["macro_f1_gain"] == pytest.approx(0.3, abs=1e-5)


def test_complementarity_gracefully_handles_legacy_trials_without_error_signature() -> None:
    legacy = [
        TrialResult(
            trial_id=f"old-{i}",
            config_key=f"k-{i}",
            env_id="env-1",
            host_class="workstation",
            rung=0,
            data_fraction=1.0,
            status="ok",
            metrics={"micro_f1": 0.8},
        )
        for i in range(3)
    ]
    comp = analyze_complementarity(legacy)
    assert comp["available"] is False
    assert comp["recommendation"]["kind"] == "unavailable"


# ---------------------------------------------------------------------------
# 4. top-miss error analysis + privacy guard (include_text = false & bundles)
# ---------------------------------------------------------------------------


def test_collect_top_misses_ranking_and_include_text_privacy_guard() -> None:
    items = [
        Item(id="item-fp-high", text="SECRET_RAW_CODE_FP_HIGH"),
        Item(id="item-fp-low", text="SECRET_RAW_CODE_FP_LOW"),
        Item(id="item-fn-worst", text="SECRET_RAW_CODE_FN_WORST"),
    ]
    prof = OperatingProfile(
        name="balanced",
        preset="balanced",
        default_band=ThresholdBand(low=0.4, high=0.6),
    )
    preds = [
        Prediction(
            classifier="demo",
            item_id="item-fp-high",
            scores={"a": 0.95},
            by_profile={"balanced": ProfileDecision(profile="balanced", preset="balanced", decisions={"a": "accept"}, accepted_labels=("a",), gray_labels=(), escalated=False)},
        ),
        Prediction(
            classifier="demo",
            item_id="item-fp-low",
            scores={"a": 0.65},
            by_profile={"balanced": ProfileDecision(profile="balanced", preset="balanced", decisions={"a": "accept"}, accepted_labels=("a",), gray_labels=(), escalated=False)},
        ),
        Prediction(
            classifier="demo",
            item_id="item-fn-worst",
            scores={"a": 0.05},
            by_profile={"balanced": ProfileDecision(profile="balanced", preset="balanced", decisions={"a": "reject"}, accepted_labels=(), gray_labels=(), escalated=False)},
        ),
    ]
    gold = [[], [], ["a"]]

    ea_no_text = collect_top_misses(
        items,
        preds,
        gold,
        profile_name="balanced",
        operating_profile=prof,
        top_k=5,
        include_text=False,
    ).to_dict()
    assert ea_no_text["total_false_positives"] == 2
    assert ea_no_text["total_false_negatives"] == 1
    assert ea_no_text["worst_false_positives"][0]["item_id"] == "item-fp-high"
    assert ea_no_text["worst_false_negatives"][0]["item_id"] == "item-fn-worst"
    assert "SECRET_RAW_CODE" not in json.dumps(ea_no_text)

    ea_with_text = collect_top_misses(
        items,
        preds,
        gold,
        profile_name="balanced",
        operating_profile=prof,
        top_k=5,
        include_text=True,
    ).to_dict()
    assert "snippet" in ea_with_text["worst_false_positives"][0]
    stripped = strip_error_analysis_text(ea_with_text)
    assert stripped is not None
    assert "SECRET_RAW_CODE" not in json.dumps(stripped)


# ---------------------------------------------------------------------------
# 5. end-to-end CLI: hc search + hc collate + hc loop run + hc eval
# ---------------------------------------------------------------------------


def test_e2e_search_val_calibration_collate_and_bundle_privacy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "DO_NOT_LEAK_INTO_BUNDLE_999"
    data_path = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(36, secret_prefix=secret))
    cfg_path = _write_config(
        tmp_path / "hc.toml",
        state_dir=tmp_path / "state",
        artifact_dir=tmp_path / "artifacts",
        include_text=True,
    )
    b1 = tmp_path / "bundle_mc.json"
    b2 = tmp_path / "bundle_grid.json"

    code1 = cli_main(
        [
            "search",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(data_path),
            "--val-fraction",
            "0.25",
            "--calibration",
            "temperature",
            "--strategy",
            "monte_carlo",
            "--trials",
            "4",
            "--workers",
            "2",
            "--top-misses",
            "5",
            "--out-bundle",
            str(b1),
        ]
    )
    assert code1 == 0
    rep1 = json.loads(capsys.readouterr().out)
    assert rep1["split_mode"] == "train_val_test"
    assert rep1["calibration_method"] == "temperature"
    assert rep1["test_evaluation"] is not None
    assert rep1["test_evaluation"]["split"] == "test"
    assert "ece" in rep1["test_evaluation"]["metrics"]
    assert "brier_score" in rep1["test_evaluation"]["metrics"]
    assert rep1["error_analysis"] is not None
    assert all("ece" in t["metrics"] and "brier_score" in t["metrics"] for t in rep1["trials"])
    assert all(t["calibration"]["fit_split"] == "val" for t in rep1["trials"])
    assert all(t["error_signature"]["split"] == "val" for t in rep1["trials"])
    # raw payload must never leak into telemetry bundle.
    assert secret not in b1.read_text(encoding="utf-8")

    code2 = cli_main(
        [
            "search",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(data_path),
            "--val-fraction",
            "0.25",
            "--calibration",
            "isotonic",
            "--strategy",
            "grid",
            "--trials",
            "4",
            "--workers",
            "2",
            "--out-bundle",
            str(b2),
        ]
    )
    assert code2 == 0
    capsys.readouterr()

    code_col = cli_main(["collate", "--input", str(b1), "--input", str(b2)])
    assert code_col == 0
    merged = json.loads(capsys.readouterr().out)
    ss = merged["search_summary"]
    assert ss["complementarity"]["available"] is True
    assert ss["complementarity"]["comparable_trials"] >= 2
    assert len(ss["test_evaluations"]) == 2
    assert ss["error_analysis"] is not None
    assert secret not in json.dumps(merged)

    code_md = cli_main(["collate", "--input", str(b1), "--input", str(b2), "--format", "markdown"])
    assert code_md == 0
    md_out = capsys.readouterr().out
    assert "# collate report" in md_out
    assert "## error complementarity" in md_out


def test_e2e_loop_run_and_eval_with_val_calibration_and_top_misses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "HIDDEN_SIGNAL_ONLY_TEXT_777"
    data_path = _write_jsonl(tmp_path / "data.jsonl", _make_dataset(36, secret_prefix=secret))
    cfg_path = _write_config(
        tmp_path / "hc.toml",
        state_dir=tmp_path / "state",
        artifact_dir=tmp_path / "artifacts",
        include_text=False,
    )

    code = cli_main(
        [
            "loop",
            "run",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(data_path),
            "--val-fraction",
            "0.25",
            "--calibration",
            "platt",
            "--top-misses",
            "5",
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["split"]["val_items"] > 0
    assert out["split"]["val_split_method"] == "stratified_group"
    assert out["prob_calibration"]["method"] == "platt"
    assert out["prob_calibration"]["fit_split"] == "val"
    assert "ece" in out["prob_calibration"]["heldout"]
    assert out["error_analysis"] is not None
    assert secret not in json.dumps(out)

    code_eval = cli_main(
        [
            "eval",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(data_path),
            "--top-misses",
            "3",
        ]
    )
    assert code_eval == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert "error_analysis" in eval_out
    assert secret not in json.dumps(eval_out)
