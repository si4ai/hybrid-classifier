"""Tests for the five-stage self-improvement loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config import load_config_dict
from hybrid_classifier.heads.prototype import PrototypeHead
from hybrid_classifier.loop import (
    STAGE_ORDER,
    CurateStage,
    LabeledRow,
    LoopPipeline,
    PromotionGate,
    PromotionStore,
    SplitLeakError,
    assert_disjoint,
    make_trainer,
    rows_from_records,
)
from hybrid_classifier.loop.evaluate import HeldoutEvaluation, ProfileEvaluation
from hybrid_classifier.models import EvalMetrics, Item
from hybrid_classifier.runtime import ArtifactStore, ClassifierCatalog

API = [
    "http api rest endpoint json handler",
    "fastapi route controller api request",
    "graphql api schema resolver endpoint",
    "rest api auth token endpoint response",
    "api gateway route handler json body",
    "openapi api spec endpoint client",
]
UI = [
    "react button dom widget ui component",
    "css modal stylesheet view ui layout",
    "ui dropdown menu widget render page",
    "frontend ui component css theme view",
    "html page ui button click widget",
    "vue ui component template style page",
]


def _records(prefix: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, text in enumerate(API):
        rows.append({"id": f"{prefix}-api-{i}", "text": f"{text} {prefix}{i}", "labels": ["layer.api"], "group": f"{prefix}-ga{i}"})
    for i, text in enumerate(UI):
        rows.append({"id": f"{prefix}-ui-{i}", "text": f"{text} {prefix}{i}", "labels": ["layer.ui"], "group": f"{prefix}-gu{i}"})
    return rows


def _catalog(tmp_path: Path, preset: str = "recall") -> tuple[ClassifierCatalog, Path]:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "demo": {
                    "labels": ["layer.api", "layer.ui"],
                    "default_profile": preset,
                    "active_profiles": ["recall", "balanced", "precision"],
                    "encoder": {"type": "hash_projection", "dims": 64},
                }
            },
        }
    )
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "{preset}"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64
""",
        encoding="utf-8",
    )
    return ClassifierCatalog(cfg), cfg_path


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# ---- stage 1: curate -------------------------------------------------------


def test_curate_group_split_is_disjoint_and_deterministic() -> None:
    rows = rows_from_records(_records("a") + _records("b"))
    stage = CurateStage(heldout_fraction=0.3, seed=7)
    first = stage.run("demo", rows)
    second = stage.run("demo", rows)
    assert first.manifest_hash == second.manifest_hash
    assert first.train and first.heldout
    assert_disjoint(first.train, first.heldout)
    train_groups = {r.group for r in first.train}
    assert not (train_groups & {r.group for r in first.heldout})


def test_curate_rejects_heldout_leak_by_content_id_and_group() -> None:
    train = rows_from_records(_records("a"))
    leaked_content = [LabeledRow(item=Item(id="other", text=train[0].item.text), labels=())]
    with pytest.raises(SplitLeakError):
        CurateStage().run("demo", train, leaked_content)
    leaked_id = [LabeledRow(item=Item(id=train[1].item.id, text="different text"), labels=())]
    with pytest.raises(SplitLeakError):
        CurateStage().run("demo", train, leaked_id)
    leaked_group = [
        LabeledRow(item=Item(id="g", text="new text here"), labels=(), group=train[2].group)
    ]
    with pytest.raises(SplitLeakError):
        assert_disjoint(train, leaked_group)
    with pytest.raises(SplitLeakError):
        CurateStage().run("demo", train, rows_from_records(_records("b"))[:0] + leaked_group)


def test_curate_drops_duplicates_within_pool() -> None:
    rows = rows_from_records(_records("a"))
    split = CurateStage(heldout_fraction=0.3).run("demo", rows + rows[:2])
    assert split.dropped_duplicates == 2


# ---- stages 2-5: end to end ------------------------------------------------


@pytest.mark.parametrize("trainer", ["linear_logistic", "prototype"])
def test_loop_end_to_end_promotes_first_candidate(tmp_path: Path, trainer: str) -> None:
    catalog, _ = _catalog(tmp_path)
    pipeline = LoopPipeline(catalog, "demo", trainer=make_trainer(trainer), heldout_fraction=0.3)
    rows = rows_from_records(_records("a") + _records("b"))
    heldout = rows_from_records(_records("h"))
    result = pipeline.run(rows, heldout)

    assert result.decision == "promote"
    assert result.candidate_version == "v0001"
    assert result.current_version == "v0001"
    assert result.incumbent_version is None
    assert [t["stage"] for t in result.telemetry] == list(STAGE_ORDER)
    for t in result.telemetry:
        assert t["resources"]["stage"] == f"loop.{t['stage']}"
        assert "bottleneck" in t["resources"]
        assert t["elapsed_ms"] >= 0.0
    assert set(result.calibration) == {"recall", "balanced", "precision"}
    assert result.calibration["recall"]["preferred_error"] == "false_positive"
    assert result.calibration["precision"]["preferred_error"] == "false_negative"
    assert result.calibration["balanced"]["preferred_error"] == "equal"
    cand = result.candidate_eval
    assert cand is not None
    for prof in ("recall", "balanced", "precision"):
        m = cand["by_profile"][prof]
        for key in ("precision", "recall", "micro_f1", "per_label", "gray_zone_rate"):
            assert key in m
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    assert store.current_version() == "v0001"
    if trainer == "prototype":
        _, head, _ = store.load_current()
        assert isinstance(head, PrototypeHead)
    audit = (tmp_path / "state" / "demo" / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(audit[-1])["decision"] == "promote"
    # The promoted artifact serves through the catalog.
    preds = catalog.predict("demo", [Item(id="q", text="http api rest endpoint")], profiles=["recall"])
    assert preds[0].artifact_version == "v0001"


def _eval(profile: str, preset: str, precision: float, recall: float, f1: float) -> HeldoutEvaluation:
    return HeldoutEvaluation(
        classifier="demo",
        model="x",
        heldout_items=4,
        by_profile={
            profile: ProfileEvaluation(
                profile=profile,
                preset=preset,
                metrics=EvalMetrics(
                    classifier="demo",
                    profile=profile,
                    precision=precision,
                    recall=recall,
                    micro_f1=f1,
                    macro_f1=f1,
                    zero_f1_count=0,
                ),
                gray_zone_rate=0.0,
            )
        },
    )


def test_gate_floor_and_regression_rules() -> None:
    gate = PromotionGate(precision_floor=0.45, recall_floor=0.6)
    # No incumbent: meeting the floor is enough.
    assert gate.decide(
        gate_profile="recall", candidate=_eval("recall", "recall", 0.5, 0.9, 0.64), incumbent=None
    ).promote
    # Floor missed.
    assert not gate.decide(
        gate_profile="recall", candidate=_eval("recall", "recall", 0.3, 0.9, 0.45), incumbent=None
    ).promote
    # Incumbent better on the objective: reject.
    worse = gate.decide(
        gate_profile="precision",
        candidate=_eval("precision", "precision", 0.7, 0.8, 0.75),
        incumbent=_eval("precision", "precision", 0.9, 0.8, 0.85),
    )
    assert not worse.promote
    # Leak fails the gate regardless.
    assert not gate.decide(
        gate_profile="recall",
        candidate=_eval("recall", "recall", 0.9, 0.9, 0.9),
        incumbent=None,
        disjoint=False,
    ).promote


def test_loop_rejects_regressed_candidate_and_keeps_incumbent(tmp_path: Path) -> None:
    catalog, _ = _catalog(tmp_path)
    pipeline = LoopPipeline(catalog, "demo", heldout_fraction=0.3)
    heldout = rows_from_records(_records("h"))
    first = pipeline.run(rows_from_records(_records("a") + _records("b")), heldout)
    assert first.decision == "promote"

    # Second run trains on mislabeled data, so the candidate regresses on held-out.
    bad = []
    for rec in _records("a") + _records("b"):
        flipped = dict(rec)
        flipped["labels"] = ["layer.ui"] if rec["labels"] == ["layer.api"] else ["layer.api"]
        bad.append(flipped)
    second = LoopPipeline(catalog, "demo", heldout_fraction=0.3).run(
        rows_from_records(bad), heldout
    )
    assert second.decision == "reject"
    assert second.incumbent_version == "v0001"
    assert second.candidate_version == "v0002"
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    assert store.current_version() == "v0001"
    assert "v0002" in store.list_versions()
    assert second.current_version == "v0001"


def test_rollback_returns_to_previous_promoted_skipping_rejected(tmp_path: Path) -> None:
    catalog, _ = _catalog(tmp_path)
    heldout = rows_from_records(_records("h"))
    good = rows_from_records(_records("a") + _records("b"))
    assert LoopPipeline(catalog, "demo").run(good, heldout).decision == "promote"

    bad = []
    for rec in _records("a") + _records("b"):
        flipped = dict(rec)
        flipped["labels"] = ["layer.ui"] if rec["labels"] == ["layer.api"] else ["layer.api"]
        bad.append(flipped)
    assert LoopPipeline(catalog, "demo").run(rows_from_records(bad), heldout).decision == "reject"

    # Retrain on the original good data plus more of the same distribution: ties the incumbent.
    more = good + rows_from_records(_records("c"))
    third = LoopPipeline(catalog, "demo").run(more, heldout)
    assert third.decision == "promote"
    assert third.current_version == "v0003"

    store = ArtifactStore(tmp_path / "artifacts", "demo")
    promotions = PromotionStore(store)
    assert promotions.history() == ["v0001", "v0003"]
    target = LoopPipeline(catalog, "demo").rollback()
    assert target == "v0001"
    assert store.current_version() == "v0001"
    with pytest.raises(RuntimeError):
        LoopPipeline(catalog, "demo").rollback()


def test_loop_run_detects_leak_via_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, cfg_path = _catalog(tmp_path)
    rows = _records("a") + _records("b")
    _write_jsonl(tmp_path / "train.jsonl", rows)
    _write_jsonl(tmp_path / "heldout.jsonl", rows[:1])
    code = main(
        [
            "loop",
            "run",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(tmp_path / "train.jsonl"),
            "--heldout",
            str(tmp_path / "heldout.jsonl"), "--json"]
    )
    assert code == 2
    assert "leak" in capsys.readouterr().err


def test_cli_loop_run_and_rollback(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, cfg_path = _catalog(tmp_path)
    _write_jsonl(tmp_path / "all.jsonl", _records("a") + _records("b") + _records("c"))
    assert (
        main(
            [
                "loop",
                "run",
                "--config",
                str(cfg_path),
                "--classifier",
                "demo",
                "--input",
                str(tmp_path / "all.jsonl"),
                "--trainer",
                "prototype", "--json"]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] in {"promote", "reject"}
    assert [t["stage"] for t in out["telemetry"]] == list(STAGE_ORDER)
    with pytest.raises(SystemExit) as exc:
        main(["loop", "--help", "--json"])
    assert exc.value.code == 0


# ---- rollback guard: only promoted versions can become current ---------------


def _flipped(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for rec in rows:
        flipped = dict(rec)
        flipped["labels"] = ["layer.ui"] if rec["labels"] == ["layer.api"] else ["layer.api"]
        out.append(flipped)
    return out


def _rollback_cli(cfg_path: Path, *extra: str) -> int:
    return main(
        ["loop", "rollback", "--config", str(cfg_path), "--classifier", "demo", *extra, "--json"]
    )


def test_rollback_refuses_gate_rejected_version_and_skips_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reproduce the 0.1.0 remeasure sequence: promote, reject, --to-version rejected, promote, default rollback."""

    catalog, cfg_path = _catalog(tmp_path)
    heldout = rows_from_records(_records("h"))
    good = rows_from_records(_records("a") + _records("b"))
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    promotions = PromotionStore(store)

    first = LoopPipeline(catalog, "demo").run(good, heldout)
    assert first.decision == "promote" and first.current_version == "v0001"

    second = LoopPipeline(catalog, "demo").run(rows_from_records(_flipped(_records("a") + _records("b"))), heldout)
    assert second.decision == "reject" and second.candidate_version == "v0002"
    assert store.current_version() == "v0001"

    capsys.readouterr()
    assert _rollback_cli(cfg_path, "--to-version", "v0002") == 2
    err = capsys.readouterr().err
    assert "never promoted" in err and "v0002" in err
    assert store.current_version() == "v0001"
    assert promotions.history() == ["v0001"]

    third = LoopPipeline(catalog, "demo").run(good + rows_from_records(_records("c")), heldout)
    assert third.decision == "promote" and third.current_version == "v0003"

    assert _rollback_cli(cfg_path) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["current_version"] == "v0001"
    assert store.current_version() == "v0001"
    assert "v0002" not in promotions.history()


def test_rollback_to_promoted_version_still_works(tmp_path: Path) -> None:
    catalog, _ = _catalog(tmp_path)
    heldout = rows_from_records(_records("h"))
    good = rows_from_records(_records("a") + _records("b"))
    assert LoopPipeline(catalog, "demo").run(good, heldout).decision == "promote"
    second = LoopPipeline(catalog, "demo").run(good + rows_from_records(_records("c")), heldout)
    assert second.decision == "promote"
    later = second.current_version
    assert later is not None and later != "v0001"
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    assert LoopPipeline(catalog, "demo").rollback("v0001") == "v0001"
    # The later version was promoted earlier and dropped from the recorded history by the rollback.
    assert LoopPipeline(catalog, "demo").rollback(later) == later
    assert store.current_version() == later
    assert PromotionStore(store).history() == ["v0001", later]


def test_rollback_repairs_history_polluted_by_rejected_version(tmp_path: Path) -> None:
    """A history written by the buggy 0.1.0 rollback must not lead back to a rejected version."""

    catalog, _ = _catalog(tmp_path)
    heldout = rows_from_records(_records("h"))
    good = rows_from_records(_records("a") + _records("b"))
    assert LoopPipeline(catalog, "demo").run(good, heldout).decision == "promote"
    assert LoopPipeline(catalog, "demo").run(rows_from_records(_flipped(_records("a") + _records("b"))), heldout).decision == "reject"
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    promotions = PromotionStore(store)

    # Simulate the old bug: the rejected v0002 was made current and appended to history.
    store._swap_current("v0002")
    promotions._write_history(["v0001", "v0002"])
    assert LoopPipeline(catalog, "demo").rollback() == "v0001"
    assert store.current_version() == "v0001"

    # Polluted history with a later promoted version on top.
    store._swap_current("v0001")
    promotions._write_history(["v0001"])
    third = LoopPipeline(catalog, "demo").run(good + rows_from_records(_records("c")), heldout)
    assert third.decision == "promote"
    promoted_third = third.current_version
    promotions._write_history(["v0001", "v0002", promoted_third])
    assert LoopPipeline(catalog, "demo").rollback() == "v0001"
    assert store.current_version() == "v0001"
    assert promotions.history() == ["v0001"]


def test_rollback_accepts_version_trained_outside_loop(tmp_path: Path) -> None:
    catalog, _ = _catalog(tmp_path)
    items = [Item(id=str(r["id"]), text=str(r["text"])) for r in _records("t")]
    labels = [list(r["labels"]) for r in _records("t")]  # type: ignore[arg-type]
    trained = catalog.train("demo", items, labels)
    heldout = rows_from_records(_records("h"))
    good = rows_from_records(_records("a") + _records("b"))
    result = LoopPipeline(catalog, "demo").run(good, heldout)
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    assert result.decision == "promote"
    assert LoopPipeline(catalog, "demo").rollback() == trained
    assert store.current_version() == trained
    # and an explicit rollback back to it is accepted as well
    assert LoopPipeline(catalog, "demo").rollback(result.current_version) == result.current_version
    assert LoopPipeline(catalog, "demo").rollback(trained) == trained
    assert store.current_version() == trained
