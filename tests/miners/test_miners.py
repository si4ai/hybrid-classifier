"""domain miners tests: protocol, EscalationLogMiner, HardNegativeMiner, leak-proof loop integration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.curate import LabeledRow, merge_mined_rows
from hybrid_classifier.loop.pipeline import LoopPipeline
from hybrid_classifier.miners import (
    EscalationLogMiner,
    HardNegativeMiner,
    MinedItem,
    MinerAdapter,
    MinerRegistry,
    ScoredSample,
    default_miner_registry,
)
from hybrid_classifier.models import Item
from hybrid_classifier.protocols import MinerAdapter as CoreMinerAdapter
from hybrid_classifier.runtime import ClassifierCatalog


def test_miner_protocol_and_registry(tmp_path: Path) -> None:
    reg = default_miner_registry()
    assert "escalation_log" in reg.names()
    assert "hard_negative" in reg.names()

    esc = EscalationLogMiner(tmp_path / "missing.jsonl")
    hn = HardNegativeMiner(samples=[])
    assert isinstance(esc, MinerAdapter)
    assert isinstance(esc, CoreMinerAdapter)
    assert isinstance(hn, MinerAdapter)
    assert isinstance(hn, CoreMinerAdapter)

    custom = MinerRegistry()
    custom.register("demo", lambda **kw: HardNegativeMiner(samples=[]))
    assert custom.has("demo")
    with pytest.raises(ValueError, match="already registered"):
        custom.register("demo", lambda **kw: HardNegativeMiner(samples=[]))
    with pytest.raises(KeyError, match="unknown miner kind"):
        custom.get("nope")


def test_escalation_log_miner_filtering_dedup_and_verdict_modes(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_file = log_dir / "esc.jsonl"
    records = [
        # judge-verified escalated row for clf_a
        {
            "classifier": "clf_a",
            "item_id": "e1",
            "text": "ambiguous routing error in gateway",
            "escalated": True,
            "gray_labels": ["ops"],
            "verdict": {"accepted_labels": ["ops"], "rejected_labels": []},
            "group": "repo-1",
        },
        # duplicate content with different id (should dedupe)
        {
            "classifier": "clf_a",
            "item_id": "e1-dup",
            "text": "ambiguous routing error in gateway",
            "escalated": True,
            "verdict": {"accepted_labels": ["ops"]},
            "group": "repo-1",
        },
        # unjudged gray item (excluded when require_verdict=True, included when False)
        {
            "classifier": "clf_a",
            "item_id": "e2",
            "text": "borderline billing timeout notice",
            "escalated": False,
            "gray_labels": ["billing"],
            "group": "repo-2",
        },
        # different classifier (filtered out when classifier="clf_a")
        {
            "classifier": "clf_b",
            "item_id": "e3",
            "text": "other classifier item",
            "escalated": True,
            "accepted_labels": ["other"],
        },
        # non-escalated non-gray row (skipped when only_escalated=True)
        {
            "classifier": "clf_a",
            "item_id": "e4",
            "text": "high confidence local item",
            "escalated": False,
            "gray_labels": [],
            "accepted_labels": ["ops"],
        },
    ]
    raw = "\n".join(json.dumps(r) for r in records) + "\n{not valid json\n"
    log_file.write_text(raw, encoding="utf-8")

    strict_miner = EscalationLogMiner(log_dir, classifier="clf_a", require_verdict=True)
    strict_items = strict_miner.mine_items(limit=10)
    assert [m.item.id for m in strict_items] == ["e1"]
    assert strict_items[0].labels == ("ops",)
    assert strict_items[0].has_label is True
    assert strict_items[0].reason == "judge_verdict"

    recall_miner = EscalationLogMiner(log_dir, classifier="clf_a", require_verdict=False)
    recall_items = recall_miner.mine_items(limit=10)
    assert {m.item.id for m in recall_items} == {"e1", "e2"}
    assert len(list(recall_miner.mine(limit=1))) == 1


def test_hard_negative_miner_priority_budget_and_jsonl(tmp_path: Path) -> None:
    samples = [
        # easy correct item (ignored)
        ScoredSample(
            item=Item(id="easy", text="clear positive"),
            scores={"ops": 0.95},
            gold_labels=("ops",),
            group="g1",
        ),
        # near-boundary item
        ScoredSample(
            item=Item(id="near", text="borderline case"),
            scores={"ops": 0.52},
            gold_labels=("ops",),
            group="g2",
        ),
        # confident false positive (hard negative)
        ScoredSample(
            item=Item(id="fp", text="confident wrong positive"),
            scores={"ops": 0.92},
            gold_labels=(),
            group="g3",
        ),
        # confident false negative (hard positive)
        ScoredSample(
            item=Item(id="fn", text="missed true positive"),
            scores={"ops": 0.08},
            gold_labels=("ops",),
            group="g4",
        ),
        # duplicate content of fp
        ScoredSample(
            item=Item(id="fp-dup", text="confident wrong positive"),
            scores={"ops": 0.91},
            gold_labels=(),
            group="g3",
        ),
    ]
    miner = HardNegativeMiner(
        samples=samples,
        high_confidence_fp_threshold=0.70,
        high_confidence_fn_threshold=0.30,
        boundary_center=0.50,
        boundary_margin=0.15,
    )
    all_mined = miner.mine_items(limit=10)
    assert [m.item.id for m in all_mined] == ["fn", "fp", "near"]
    assert all_mined[0].reason == "hard_positive_fn"
    assert all_mined[1].reason == "hard_negative_fp"
    assert all_mined[2].reason == "near_boundary"

    # strict budget caps to top-2 hardest errors.
    top2 = miner.mine_items(limit=2)
    assert len(top2) == 2
    assert {m.item.id for m in top2} == {"fn", "fp"}

    # JSONL loading path
    jsonl = tmp_path / "scored.jsonl"
    jsonl.write_text(
        json.dumps({"id": "j1", "text": "bad fp", "scores": {"ops": 0.88}, "labels": []}) + "\n",
        encoding="utf-8",
    )
    file_miner = HardNegativeMiner(path=jsonl)
    got = file_miner.mine_items(limit=5)
    assert len(got) == 1 and got[0].item.id == "j1"


def test_merge_mined_rows_prevents_heldout_leak() -> None:
    base_rows = [
        LabeledRow(item=Item(id="t1", text="train one"), labels=("ops",), group="g-train"),
    ]
    heldout_rows = [
        LabeledRow(item=Item(id="h1", text="heldout secret text"), labels=("ops",), group="g-heldout"),
    ]
    mined = [
        # overlaps by id
        MinedItem(item=Item(id="h1", text="other text"), labels=("ops",), group="g-ok", has_label=True),
        # overlaps by content_sha
        MinedItem(item=Item(id="m-sha", text="heldout secret text"), labels=("ops",), group="g-ok", has_label=True),
        # overlaps by group
        MinedItem(item=Item(id="m-grp", text="brand new text"), labels=("ops",), group="g-heldout", has_label=True),
        # unlabeled item (skipped)
        MinedItem(item=Item(id="m-unlab", text="unlabeled gray"), labels=(), group="g-new", has_label=False),
        # clean labeled item (kept)
        MinedItem(item=Item(id="m-clean", text="fresh mined example"), labels=("ops",), group="g-new", has_label=True),
    ]
    merged, added, skipped = merge_mined_rows(base_rows, mined, heldout_rows=heldout_rows)
    assert added == 1
    assert skipped == 3
    assert [r.item.id for r in merged] == ["t1", "m-clean"]


def test_loop_pipeline_and_cli_with_configured_miners(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    esc_log = tmp_path / "escalations.jsonl"
    esc_rows = [
        {
            "classifier": "triage",
            "item_id": "mined-1",
            "text": "mined gateway retry storm alert",
            "escalated": True,
            "accepted_labels": ["ops"],
            "group": "g-mined-1",
        },
        # shares group with explicit heldout row below -> must be excluded cleanly
        {
            "classifier": "triage",
            "item_id": "mined-leak",
            "text": "different text but heldout group",
            "escalated": True,
            "accepted_labels": ["ops"],
            "group": "g-heldout-0",
        },
    ]
    esc_log.write_text("\n".join(json.dumps(r) for r in esc_rows) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "miners.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"
max_workers = 2

[classifiers.triage]
labels = ["ops", "billing"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.triage.encoder]
type = "hash_projection"
encoder_id = "hash-m-v1"
dims = 64

[[classifiers.triage.miners]]
type = "escalation_log"
path = "{esc_log.as_posix()}"
limit = 50
require_verdict = true

[classifiers.triage.profiles.recall]
preset = "recall"

[classifiers.triage.profiles.balanced]
preset = "balanced"

[classifiers.triage.profiles.precision]
preset = "precision"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    assert len(cfg.classifiers["triage"].miners) == 1
    catalog = ClassifierCatalog(cfg)

    train_rows = [
        LabeledRow(item=Item(id=f"tr-ops-{i}", text=f"server outage pod restart {i}"), labels=("ops",), group=f"g-tr-{i}")
        for i in range(6)
    ] + [
        LabeledRow(item=Item(id=f"tr-bill-{i}", text=f"invoice payment charge receipt {i}"), labels=("billing",), group=f"g-tb-{i}")
        for i in range(6)
    ]
    heldout_rows = [
        LabeledRow(item=Item(id="ho-0", text="server outage pod crash heldout"), labels=("ops",), group="g-heldout-0"),
        LabeledRow(item=Item(id="ho-1", text="invoice payment refund heldout"), labels=("billing",), group="g-heldout-1"),
    ]

    pipeline = LoopPipeline(catalog, "triage", seed=3)
    res = pipeline.run(train_rows, heldout_rows)
    assert res.split["mined_items"] == 1
    assert res.split["mined_skipped_heldout"] == 1
    assert res.split["train_items"] == len(train_rows) + 1
    assert res.split["heldout_items"] == len(heldout_rows)

    # CLI --miner-log smoke test
    train_jsonl = tmp_path / "train.jsonl"
    heldout_jsonl = tmp_path / "heldout.jsonl"
    train_jsonl.write_text(
        "\n".join(
            json.dumps({"id": r.item.id, "text": r.item.text, "labels": list(r.labels), "group": r.group})
            for r in train_rows
        )
        + "\n",
        encoding="utf-8",
    )
    heldout_jsonl.write_text(
        "\n".join(
            json.dumps({"id": r.item.id, "text": r.item.text, "labels": list(r.labels), "group": r.group})
            for r in heldout_rows
        )
        + "\n",
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "loop",
            "run",
            "--config",
            str(cfg_path),
            "--classifier",
            "triage",
            "--input",
            str(train_jsonl),
            "--heldout",
            str(heldout_jsonl),
            "--miner-log",
            str(esc_log), "--json"]
    )
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["split"]["mined_items"] == 1
    assert cli_out["split"]["mined_skipped_heldout"] == 1
