"""pairwise similarity task recipe tests: features, head, multi-profile, judge, loop, CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config, load_config_dict
from hybrid_classifier.loop.curate import LabeledRow, SplitLeakError
from hybrid_classifier.loop.pipeline import build_loop
from hybrid_classifier.models import Item, JudgeRequest, JudgeVerdict
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks import default_registry, strategy_for
from hybrid_classifier.tasks.pairwise import (
    PAIRWISE_TASK,
    PairwisePrediction,
    cosine_similarity,
    extract_pair,
    pair_interaction_vector,
)


def _pairwise_toml(
    tmp_path: Path,
    *,
    task: str = "pairwise",
    judge_mode: str = "off",
    use_dict_signals: bool = False,
) -> Path:
    feat_block = ""
    if use_dict_signals:
        feat_block = (
            '[classifiers.dup_check.features]\n'
            'type = "dict_signals"\n'
            'signal_keys = ["token_overlap", "same_repo"]\n'
        )
    toml_text = f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"
max_workers = 2

[classifiers.dup_check]
task = "{task}"
labels = ["similar"]
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.dup_check.encoder]
type = "hash_projection"
encoder_id = "hash-pw-v1"
dims = 64

{feat_block}
[classifiers.dup_check.head]
type = "linear_logistic"
learning_rate = 0.3
epochs = 120
l2 = 0.01

[classifiers.dup_check.judge]
adapter = "noop"
mode = "{judge_mode}"
max_calls_per_run = 20

[classifiers.dup_check.profiles.recall]
preset = "recall"

[classifiers.dup_check.profiles.balanced]
preset = "balanced"

[classifiers.dup_check.profiles.precision]
preset = "precision"
"""
    cfg_path = tmp_path / "pairwise.toml"
    cfg_path.write_text(toml_text.strip() + "\n", encoding="utf-8")
    return cfg_path


def _sample_pairs() -> tuple[list[Item], list[list[str]]]:
    pos = [
        ("auth token expired during login", "login failed because auth token expired"),
        ("database connection pool exhausted", "connection pool exhausted for database"),
        ("cache eviction race on shard two", "race condition during shard two cache eviction"),
        ("retry backoff timeout in worker", "worker timeout during retry backoff"),
        ("billing invoice duplicate charge", "duplicate charge on billing invoice"),
        ("tls certificate handshake failed", "handshake failed for tls certificate"),
        ("search index stale after deploy", "stale search index right after deploy"),
        ("queue consumer lag spiked sharply", "sharp spike in queue consumer lag"),
    ]
    neg = [
        ("auth token expired during login", "quarterly revenue forecast spreadsheet"),
        ("database connection pool exhausted", "dark mode toggle button alignment"),
        ("cache eviction race on shard two", "marketing newsletter unsubscribe link"),
        ("retry backoff timeout in worker", "onboarding checklist for new hires"),
        ("billing invoice duplicate charge", "unit test coverage badge color"),
        ("tls certificate handshake failed", "lunch menu dietary preference survey"),
        ("search index stale after deploy", "office printer paper jam tray"),
        ("queue consumer lag spiked sharply", "annual holiday schedule calendar"),
    ]
    items: list[Item] = []
    labels: list[list[str]] = []
    for idx, (a, b) in enumerate(pos):
        items.append(
            Item(
                id=f"pos-{idx}",
                text=f"{a} || {b}",
                metadata={"left": a, "right": b, "token_overlap": 0.8, "same_repo": 1},
            )
        )
        labels.append(["similar"])
    for idx, (a, b) in enumerate(neg):
        items.append(
            Item(
                id=f"neg-{idx}",
                text=f"{a} || {b}",
                metadata={"left": a, "right": b, "token_overlap": 0.05, "same_repo": 0},
            )
        )
        labels.append([])
    return items, labels


class _AcceptJudge:
    name = "accept_judge"

    def __init__(self) -> None:
        self.calls: list[JudgeRequest] = []

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        out: list[JudgeVerdict] = []
        for req in requests:
            self.calls.append(req)
            out.append(
                JudgeVerdict(
                    item_id=req.item_id,
                    accepted_labels=tuple(req.candidate_labels),
                    rejected_labels=(),
                    judge_id=self.name,
                    notes="confirmed similar",
                )
            )
        return out


def test_registry_has_pairwise_and_all_eight_tasks() -> None:
    reg = default_registry()
    assert "pairwise" in reg.names()
    assert reg.get("similarity").name == PAIRWISE_TASK
    assert reg.get("pair").name == PAIRWISE_TASK
    assert strategy_for("pairwise").uses_numeric_target() is False
    expected = {
        "anomaly",
        "binary",
        "cascade",
        "classifier",
        "estimator",
        "multiclass",
        "pairwise",
        "ranker",
    }
    assert expected.issubset(set(reg.names()))


def test_extract_pair_and_interaction_features() -> None:
    assert extract_pair(Item(id="1", text="ignored", metadata={"left": "a", "right": "b"})) == ("a", "b")
    assert extract_pair(Item(id="2", text="ignored", metadata={"text_a": "x", "text_b": "y"})) == ("x", "y")
    assert extract_pair(Item(id="3", text="ignored", metadata={"pair": ["p", "q"]})) == ("p", "q")
    assert extract_pair(Item(id="4", text="first side || second side")) == ("first side", "second side")
    with pytest.raises(ValueError, match="requires metadata"):
        extract_pair(Item(id="5", text="no separator here"))

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    v_ab = pair_interaction_vector([1.0, 2.0], [2.0, 1.0], extra_signals=[0.5])
    v_ba = pair_interaction_vector([2.0, 1.0], [1.0, 2.0], extra_signals=[0.5])
    assert v_ab == pytest.approx(v_ba)


def test_pairwise_config_validation_rejects_multi_label() -> None:
    bad = {
        "classifiers": {
            "dup": {
                "task": "pairwise",
                "labels": ["similar", "exact"],
                "default_profile": "balanced",
            }
        }
    }
    with pytest.raises(ValueError, match="exactly one positive label"):
        load_config_dict(bad)


def test_pairwise_train_predict_signals_and_reload(tmp_path: Path) -> None:
    cfg = load_config(_pairwise_toml(tmp_path, use_dict_signals=True))
    catalog = ClassifierCatalog(cfg)
    items, labels = _sample_pairs()
    version = catalog.train("dup_check", items, labels, calibrate_bands=True)
    assert version == "v0001"

    preds = catalog.predict("dup_check", items, profiles=("recall", "balanced", "precision"), allow_judge=False)
    assert len(preds) == len(items)
    pos_scores = [p.similarity_score for p in preds[:8]]
    neg_scores = [p.similarity_score for p in preds[8:]]
    assert sum(pos_scores) / len(pos_scores) > sum(neg_scores) / len(neg_scores)
    for pred in preds:
        assert isinstance(pred, PairwisePrediction)
        assert pred.task == PAIRWISE_TASK
        assert set(pred.by_profile.keys()) == {"recall", "balanced", "precision"}
        assert -1.0 <= pred.cosine_similarity <= 1.0

    # reload from disk via a fresh catalog to verify ArtifactStore manifest + head loading.
    catalog2 = ClassifierCatalog(cfg)
    preds2 = catalog2.predict("dup_check", items[:2], allow_judge=False)
    assert preds2[0].similarity_score == pytest.approx(preds[0].similarity_score)
    metrics = catalog2.evaluate("dup_check", items, labels)
    assert set(metrics.keys()) == {"recall", "balanced", "precision"}


def test_pairwise_gray_zone_judge_escalation(tmp_path: Path) -> None:
    cfg = load_config(_pairwise_toml(tmp_path, judge_mode="sync"))
    catalog = ClassifierCatalog(cfg)
    items, labels = _sample_pairs()
    catalog.train("dup_check", items, labels, calibrate_bands=False)

    handle = catalog.load("dup_check")
    judge = _AcceptJudge()
    handle.judge = judge
    # widen balanced gray band so the test item reliably triggers judge escalation.
    from hybrid_classifier.models import OperatingProfile, ThresholdBand

    handle.profiles["balanced"] = OperatingProfile(
        name="balanced",
        preset="balanced",
        default_band=ThresholdBand(low=0.01, high=0.99, source="test"),
    )
    preds = handle.predict(items[:1], profiles=("balanced",), allow_judge=True)
    assert len(judge.calls) == 1
    assert preds[0].by_profile["balanced"].escalated is True
    assert preds[0].by_profile["balanced"].accepted_labels == ("similar",)


def test_pairwise_loop_and_leak_guard(tmp_path: Path) -> None:
    cfg = load_config(_pairwise_toml(tmp_path))
    catalog = ClassifierCatalog(cfg)
    items, labels = _sample_pairs()
    rows = [
        LabeledRow(item=item, labels=tuple(lbls), group=f"g-{idx % 8}")
        for idx, (item, lbls) in enumerate(zip(items, labels))
    ]
    loop = build_loop(catalog, "dup_check", heldout_fraction=0.25, seed=7)
    res = loop.run(rows)
    assert res.decision in {"promote", "reject"}
    assert res.candidate_version == "v0001"
    assert res.split["train_items"] > 0
    assert res.split["heldout_items"] > 0

    with pytest.raises(SplitLeakError):
        loop.run(rows[:8], heldout_rows=rows[:2])


def test_pairwise_cli_train_classify_eval_loop(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _pairwise_toml(tmp_path, task="similarity")
    items, labels = _sample_pairs()
    jsonl_path = tmp_path / "pairs.jsonl"
    lines = []
    for idx, (item, lbls) in enumerate(zip(items, labels)):
        lines.append(
            json.dumps(
                {
                    "id": item.id,
                    "left": item.metadata["left"],
                    "right": item.metadata["right"],
                    "labels": lbls,
                    "group": f"grp-{idx % 8}",
                }
            )
        )
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = cli_main(["train", "--config", str(cfg_path), "--classifier", "dup_check", "--input", str(jsonl_path), "--json"])
    assert rc == 0
    out_train = json.loads(capsys.readouterr().out)
    assert out_train["version"] == "v0001"

    rc = cli_main(
        [
            "classify",
            "--config",
            str(cfg_path),
            "--classifier",
            "dup_check",
            "--left",
            "auth token expired during login",
            "--right",
            "login failed because auth token expired",
            "--no-judge", "--json"]
    )
    assert rc == 0
    out_cls = json.loads(capsys.readouterr().out)
    assert out_cls[0]["task"] == "pairwise"
    assert "similarity_score" in out_cls[0]
    assert "cosine_similarity" in out_cls[0]

    rc = cli_main(["eval", "--config", str(cfg_path), "--classifier", "dup_check", "--input", str(jsonl_path), "--json"])
    assert rc == 0
    out_eval = json.loads(capsys.readouterr().out)
    assert "balanced" in out_eval

    rc = cli_main(["loop", "run", "--config", str(cfg_path), "--classifier", "dup_check", "--input", str(jsonl_path), "--json"])
    assert rc == 0
    out_loop = json.loads(capsys.readouterr().out)
    assert out_loop["classifier"] == "dup_check"
