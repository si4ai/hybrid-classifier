"""unit and integration tests for encoder fine-tuning recipes."""

from __future__ import annotations

import builtins
import math
from pathlib import Path
from typing import Any

import pytest

from hybrid_classifier.config.loader import load_config
from hybrid_classifier.encoders import (
    ContrastiveSetFitStrategy,
    FineTuneConfig,
    FineTunedEncoder,
    LoraFineTuneStrategy,
    ProjectionFineTuneStrategy,
    RECOMMENDED_CODE_ENCODERS,
    VALID_FINETUNE_STRATEGIES,
    build_contrastive_pairs,
    get_finetune_strategy,
    valid_finetune_strategies,
)
from hybrid_classifier.loop.curate import CuratedSplit, LabeledRow
from hybrid_classifier.models import Item
from hybrid_classifier.protocols import EncoderAdapter
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.search.protocol import TrialSpec
from hybrid_classifier.search.runner import ClassifierTrialEvaluator


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _sample_dataset() -> tuple[list[str], list[list[str]], list[str]]:
    texts = [
        "jwt oauth bearer token refresh session middleware",
        "login password hash verify auth cookie handler",
        "oauth2 client credentials token validation endpoint",
        "session auth middleware checks bearer jwt signature",
        "sql postgres select join index query planner",
        "database migration alter table foreign key schema",
        "sqlite transaction rollback cursor execute query",
        "orm model table column migration index constraint",
        "react component button css layout render hook",
        "html dom stylesheet responsive flexbox ui grid",
        "frontend browser state hook render component tree",
        "css grid layout typography button style component",
    ]
    label_sets = [
        ["auth"],
        ["auth"],
        ["auth"],
        ["auth"],
        ["db"],
        ["db"],
        ["db"],
        ["db"],
        ["ui"],
        ["ui"],
        ["ui"],
        ["ui"],
    ]
    return texts, label_sets, ["auth", "db", "ui"]


def test_finetune_config_validation_and_registry() -> None:
    assert valid_finetune_strategies() == ("projection_finetune", "contrastive", "lora")
    assert set(VALID_FINETUNE_STRATEGIES) == {"projection_finetune", "contrastive", "lora"}
    assert "jinaai/jina-embeddings-v2-base-code" in RECOMMENDED_CODE_ENCODERS
    assert "microsoft/codebert-base" in RECOMMENDED_CODE_ENCODERS

    with pytest.raises(ValueError, match="valid options"):
        FineTuneConfig(strategy="unknown_strat").validate()
    with pytest.raises(ValueError, match="valid options"):
        get_finetune_strategy("unknown_strat")
    with pytest.raises(ValueError, match="dims"):
        FineTuneConfig(dims=0).validate()
    with pytest.raises(ValueError, match="lora_dropout"):
        FineTuneConfig(lora_dropout=1.0).validate()

    code_cfg = FineTuneConfig(
        strategy="contrastive",
        model_name="jinaai/jina-embeddings-v2-base-code",
    )
    assert code_cfg.resolved_model_name() == "jinaai/jina-embeddings-v2-base-code"


def test_build_contrastive_pairs_balanced_and_deterministic() -> None:
    texts, label_sets, _ = _sample_dataset()
    p1 = build_contrastive_pairs(texts, label_sets, pairs_per_example=4, seed=7)
    p2 = build_contrastive_pairs(texts, label_sets, pairs_per_example=4, seed=7)
    assert p1 == p2
    pos = [p for p in p1 if p.similarity == 1.0]
    neg = [p for p in p1 if p.similarity == 0.0]
    assert len(pos) == len(texts) * 2
    assert len(neg) == len(texts) * 2


def test_projection_finetune_reduces_loss_and_roundtrips(tmp_path: Path) -> None:
    texts, label_sets, labels = _sample_dataset()
    cfg = FineTuneConfig(
        strategy="projection_finetune",
        base_encoder="hash_projection",
        input_dims=64,
        dims=32,
        epochs=15,
        learning_rate=0.25,
        l2=0.0005,
        margin=0.2,
        pairs_per_example=4,
        seed=42,
        checkpoint_dir=str(tmp_path / "ckpt"),
    )
    enc = FineTunedEncoder(cfg)
    assert isinstance(enc, EncoderAdapter)
    assert isinstance(enc.strategy, ProjectionFineTuneStrategy)

    report = enc.fit(texts, label_sets, labels)
    assert enc.is_fitted
    assert report.strategy == "projection_finetune"
    assert report.examples == len(texts)
    assert report.pairs_generated > 0
    assert report.final_loss < report.initial_loss

    vecs = enc.encode_texts(texts)
    assert len(vecs) == len(texts)
    assert all(len(v) == 32 for v in vecs)
    assert all(abs(math.sqrt(sum(x * x for x in v)) - 1.0) < 1e-5 for v in vecs)

    same_sims = [_cosine(vecs[0], vecs[1]), _cosine(vecs[4], vecs[5]), _cosine(vecs[8], vecs[9])]
    diff_sims = [_cosine(vecs[0], vecs[4]), _cosine(vecs[0], vecs[8]), _cosine(vecs[4], vecs[8])]
    assert sum(same_sims) / len(same_sims) > sum(diff_sims) / len(diff_sims)

    # reload from saved checkpoint and verify identical embeddings.
    enc2 = FineTunedEncoder(cfg)
    enc2.preload()
    vecs2 = enc2.encode_texts(texts[:3])
    assert vecs2 == vecs[:3]


def test_optional_strategies_raise_self_correcting_pip_install_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "sentence_transformers", "transformers", "peft"}:
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    c_enc = FineTunedEncoder(
        FineTuneConfig(strategy="contrastive", model_name="microsoft/codebert-base")
    )
    assert isinstance(c_enc.strategy, ContrastiveSetFitStrategy)
    with pytest.raises(RuntimeError, match=r"pip install 'hybrid-classifier\[finetune\]'"):
        c_enc.preload()

    l_enc = FineTunedEncoder(
        FineTuneConfig(strategy="lora", model_name="jinaai/jina-embeddings-v2-base-code")
    )
    assert isinstance(l_enc.strategy, LoraFineTuneStrategy)
    with pytest.raises(RuntimeError, match=r"pip install 'hybrid-classifier\[lora\]'"):
        l_enc.preload()


def test_toml_catalog_and_search_runner_support_projection_finetune(tmp_path: Path) -> None:
    toml_path = tmp_path / "hc.toml"
    toml_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"

[classifiers.concepts]
labels = ["auth", "db", "ui"]
default_profile = "balanced"
active_profiles = ["balanced"]

[classifiers.concepts.encoder]
type = "finetuned"
strategy = "projection_finetune"
encoder_id = "ft-proj-v1"
input_dims = 64
dims = 32
epochs = 10
learning_rate = 0.2
seed = 3

[classifiers.concepts.head]
type = "linear_logistic"
epochs = 40
learning_rate = 0.3

[classifiers.concepts.profiles.balanced]
preset = "balanced"
""",
        encoding="utf-8",
    )

    cfg = load_config(toml_path)
    assert cfg.classifiers["concepts"].encoder.type == "finetuned"
    assert cfg.classifiers["concepts"].encoder.strategy == "projection_finetune"

    texts, label_sets, _ = _sample_dataset()
    items = [Item(id=f"ex-{i}", text=t) for i, t in enumerate(texts)]

    catalog = ClassifierCatalog(cfg)
    ver = catalog.train("concepts", items, label_sets)
    assert ver
    preds = catalog.predict("concepts", items[:3], allow_judge=False)
    assert len(preds) == 3

    # verify search runner trains and evaluates a projection_finetune recipe cleanly.
    train_rows = tuple(
        LabeledRow(item=items[i], labels=tuple(label_sets[i]), group=f"g{i}")
        for i in [0, 1, 2, 4, 5, 6, 8, 9, 10]
    )
    heldout_rows = tuple(
        LabeledRow(item=items[i], labels=tuple(label_sets[i]), group=f"g{i}")
        for i in [3, 7, 11]
    )
    split = CuratedSplit(classifier="concepts", train=train_rows, heldout=heldout_rows)
    evaluator = ClassifierTrialEvaluator(
        classifier_cfg=cfg.classifiers["concepts"],
        split=split,
        bootstrap_resamples=20,
    )
    spec = TrialSpec(
        trial_id="t-ft-1",
        config_key="ft-key-1",
        rung=0,
        data_fraction=1.0,
        encoder={"type": "projection_finetune", "input_dims": 64, "dims": 32, "epochs": 8},
        head={"type": "linear_logistic", "epochs": 30},
        profile="balanced",
        hyperparams={"finetune_lr": 0.2},
        seed=5,
    )
    res = evaluator.evaluate(spec)
    assert res.trial_id == "t-ft-1"
    assert 0.0 <= res.metrics["micro_f1"] <= 1.0
