"""unit, invariant, and CLI tests for targeted hard-negative data augmentation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hybrid_classifier.augmentation import (
    AugmentationRequest,
    AugmentationTarget,
    CallableAugmenter,
    DataAugmenter,
    DryRunAugmenter,
    HardNegativeGenerator,
    OpenAICompatibleAugmenter,
    SYNTHETIC_SOURCES,
    SyntheticExample,
    SyntheticInEvalError,
    assert_no_synthetic_in_eval,
    build_augmented_split,
    build_hard_negative_prompt,
    is_synthetic_record,
    is_synthetic_row,
    merge_synthetic_into_train,
    write_synthetic_jsonl,
)
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.schema import JudgeConfig
from hybrid_classifier.judges.openai_compatible import OpenAICompatibleJudge
from hybrid_classifier.loop.curate import CuratedSplit, LabeledRow, SplitLeakError, load_rows_jsonl
from hybrid_classifier.models import Item


def _make_row(row_id: str, text: str, labels: tuple[str, ...], group: str = "") -> LabeledRow:
    return LabeledRow(item=Item(id=row_id, text=text), labels=labels, group=group or row_id)


def test_dry_run_generator_provenance_and_dedup() -> None:
    assert DataAugmenter is HardNegativeGenerator
    gen = HardNegativeGenerator(DryRunAugmenter())
    target = AugmentationTarget(
        classifier="rco_suspects",
        valid_labels=("benign", "malicious"),
        weak_classes=("benign",),
        confusion_pairs=(("benign", "malicious"),),
        kinds=("hard_negative", "paraphrase", "boundary"),
        count_per_target=2,
        seed=11,
    )
    seed_rows = [_make_row("tr-1", "subprocess run pytest in test helper", ("benign",))]
    eval_rows = [_make_row("ev-1", "legitimate curl health check script", ("benign",))]

    report = gen.generate(target, seed_rows=seed_rows, blocked_rows=eval_rows, dry_run=True)
    assert report.dry_run is True
    assert report.generator_model == "dry-run"
    assert len(report.examples) == 10
    assert report.skipped_duplicates == 2
    for ex in report.examples:
        rec = ex.to_record()
        meta = rec["metadata"]
        assert meta["source"] == "synthetic_hard_negative"
        assert meta["source"] in SYNTHETIC_SOURCES
        assert meta["generator_model"] == "dry-run"
        assert meta["verified"] is False
        assert meta["split_policy"] == "train_only"
        assert meta["synthetic"] is True
        assert meta["target_class"] == "benign"
        assert is_synthetic_record(rec)
        assert is_synthetic_row(ex.to_labeled_row())


def test_callable_mock_provider_forces_unverified_and_filters_invalid_labels() -> None:
    prompts_seen: list[str] = []

    def mock_fn(prompt: str, req: AugmentationRequest) -> list[dict[str, Any]]:
        prompts_seen.append(prompt)
        return [
            {
                "text": f"benign shell wrapper invoking {req.confused_with} tool safely",
                "labels": ["benign", "invented_label"],
                "rationale": "looks risky but safe",
                "verified": True,  # generator must ignore and force verified=False
            },
            {
                "text": "",  # invalid empty text must be skipped
                "labels": ["benign"],
            },
        ]

    gen = HardNegativeGenerator(CallableAugmenter(mock_fn, model_name="mock-gpt"))
    target = AugmentationTarget(
        classifier="rco_suspects",
        valid_labels=("benign", "malicious"),
        confusion_pairs=(("benign", "malicious"),),
        kinds=("hard_negative",),
        count_per_target=2,
    )
    report = gen.generate(target)
    assert len(prompts_seen) == 1
    assert "Confused with: malicious" in prompts_seen[0]
    assert report.generator_model == "mock-gpt"
    assert report.skipped_invalid == 1
    assert len(report.examples) == 1
    ex = report.examples[0]
    assert ex.labels == ("benign",)
    assert ex.verified is False
    assert ex.confused_with == "malicious"
    assert ex.target_class == "benign"


def test_openai_compatible_augmenter_reuses_judge_config_and_transport() -> None:
    captured_urls: list[str] = []

    def stub_transport(req: Any, timeout: float) -> bytes:
        captured_urls.append(req.full_url)
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "examples": [
                                    {
                                        "text": "safe base64 decode of png icon asset",
                                        "labels": ["benign"],
                                        "rationale": "common false positive trigger",
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }
        return json.dumps(payload).encode("utf-8")

    judge_cfg = JudgeConfig(
        adapter="openai_compatible",
        endpoint="http://127.0.0.1:9999/v1/chat/completions",
        model="test-llm",
    )
    aug = OpenAICompatibleAugmenter.from_judge_config(judge_cfg, transport=stub_transport)
    req = AugmentationRequest(
        classifier="rco_suspects",
        valid_labels=("benign", "malicious"),
        target_class="benign",
        confused_with="malicious",
        kind="hard_negative",
        count=1,
    )
    assert "Target class: benign" in build_hard_negative_prompt(req)
    out = aug.generate(req)
    assert captured_urls == ["http://127.0.0.1:9999/v1/chat/completions"]
    assert len(out) == 1
    assert out[0]["labels"] == ["benign"]

    # also verify construction directly from an OpenAICompatibleJudge instance.
    judge = OpenAICompatibleJudge(
        endpoint="http://127.0.0.1:9999/v1/chat/completions",
        model="test-llm",
        transport=stub_transport,
    )
    aug2 = OpenAICompatibleAugmenter.from_judge(judge)
    assert aug2.model_name == "test-llm"


def test_hard_invariant_rejects_synthetic_rows_in_eval_and_test() -> None:
    syn = SyntheticExample(
        id="syn-1",
        text="synthetic hard negative example",
        labels=("benign",),
        group="synthetic:benign:malicious",
        generator_model="dry-run",
        target_class="benign",
        confused_with="malicious",
    )
    syn_row = syn.to_labeled_row()
    real_train = [_make_row("tr-1", "real train sample", ("benign",))]
    real_eval = [_make_row("ev-1", "real eval sample", ("malicious",))]

    # eval/test with synthetic row MUST raise SyntheticInEvalError (subclass of SplitLeakError).
    with pytest.raises(SyntheticInEvalError, match="train-only invariant"):
        assert_no_synthetic_in_eval([syn_row], split_name="eval")
    with pytest.raises(SplitLeakError):
        assert_no_synthetic_in_eval([syn_row], split_name="test")
    with pytest.raises(SyntheticInEvalError):
        merge_synthetic_into_train(real_train, [syn_row], eval_rows=[syn_row])
    with pytest.raises(SyntheticInEvalError):
        merge_synthetic_into_train(real_train, [syn_row], test_rows=[syn_row])

    # train-only merge succeeds and keeps eval untouched.
    merged = merge_synthetic_into_train(real_train, [syn_row], eval_rows=real_eval)
    assert len(merged) == 2
    assert any(is_synthetic_row(r) for r in merged)

    # build_augmented_split places synthetic rows exclusively in train.
    base_split = CuratedSplit(
        classifier="rco_suspects",
        train=tuple(real_train),
        heldout=tuple(real_eval),
    )
    aug_split = build_augmented_split(base_split, [syn_row])
    assert len(aug_split.train) == 2
    assert len(aug_split.heldout) == 1
    assert not any(is_synthetic_row(r) for r in aug_split.heldout)

    # leaking an eval text as a synthetic row is dropped by merge_synthetic_into_train.
    leaked = SyntheticExample(
        id="syn-leak",
        text="real eval sample",
        labels=("benign",),
        group="synthetic:benign:malicious",
        generator_model="dry-run",
    ).to_labeled_row()
    merged_safe = merge_synthetic_into_train(real_train, [leaked], eval_rows=real_eval)
    assert len(merged_safe) == 1


def test_cli_augment_dry_run_output_and_eval_invariant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = tmp_path / "hc.toml"
    toml_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"

[classifiers.suspects]
labels = ["benign", "malicious"]
default_profile = "balanced"
active_profiles = ["balanced"]

[classifiers.suspects.profiles.balanced]
preset = "balanced"
""",
        encoding="utf-8",
    )

    out_jsonl = tmp_path / "synthetic.train.jsonl"
    rc = cli_main(
        [
            "augment",
            "--config",
            str(toml_path),
            "--classifier",
            "suspects",
            "--confusion-pair",
            "benign:malicious",
            "--kind",
            "hard_negative",
            "--kind",
            "boundary",
            "--count",
            "2",
            "--output",
            str(out_jsonl),
            "--dry-run",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["generated"] == 4
    assert summary["written"] == 4
    assert summary["split_policy"] == "train_only"
    assert summary["verified"] is False

    loaded = load_rows_jsonl(out_jsonl)
    assert len(loaded) == 4
    assert all(is_synthetic_row(r) for r in loaded)

    # passing synthetic rows as --eval must fail loudly with exit code 2.
    rc_bad = cli_main(
        [
            "augment",
            "--config",
            str(toml_path),
            "--classifier",
            "suspects",
            "--weak-class",
            "benign",
            "--eval",
            str(out_jsonl),
            "--dry-run",
        ]
    )
    assert rc_bad == 2
    err = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert "train-only invariant" in err["error"]

    # invalid --kind reports valid_options for self-correction.
    with pytest.raises(SystemExit) as exc:
        cli_main(
            [
                "augment",
                "--config",
                str(toml_path),
                "--classifier",
                "augment",
                "--config",
                str(toml_path),
                "--classifier",
                "suspects",
                "--weak-class",
                "benign",
                "--kind",
                "bogus",
                "--dry-run",
            ]
        )
    assert exc.value.code == 2
    err2 = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert err2["valid_options"] == ["hard_negative", "paraphrase", "boundary"]
