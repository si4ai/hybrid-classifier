"""Tests for single-pass multi-profile scoring and deduplicated Judge escalation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from hybrid_classifier.models import (
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    ThresholdBand,
)
from hybrid_classifier.runtime import EncoderCache, JudgeBudget, SinglePassScorer, compute_eval_metrics


class FixedHead:
    name = "fixed"
    labels = ("cat.alpha", "cat.beta")

    def __init__(self, fixed_scores: dict[str, float]) -> None:
        self._fixed = fixed_scores
        self.predict_calls = 0

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> None:
        pass

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        self.predict_calls += 1
        return [dict(self._fixed) for _ in features]

    def save(self, directory: Path) -> None:
        pass

    @classmethod
    def load(cls, directory: Path) -> "FixedHead":
        return cls({})


class StubEncoder:
    encoder_id = "stub"
    revision = "1"
    device = "cpu"
    dtype = "float32"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def dims(self) -> int:
        return 4

    def preload(self) -> None:
        pass

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class RecordingJudge:
    judge_id = "recording"

    def __init__(self, accept: tuple[str, ...], reject: tuple[str, ...]) -> None:
        self.requests: list[JudgeRequest] = []
        self._accept = accept
        self._reject = reject

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        self.requests.extend(requests)
        return [
            JudgeVerdict(
                item_id=r.item_id,
                accepted_labels=self._accept,
                rejected_labels=self._reject,
                judge_id=self.judge_id,
            )
            for r in requests
        ]


def _make_profiles() -> dict[str, OperatingProfile]:
    return {
        "recall": OperatingProfile(
            name="recall",
            preset="recall",
            default_band=ThresholdBand(low=0.30, high=0.60),
            gray_fallback="accept",
        ),
        "balanced": OperatingProfile(
            name="balanced",
            preset="balanced",
            default_band=ThresholdBand(low=0.40, high=0.70),
            gray_fallback="undecided",
        ),
        "precision": OperatingProfile(
            name="precision",
            preset="precision",
            default_band=ThresholdBand(low=0.50, high=0.80),
            gray_fallback="reject",
        ),
    }


def test_single_pass_embeds_and_scores_once_and_deduplicates_judge_call() -> None:
    enc = StubEncoder()
    cache = EncoderCache()
    key = (enc.encoder_id, enc.revision, enc.device, enc.dtype)
    cache.acquire(key, lambda: enc)

    # Score 0.55 is inside the gray zone of recall [0.30,0.60], balanced [0.40,0.70], and precision [0.50,0.80].
    head = FixedHead({"cat.alpha": 0.55, "cat.beta": 0.10})
    judge = RecordingJudge(accept=("cat.alpha",), reject=())
    budget = JudgeBudget(max_calls_per_run=5)

    scorer = SinglePassScorer(
        classifier="demo",
        encoder_key=key,
        encoder_cache=cache,
        head=head,
        profiles=_make_profiles(),
        default_profile="balanced",
        judge=judge,
        budget=budget,
        escalation_mode="sync",
        artifact_version="v0001",
    )

    preds = scorer.score_items(
        [Item(id="item-1", text="ambiguous text")],
        profiles=("recall", "balanced", "precision"),
    )
    assert enc.calls == 1
    assert head.predict_calls == 1
    assert len(judge.requests) == 1
    assert budget.used == 1
    # escalation is scoped to the active operating profile (default_profile "balanced").
    assert judge.requests[0].profiles == ("balanced",)

    pred = preds[0]
    for pname in ("recall", "balanced", "precision"):
        pdec = pred.for_profile(pname)
        assert pdec.escalated is True
        assert pdec.accepted_labels == ("cat.alpha",)
        assert pdec.verdict is not None


def test_gray_fallback_without_judge_follows_preset_bias() -> None:
    enc = StubEncoder()
    cache = EncoderCache()
    key = (enc.encoder_id, enc.revision, enc.device, enc.dtype)
    cache.acquire(key, lambda: enc)

    head = FixedHead({"cat.alpha": 0.55, "cat.beta": 0.10})
    scorer = SinglePassScorer(
        classifier="demo",
        encoder_key=key,
        encoder_cache=cache,
        head=head,
        profiles=_make_profiles(),
        default_profile="balanced",
        judge=None,
        escalation_mode="off",
    )

    pred = scorer.score_items(
        [Item(id="item-2", text="ambiguous text")],
        profiles=("recall", "balanced", "precision"),
    )[0]

    assert pred.for_profile("recall").decisions["cat.alpha"] == "accept"
    assert pred.for_profile("balanced").decisions["cat.alpha"] == "undecided"
    assert pred.for_profile("precision").decisions["cat.alpha"] == "reject"

    metrics = compute_eval_metrics(
        classifier="demo",
        profile="recall",
        labels=("cat.alpha", "cat.beta"),
        predictions=[pred],
        gold_labels=[["cat.alpha"]],
    )
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.micro_f1 == 1.0
    assert metrics.zero_f1_count == 0
