"""pairwise runtime handle, prediction dataclass, and judge contract.

precision-versus-recall tradeoff:
- recall preset: lowers threshold band so borderline pairs are accepted or escalated;
  prefers false positives over false negatives (for deduplication or candidate retrieval).
- precision preset: raises threshold band so only high-confidence matches are accepted;
  prefers false negatives over false positives (for automated merging or linking).
- balanced preset: balances false positives and false negatives, escalating pairs inside
  the gray band (low, high) to the configured judge when judge.mode != "off".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.features.adapter import FeatureAdapter
from hybrid_classifier.judge.ledger import SqliteBudgetLedger
from hybrid_classifier.models import (
    EvalMetrics,
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    Prediction,
    ProfileDecision,
)
from hybrid_classifier.protocols import HeadStrategy, JudgeAdapter
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.budget import JudgeBudget
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.runtime.scorer import SinglePassScorer, compute_eval_metrics
from hybrid_classifier.tasks.base import JudgeContract
from hybrid_classifier.tasks.pairwise.features import encode_pairs, extract_pair
from hybrid_classifier.telemetry.violations import ViolationRegistry

PAIRWISE_TASK = "pairwise"


@dataclass(frozen=True)
class PairwisePrediction(Prediction):
    """prediction returned for a pairwise similarity task."""

    task: str = PAIRWISE_TASK
    positive_label: str = "similar"
    similarity_score: float = 0.0
    cosine_similarity: float = 0.0
    left_preview: str = ""
    right_preview: str = ""


class PairwiseJudgeContract(JudgeContract):
    """compact judge contract for gray-zone pair similarity verdicts."""

    def build_prompt(self, request: JudgeRequest) -> str:
        labels = ", ".join(request.candidate_labels)
        return (
            f"compare the two items and decide whether [{labels}] applies: "
            f"{request.text}"
        )

    def parse_verdict(self, verdict: JudgeVerdict) -> tuple[str, ...]:
        return tuple(verdict.accepted_labels)

    def merge_verdict(
        self, local: ProfileDecision, verdict: JudgeVerdict, gray: Sequence[str]
    ) -> ProfileDecision:
        accepted = set(local.accepted_labels)
        decisions = dict(local.decisions)
        judge_accepted = set(verdict.accepted_labels)
        for lbl in gray:
            if lbl in judge_accepted:
                accepted.add(lbl)
                decisions[lbl] = "accept"
            else:
                accepted.discard(lbl)
                decisions[lbl] = "reject"
        return ProfileDecision(
            profile=local.profile,
            preset=local.preset,
            accepted_labels=tuple(sorted(accepted)),
            decisions=decisions,
            gray_labels=(),
            escalated=True,
        )


def positive_label_of(spec: ClassifierConfig) -> str:
    if len(spec.labels) != 1:
        raise ValueError(
            f"pairwise classifier {spec.name!r} must declare exactly one positive label, "
            f"got {list(spec.labels)!r}"
        )
    return str(spec.labels[0])


def check_pairwise_gold(
    name: str, positive: str, gold_labels: Sequence[Sequence[str]]
) -> None:
    allowed = {positive}
    for idx, row in enumerate(gold_labels):
        extra = set(row) - allowed
        if extra:
            raise ValueError(
                f"pairwise classifier {name!r} row {idx} has unknown label(s) "
                f"{sorted(extra)!r}; expected [] or [{positive!r}]"
            )


class PairwiseHandle:
    """runtime handle for a pairwise similarity classifier over the shared EncoderCache."""

    def __init__(
        self,
        *,
        config: ClassifierConfig,
        encoder_key: EncoderKey,
        encoder_cache: EncoderCache,
        artifacts: ArtifactStore,
        lock: ClassifierLock,
        judge: JudgeAdapter,
        budget: JudgeBudget,
        ledger: SqliteBudgetLedger,
        feature_adapter: FeatureAdapter,
        head: HeadStrategy,
        profiles: dict[str, OperatingProfile],
        artifact_version: str,
        violations: ViolationRegistry | None = None,
    ) -> None:
        self.config = config
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.artifacts = artifacts
        self.lock = lock
        self.judge = judge
        self.budget = budget
        self.ledger = ledger
        self.feature_adapter = feature_adapter
        self.head = head
        self.profiles = dict(profiles)
        self.artifact_version = artifact_version
        self.violations = violations or ViolationRegistry()

    @property
    def positive_label(self) -> str:
        return positive_label_of(self.config)

    def _current_snapshot(self) -> tuple[str, HeadStrategy, dict[str, OperatingProfile]]:
        cur = self.artifacts.read_current_target()
        if cur is None or cur == self.artifact_version:
            return self.artifact_version, self.head, self.profiles
        version, head, profiles = self.artifacts.load_version_verified(cur)
        self.artifact_version = version
        self.head = head
        self.profiles = dict(profiles)
        return version, head, self.profiles

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
        ledger: SqliteBudgetLedger | None = None,
    ) -> list[PairwisePrediction]:
        if not items:
            return []
        version, head, active_profiles = self._current_snapshot()
        signal_keys = getattr(head, "signal_keys", ())
        features, cosines = encode_pairs(
            self.encoder_cache,
            self.encoder_key,
            items,
            feature_adapter=self.feature_adapter,
            signal_keys=signal_keys,
        )
        score_rows = head.predict_scores(features)
        chosen_profiles = (
            tuple(profiles)
            if profiles is not None
            else (tuple(self.config.active_profiles) or tuple(active_profiles.keys()))
        )
        for pname in chosen_profiles:
            if pname not in active_profiles:
                raise KeyError(
                    f"unknown profile {pname!r} for classifier {self.config.name!r}"
                )

        scorer = SinglePassScorer(
            classifier=self.config.name,
            encoder_key=self.encoder_key,
            encoder_cache=self.encoder_cache,
            head=head,
            profiles=active_profiles,
            default_profile=self.config.default_profile,
            judge=self.judge,
            escalation_mode=self.config.judge.mode,
            budget=self.budget,
            ledger=ledger or self.ledger,
            artifact_version=version,
            max_tokens=self.config.judge.max_tokens,
            max_retries=self.config.judge.max_retries,
            judge_all_labels=(self.config.judge.candidate_scope == "all"),
            all_labels=self.config.labels,
        )
        base_preds = scorer.score_from_scores(
            items,
            score_rows,
            profiles=chosen_profiles,
            allow_judge=allow_judge,
            judge_all_labels=judge_all_labels,
        )
        positive = self.positive_label
        out: list[PairwisePrediction] = []
        for item, pred, cos in zip(items, base_preds, cosines):
            left, right = extract_pair(item)
            sim = float(pred.scores.get(positive, 0.0))
            out.append(
                PairwisePrediction(
                    classifier=pred.classifier,
                    item_id=pred.item_id,
                    scores=dict(pred.scores),
                    by_profile=dict(pred.by_profile),
                    artifact_version=pred.artifact_version,
                    escalations=tuple(pred.escalations),
                    task=PAIRWISE_TASK,
                    positive_label=positive,
                    similarity_score=min(1.0, max(0.0, sim)),
                    cosine_similarity=round(cos, 6),
                    left_preview=left[:80],
                    right_preview=right[:80],
                )
            )
        return out

    def evaluate(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, EvalMetrics]:
        check_pairwise_gold(self.config.name, self.positive_label, gold_labels)
        preds = self.predict(items, profiles=profiles, allow_judge=False)
        chosen = (
            tuple(profiles)
            if profiles is not None
            else (tuple(self.config.active_profiles) or tuple(self.profiles.keys()))
        )
        return {
            pname: compute_eval_metrics(
                classifier=self.config.name,
                profile=pname,
                labels=self.config.labels,
                predictions=preds,
                gold_labels=gold_labels,
            )
            for pname in chosen
        }
