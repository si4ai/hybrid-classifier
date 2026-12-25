"""estimator runtime: one estimate pass, per-profile uncertainty gray zones, judge escalation.

Strategy: the fitted RidgeEnsemble produces the local estimate and member
disagreement; the per-profile uncertainty policy decides the gray zone. Gray
items are escalated to the configured judge at most once per item across all
requested profiles, mirroring the classifier single-pass rule. Cost-bearing
(managed) judges are dispatched only through the budget ledger lease protocol,
exactly as the classifier scorer does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Mapping, Sequence
import uuid

from hybrid_classifier.estimators.policy import (
    BucketSpec,
    EstimatorProfile,
    assess_uncertainty,
)
from hybrid_classifier.estimators.ridge import RidgeEnsemble
from hybrid_classifier.features.adapter import FeatureAdapter
from hybrid_classifier.judge.ledger import BudgetLedger
from hybrid_classifier.judges.base import ManagedJudgeBase
from hybrid_classifier.models import EscalationMode, EscalationStatus, Item, JudgeRequest, JudgeVerdict
from hybrid_classifier.protocols import JudgeAdapter
from hybrid_classifier.runtime.budget import JudgeBudget
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey

_ESTIMATE_RE = re.compile(r"estimate\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")


@dataclass(frozen=True)
class EstimatorProfileDecision:
    profile: str
    preset: str
    value: float
    gray: bool
    escalated: bool
    reasons: tuple[str, ...]
    max_relative_width: float
    source: str
    bucket: str | None = None


@dataclass(frozen=True)
class EstimatePrediction:
    """estimator result for one item: local estimate, interval, and per-profile decisions."""

    classifier: str
    item_id: str
    value: float
    local_value: float
    disagreement: float
    interval_low: float
    interval_high: float
    relative_width: float
    by_profile: dict[str, EstimatorProfileDecision]
    artifact_version: str = "unversioned"
    escalation_status: EscalationStatus | None = None
    judge_value: float | None = None
    verdict: JudgeVerdict | None = None
    task: str = "estimator"
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "classifier": self.classifier,
            "item_id": self.item_id,
            "artifact_version": self.artifact_version,
            "value": round(self.value, 6),
            "local_value": round(self.local_value, 6),
            "disagreement": round(self.disagreement, 6),
            "interval_low": round(self.interval_low, 6),
            "interval_high": round(self.interval_high, 6),
            "relative_width": round(self.relative_width, 6),
            "escalation_status": self.escalation_status,
            "judge_value": None if self.judge_value is None else round(self.judge_value, 6),
            "by_profile": {
                name: {
                    "preset": d.preset,
                    "value": round(d.value, 6),
                    "gray": d.gray,
                    "escalated": d.escalated,
                    "reasons": list(d.reasons),
                    "max_relative_width": d.max_relative_width,
                    "source": d.source,
                    "bucket": d.bucket,
                }
                for name, d in self.by_profile.items()
            },
        }


def parse_judge_estimate(verdict: JudgeVerdict) -> float | None:
    """read a numeric estimate from a verdict: notes 'estimate=<number>', JSON, or a number."""

    notes = (verdict.notes or "").strip()
    if notes:
        try:
            return float(notes)
        except ValueError:
            pass
        try:
            obj = json.loads(notes)
            if isinstance(obj, dict) and "estimate" in obj:
                return float(obj["estimate"])
            if isinstance(obj, (int, float)) and not isinstance(obj, bool):
                return float(obj)
        except (ValueError, TypeError):
            pass
        match = _ESTIMATE_RE.search(notes)
        if match:
            return float(match.group(1))
    for label in verdict.accepted_labels:
        try:
            return float(label)
        except ValueError:
            continue
    return None


class EstimatorEngine:
    """scores items once with the estimator and applies each requested profile's gray policy."""

    def __init__(
        self,
        *,
        classifier: str,
        encoder_key: EncoderKey,
        encoder_cache: EncoderCache,
        model: RidgeEnsemble,
        profiles: Mapping[str, EstimatorProfile],
        default_profile: str,
        buckets: BucketSpec | None = None,
        judge: JudgeAdapter | None = None,
        budget: JudgeBudget | None = None,
        ledger: BudgetLedger | None = None,
        feature_adapter: FeatureAdapter | None = None,
        escalation_mode: EscalationMode = "off",
        artifact_version: str = "unversioned",
        max_tokens: int | None = None,
        max_retries: int = 0,
    ) -> None:
        self.classifier = classifier
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.model = model
        self.profiles = dict(profiles)
        self.default_profile = default_profile
        self.buckets = buckets
        self.judge = judge
        self.budget = budget or JudgeBudget()
        self.ledger = ledger
        self.feature_adapter = feature_adapter
        self.escalation_mode = escalation_mode
        self.artifact_version = artifact_version
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.run_id = uuid.uuid4().hex[:12]

    def _judge_dispatch(
        self, request: JudgeRequest
    ) -> tuple[bool, JudgeVerdict | None, EscalationStatus]:
        if isinstance(self.judge, ManagedJudgeBase):
            if self.ledger is None:
                return False, None, "unescalated:error"
            from hybrid_classifier.runtime.scorer import SinglePassScorer

            helper = SinglePassScorer(
                classifier=self.classifier,
                encoder_key=self.encoder_key,
                encoder_cache=self.encoder_cache,
                head=None,  # type: ignore[arg-type]
                profiles={},
                default_profile=self.default_profile,
                judge=self.judge,
                budget=self.budget,
                ledger=self.ledger,
                max_tokens=self.max_tokens,
                max_retries=self.max_retries,
                run_id=self.run_id,
            )
            return helper._dispatch_with_ledger(request, run_id=self.run_id)
        if not self.budget.try_consume(1):
            return False, None, "unescalated:budget"
        assert self.judge is not None
        try:
            with self.budget.semaphore:
                verdicts = self.judge.judge([request])
        except Exception:
            return True, None, "unescalated:error"
        if verdicts:
            return True, verdicts[0], "judged"
        return True, None, "unescalated:no_verdict"

    def estimate_items(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[EstimatePrediction]:
        if not items:
            return []
        requested = tuple(profiles) if profiles else (self.default_profile,)
        for p_name in requested:
            if p_name not in self.profiles:
                raise KeyError(f"unknown profile {p_name!r} for estimator {self.classifier!r}")
        adapted = (
            self.feature_adapter.adapt_items(items)
            if self.feature_adapter is not None
            else list(items)
        )
        vectors = self.encoder_cache.encode_items(self.encoder_key, adapted)
        model = self.model

        locals_: list[tuple[float, float]] = []
        assessments: list[dict[str, Any]] = []
        gray_profiles: dict[int, list[str]] = {}
        for idx, vec in enumerate(vectors):
            value, disagreement = model.predict_one(vec)
            locals_.append((value, disagreement))
            per_profile: dict[str, Any] = {}
            for p_name in requested:
                a = assess_uncertainty(
                    value=value,
                    disagreement=disagreement,
                    residual_std=model.residual_std,
                    target_std=model.target_std,
                    target_min=model.target_min,
                    target_max=model.target_max,
                    profile=self.profiles[p_name],
                )
                per_profile[p_name] = a
                if a.gray:
                    gray_profiles.setdefault(idx, []).append(p_name)
            assessments.append(per_profile)

        judge_enabled = allow_judge and self.escalation_mode != "off" and self.judge is not None
        verdicts: dict[int, JudgeVerdict | None] = {}
        statuses: dict[int, EscalationStatus] = {}
        for idx, esc_profiles in gray_profiles.items():
            if not judge_enabled:
                statuses[idx] = "unescalated:judge_off"
                continue
            value, disagreement = locals_[idx]
            item = adapted[idx]
            request = JudgeRequest(
                classifier=self.classifier,
                item_id=items[idx].id,
                text=item.text,
                candidate_labels=(model.target_name,),
                scores={
                    "estimate": value,
                    "disagreement": disagreement,
                    "interval_low": assessments[idx][esc_profiles[0]].interval_low,
                    "interval_high": assessments[idx][esc_profiles[0]].interval_high,
                },
                profiles=tuple(esc_profiles),
                metadata=dict(items[idx].metadata),
            )
            _called, verdict, status = self._judge_dispatch(request)
            statuses[idx] = status
            verdicts[idx] = verdict

        out: list[EstimatePrediction] = []
        for idx, item in enumerate(items):
            value, disagreement = locals_[idx]
            verdict = verdicts.get(idx)
            judge_value = parse_judge_estimate(verdict) if verdict is not None else None
            final = judge_value if judge_value is not None else value
            first = assessments[idx][requested[0]]
            decisions: dict[str, EstimatorProfileDecision] = {}
            for p_name in requested:
                a = assessments[idx][p_name]
                prof = self.profiles[p_name]
                use_judge = a.gray and judge_value is not None
                p_value = judge_value if use_judge else value
                assert p_value is not None
                decisions[p_name] = EstimatorProfileDecision(
                    profile=p_name,
                    preset=prof.preset,
                    value=p_value,
                    gray=a.gray,
                    escalated=a.gray,
                    reasons=a.reasons,
                    max_relative_width=prof.max_relative_width,
                    source="judge" if use_judge else "local",
                    bucket=self.buckets.bucket_for(p_value) if self.buckets is not None else None,
                )
            # The top-level value follows the primary profile (the default profile
            # when requested, else the first requested profile), so a judged value
            # replaces it only when that profile was gray for this item.
            primary = self.default_profile if self.default_profile in decisions else requested[0]
            served = decisions[primary].value
            out.append(
                EstimatePrediction(
                    classifier=self.classifier,
                    item_id=item.id,
                    value=served,
                    local_value=value,
                    disagreement=disagreement,
                    interval_low=first.interval_low,
                    interval_high=first.interval_high,
                    relative_width=first.relative_width,
                    by_profile=decisions,
                    artifact_version=self.artifact_version,
                    escalation_status=statuses.get(idx),
                    judge_value=judge_value,
                    verdict=verdict,
                    scores={"estimate": value, "disagreement": disagreement},
                )
            )
        return out
