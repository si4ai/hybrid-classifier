"""Stage 3: held-out evaluation of a candidate (and the incumbent) per operating profile.

Reports precision, recall, micro/macro F1, per-class metrics, and the gray-zone rate
separately for every profile, so the precision-vs-recall tradeoff stays visible.
Gray-zone rate is the fraction of (item, label) pairs that fell inside the profile's band
[low, high] before any Judge verdict or fallback was applied; those are the items a Judge would be asked about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from hybrid_classifier.loop.curate import LabeledRow, adapt_rows
from hybrid_classifier.models import EvalMetrics, Item, OperatingProfile, Prediction
from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.protocols import HeadStrategy
from hybrid_classifier.runtime.scorer import SinglePassScorer, compute_eval_metrics
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey


@dataclass(frozen=True)
class ProfileEvaluation:
    """Held-out metrics for one profile, with gray-zone rate alongside."""

    profile: str
    preset: str
    metrics: EvalMetrics
    gray_zone_rate: float

    def to_dict(self) -> dict[str, object]:
        m = self.metrics
        return {
            "profile": self.profile,
            "preset": self.preset,
            "precision": m.precision,
            "recall": m.recall,
            "micro_f1": m.micro_f1,
            "macro_f1": m.macro_f1,
            "zero_f1_count": m.zero_f1_count,
            "per_label": m.per_label,
            "gray_zone_rate": self.gray_zone_rate,
        }


@dataclass(frozen=True)
class HeldoutEvaluation:
    """Held-out metrics for every evaluated profile of one model."""

    classifier: str
    model: str
    heldout_items: int
    by_profile: dict[str, ProfileEvaluation] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "classifier": self.classifier,
            "model": self.model,
            "heldout_items": self.heldout_items,
            "by_profile": {k: v.to_dict() for k, v in self.by_profile.items()},
        }


def gray_zone_rate(predictions: Sequence[Prediction], profile: str) -> float:
    total = 0
    gray = 0
    for pred in predictions:
        pdec = pred.for_profile(profile)
        total += len(pdec.decisions)
        gray += len(pdec.gray_labels)
    return round(gray / total, 4) if total else 0.0


class HeldoutEvaluator:
    """Scores a head on held-out rows through the shared encoder cache, never calling a Judge."""

    def __init__(
        self,
        *,
        classifier: str,
        encoder_key: EncoderKey,
        encoder_cache: EncoderCache,
        labels: Sequence[str],
        feature_adapter: Any = None,
        precheck: Any = None,
    ) -> None:
        self.classifier = classifier
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.labels = tuple(labels)
        self.feature_adapter = feature_adapter
        self.precheck = precheck

    def predict(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        rows: Sequence[LabeledRow],
        profile_names: Sequence[str],
        *,
        calibrator: ProbabilityCalibrator | None = None,
    ) -> list[Prediction]:
        scorer = SinglePassScorer(
            classifier=self.classifier,
            encoder_key=self.encoder_key,
            encoder_cache=self.encoder_cache,
            head=head,
            profiles=profiles,
            default_profile=profile_names[0],
            judge=None,
            escalation_mode="off",
            calibrator=calibrator if (calibrator is not None and calibrator.name != "none") else None,
        )
        # Apply the configured feature adapter here, matching hc predict, so a
        # direct caller of the evaluator does not score unadapted text.
        raw_items: list[Item] = [r.item for r in rows]
        adapted_items: list[Item] = [r.item for r in adapt_rows(self.feature_adapter, rows)]

        def _score(residual: list[Item]) -> list[Prediction]:
            if not residual:
                return []
            index = {id(item): i for i, item in enumerate(raw_items)}
            chosen = []
            for item in residual:
                pos = index.get(id(item))
                chosen.append(adapted_items[pos] if pos is not None else item)
            return scorer.score_items(chosen, profiles=tuple(profile_names), allow_judge=False)

        precheck = self.precheck
        if precheck is None or not getattr(precheck, "enabled", False):
            return _score(raw_items)
        from hybrid_classifier.precheck.engine import apply_precheck

        return apply_precheck(
            precheck,
            raw_items,
            classifier=self.classifier,
            labels=self.labels,
            profiles=profiles,
            requested=tuple(profile_names),
            artifact_version="unversioned",
            score_residual=_score,
        )

    def evaluate(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        rows: Sequence[LabeledRow],
        profile_names: Sequence[str],
        *,
        model: str,
        calibrator: ProbabilityCalibrator | None = None,
    ) -> HeldoutEvaluation:
        preds = self.predict(head, profiles, rows, profile_names, calibrator=calibrator)
        gold = [list(r.labels) for r in rows]
        by_profile: dict[str, ProfileEvaluation] = {}
        for p_name in profile_names:
            metrics = compute_eval_metrics(
                classifier=self.classifier,
                profile=p_name,
                labels=self.labels,
                predictions=preds,
                gold_labels=gold,
            )
            by_profile[p_name] = ProfileEvaluation(
                profile=p_name,
                preset=profiles[p_name].preset,
                metrics=metrics,
                gray_zone_rate=gray_zone_rate(preds, p_name),
            )
        return HeldoutEvaluation(
            classifier=self.classifier,
            model=model,
            heldout_items=len(rows),
            by_profile=by_profile,
        )
