"""classifier task strategy: wraps the existing multi-label classifier engine."""

from __future__ import annotations

from typing import Any, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator
from hybrid_classifier.judges.openai_compatible import build_judge_prompt
from hybrid_classifier.loop.evaluate import HeldoutEvaluator
from hybrid_classifier.loop.promote import PromotionGate
from hybrid_classifier.loop.train import LinearLogisticTrainer
from hybrid_classifier.models import JudgeRequest, JudgeVerdict
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy


class ClassifierJudgeContract(JudgeContract):
    """multi-label judge contract: compact label JSON out, label sets merged on gray labels."""

    def build_prompt(self, request: JudgeRequest) -> str:
        return build_judge_prompt(request)

    def parse_verdict(self, verdict: JudgeVerdict) -> tuple[str, ...]:
        return tuple(verdict.accepted_labels)

    def merge_verdict(
        self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]
    ) -> tuple[str, ...]:
        # Same rule as full-label curation: keep local decisions outside the gray
        # labels and take the judge's decision for the gray labels only.
        gray_set = set(gray)
        local_accepted = set(local)
        kept = local_accepted - gray_set
        judged = set(verdict.accepted_labels) & gray_set
        return tuple(sorted(kept | judged))


class ClassifierEvaluator:
    """held-out evaluator and promotion gate for label tasks."""

    evaluator = HeldoutEvaluator
    gate = PromotionGate


class ClassifierTask(TaskStrategy):
    """registered strategy for task = "classifier" (multi-label, one head per label)."""

    name = "classifier"
    aliases: tuple[str, ...] = ()

    def validate_config(self, spec: Any) -> None:
        spec._validate_classifier()

    @property
    def trainer(self) -> Any:
        return LinearLogisticTrainer

    @property
    def uncertainty(self) -> Any:
        return BandCalibrator

    @property
    def judge_contract(self) -> JudgeContract:
        return ClassifierJudgeContract()

    @property
    def evaluator(self) -> Any:
        return ClassifierEvaluator

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        return catalog._load_classifier_handle(spec, parts)

    def train_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        return catalog._train_classifier(name, items, gold_labels, calibrate_bands=calibrate_bands)

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(f"{name!r} is not an estimator task (set task = \"estimator\")")

    def predict(
        self,
        handle: Any,
        items: Sequence[Any],
        *,
        profiles: Sequence[str] | None,
        allow_judge: bool,
        judge_all_labels: bool | None,
        ledger: Any,
    ) -> list[Any]:
        return handle.predict(
            items,
            profiles=profiles,
            allow_judge=allow_judge,
            judge_all_labels=judge_all_labels,
            ledger=ledger,
        )

    def evaluate_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        return catalog._evaluate_classifier(name, items, gold_labels, profiles=profiles)

    def evaluate_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        raise ValueError(f"{name!r} is not an estimator task")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        from hybrid_classifier.loop.pipeline import LoopPipeline

        return LoopPipeline(catalog, name, **options)

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        payload = {
            "classifier": pred.classifier,
            "item_id": pred.item_id,
            "artifact_version": pred.artifact_version,
            "scores": {k: round(v, 4) for k, v in pred.scores.items()},
            "by_profile": {
                pname: {
                    "preset": pdec.preset,
                    "accepted_labels": list(pdec.accepted_labels),
                    "decisions": dict(pdec.decisions),
                    "gray_labels": list(pdec.gray_labels),
                    "escalated": pdec.escalated,
                }
                for pname, pdec in pred.by_profile.items()
            },
        }
        precheck = getattr(pred, "precheck", None)
        if precheck is not None:
            payload["precheck"] = precheck
        return payload

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        from hybrid_classifier.daemon.client import _prediction_from_dict

        return _prediction_from_dict(payload)
