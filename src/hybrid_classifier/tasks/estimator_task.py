"""estimator task strategy: wraps the existing numeric estimator engine."""

from __future__ import annotations

from typing import Any, Sequence

from hybrid_classifier.estimators.engine import parse_judge_estimate
from hybrid_classifier.estimators.metrics import compute_estimator_metrics
from hybrid_classifier.estimators.policy import EstimatorProfile
from hybrid_classifier.estimators.ridge import RidgeEnsemble
from hybrid_classifier.models import JudgeRequest, JudgeVerdict
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy


class EstimatorJudgeContract(JudgeContract):
    """estimator judge contract: asks for estimate=<number> and replaces the local value."""

    def build_prompt(self, request: JudgeRequest) -> str:
        return (
            "estimate the numeric target for this item. "
            "Return estimate=<number>.\n"
            f"estimator: {request.classifier}\n"
            f"Target: {list(request.candidate_labels)}\n"
            f"Text: {request.text}"
        )

    def parse_verdict(self, verdict: JudgeVerdict) -> float | None:
        return parse_judge_estimate(verdict)

    def merge_verdict(self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]) -> Any:
        value = parse_judge_estimate(verdict)
        return local if value is None else value


class EstimatorTask(TaskStrategy):
    """registered strategy for task = "estimator" (numeric or bucketed estimate)."""

    name = "estimator"
    aliases: tuple[str, ...] = ()
    cli_catches_predict_errors = True
    cli_train_catches_errors = True

    def validate_config(self, spec: Any) -> None:
        spec._validate_estimator()

    def uses_numeric_target(self) -> bool:
        return True

    @property
    def trainer(self) -> Any:
        return RidgeEnsemble

    @property
    def uncertainty(self) -> Any:
        return EstimatorProfile

    @property
    def judge_contract(self) -> JudgeContract:
        return EstimatorJudgeContract()

    @property
    def evaluator(self) -> Any:
        return compute_estimator_metrics

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        return catalog._load_estimator(
            spec,
            parts.encoder_key,
            parts.store,
            parts.lock,
            parts.judge,
            parts.feature_adapter,
            parts.budget,
            parts.ledger,
        )

    def train_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        raise ValueError(
            f"{name!r} is an estimator task; use ClassifierCatalog.train_estimator"
        )

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        handle = catalog.load(name)
        version = handle.train(items, targets, catalog.violations)
        catalog.reload(name)
        return version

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
        return handle.predict(items, profiles=profiles, allow_judge=allow_judge)

    def evaluate_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        raise ValueError(
            f"{name!r} is an estimator task; use ClassifierCatalog.evaluate_estimator"
        )

    def evaluate_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        handle = catalog.load(name)
        return handle.evaluate(items, targets, profiles=profiles)

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        from hybrid_classifier.estimators.loop import EstimatorLoop

        allowed = {
            k: v
            for k, v in options.items()
            if k in ("heldout_fraction", "seed", "miners", "miner_limit")
        }
        return EstimatorLoop(catalog, name, **allowed)

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        return pred.to_dict()

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        return payload
