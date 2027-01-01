"""binary task strategy: dedicated single-label positive-versus-negative classifier.

A binary classifier declares exactly one positive label. A training or gold row is
positive when its label set contains that label and negative when the label set is
empty. The local head is one L2-regularized logistic model whose sigmoid output is a
score in [0, 1] for the positive class. When grouped out-of-fold scores are
available, a scalar temperature is fitted on those out-of-fold scores (minimizing
binary log-loss) and folded into the saved weights, so the stored score is a
calibrated probability and save/load keeps it unchanged.

decision rule per operating profile, with an explicit two-threshold gray band
(low, high) on the calibrated positive score:

- score < low: negative (reject the positive label).
- low <= score <= high: gray; the item escalates to the judge when a judge is
  configured and allowed, otherwise the profile gray fallback applies.
- score > high: positive (accept the positive label).

Precision-versus-recall tradeoff and false-positive/false-negative preference:

- recall preset: minimizes false negatives. It uses a lower positive threshold
  (and a wider reach toward positives), accepting uncertain gray items locally
  (gray fallback accept), because a missed positive costs more than an extra
  candidate. Preferred error: false positive.
- precision preset: minimizes false positives. It uses a higher positive
  threshold, rejecting uncertain gray items locally (gray fallback reject),
  because a wrong positive costs more than a miss. Preferred error: false negative.
- balanced preset: balances false positives and false negatives (F1); uncertain
  gray items without a judge verdict stay undecided. Preferred error: equal.

Out-of-fold band calibration picks the threshold for each preset by that
objective (see calibration/bands.py) and places the gray band around it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator, compute_oof_scores
from hybrid_classifier.calibration.temperature import TemperatureCalibrator
from hybrid_classifier.encoders.finetune import FineTunedEncoder
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.judges.openai_compatible import build_judge_prompt
from hybrid_classifier.loop.evaluate import HeldoutEvaluator
from hybrid_classifier.loop.promote import PromotionGate
from hybrid_classifier.loop.train import LinearLogisticTrainer
from hybrid_classifier.models import (
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    Prediction as BasePrediction,
    ProfileDecision,
)
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy

BINARY_TASK = "binary"


@dataclass(frozen=True)
class BinaryPrediction(BasePrediction):
    """prediction for a binary task, carrying the task name and the positive score."""

    task: str = BINARY_TASK
    positive_label: str = ""
    positive_score: float = 0.0


class BinaryJudgeContract(JudgeContract):
    """binary judge contract: the judge accepts or rejects the single positive label."""

    def build_prompt(self, request: JudgeRequest) -> str:
        return build_judge_prompt(request)

    def parse_verdict(self, verdict: JudgeVerdict) -> bool:
        return bool(verdict.accepted_labels)

    def merge_verdict(self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]) -> Any:
        # only the gray positive label is replaced; a decided local answer is kept.
        gray_set = set(gray)
        kept = set(local) - gray_set
        judged = set(verdict.accepted_labels) & gray_set
        return tuple(sorted(kept | judged))


class BinaryEvaluator:
    """held-out evaluator and promotion gate for the binary task."""

    evaluator = HeldoutEvaluator
    gate = PromotionGate


def positive_label_of(spec: Any) -> str:
    return str(spec.labels[0])


def check_binary_gold(name: str, positive: str, gold_labels: Sequence[Sequence[str]]) -> None:
    """raise ValueError when a gold row is not a single-label binary answer."""

    for idx, row in enumerate(gold_labels):
        labels = [str(x) for x in row]
        if len(labels) > 1:
            raise ValueError(
                f"{name!r} is a binary task; gold row {idx} has {len(labels)} labels, "
                "expected the positive label or an empty label set"
            )
        if labels and labels[0] != positive:
            raise ValueError(
                f"{name!r} is a binary task with positive label {positive!r}; "
                f"gold row {idx} has unknown label {labels[0]!r}"
            )


def fold_temperature(head: LinearLogisticHead, temperature: float) -> None:
    """fold sigmoid(z / T) into the linear weights so the saved head is calibrated."""

    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if temperature == 1.0:
        return
    for label in list(head._weights):
        head._weights[label] = [w / temperature for w in head._weights[label]]
        head._biases[label] = head._biases[label] / temperature


class BinaryHandle:
    """runtime handle for one binary classifier; delegates scoring to the shared handle."""

    task = BINARY_TASK

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        # forward runtime swaps (for example ClassifierCatalog.set_judge) to the
        # shared handle so the scorer sees the replacement judge.
        if name != "_inner" and "_inner" in self.__dict__ and hasattr(self._inner, name):
            setattr(self._inner, name, value)
            return
        object.__setattr__(self, name, value)

    @property
    def positive_label(self) -> str:
        return positive_label_of(self._inner.config)

    def predict(
        self,
        items: Sequence[Any],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
        ledger: Any = None,
    ) -> list[BinaryPrediction]:
        preds = self._inner.predict(
            items,
            profiles=profiles,
            allow_judge=allow_judge,
            judge_all_labels=judge_all_labels,
            ledger=ledger,
        )
        positive = self.positive_label
        out: list[BinaryPrediction] = []
        for pred in preds:
            score = float(pred.scores.get(positive, 0.0))
            out.append(
                BinaryPrediction(
                    classifier=pred.classifier,
                    item_id=pred.item_id,
                    scores=dict(pred.scores),
                    by_profile=dict(pred.by_profile),
                    artifact_version=pred.artifact_version,
                    escalations=tuple(pred.escalations),
                    task=BINARY_TASK,
                    positive_label=positive,
                    positive_score=min(1.0, max(0.0, score)),
                )
            )
        return out


class BinaryTask(TaskStrategy):
    """registered strategy for task = "binary" (single-label positive versus negative).

    See the module docstring for the precision-versus-recall tradeoff: the recall
    preset minimizes false negatives, the precision preset minimizes false
    positives, and the balanced preset balances both. scores inside the gray band
    (low, high) escalate to the judge when one is configured.
    """

    name = BINARY_TASK
    aliases: tuple[str, ...] = ()

    def validate_config(self, spec: Any) -> None:
        spec._validate_classifier()
        if len(spec.labels) != 1:
            raise ValueError(
                f"binary classifier {spec.name!r} must declare exactly one positive label, "
                f"got {len(spec.labels)}"
            )

    @property
    def trainer(self) -> Any:
        return LinearLogisticTrainer

    @property
    def uncertainty(self) -> Any:
        return BandCalibrator

    @property
    def judge_contract(self) -> JudgeContract:
        return BinaryJudgeContract()

    @property
    def evaluator(self) -> Any:
        return BinaryEvaluator

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        return BinaryHandle(catalog._load_classifier_handle(spec, parts))

    def train_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        from hybrid_classifier.loop.promote import PromotionStore

        handle = catalog.load(name)
        inner = getattr(handle, "_inner", handle)
        positive = positive_label_of(inner.config)
        if len(items) != len(gold_labels):
            raise ValueError("items and gold_labels must have equal length")
        check_binary_gold(name, positive, gold_labels)
        labels = (positive,)
        gold = [tuple(str(x) for x in row) for row in gold_labels]
        adapted_items = inner.feature_adapter.adapt_items(items)
        cfg = inner.config
        with inner.lock.acquire():
            encoder = catalog.encoder_cache.get_encoder(inner.encoder_key)
            if isinstance(encoder, FineTunedEncoder):
                # match catalog._train_classifier: fit the fine-tuned encoder on
                # the training rows (saving checkpoint_dir) before encoding.
                encoder.fit(
                    [it.text for it in adapted_items],
                    gold,
                    labels,
                )
                catalog.encoder_cache.invalidate_embeddings(inner.encoder_key)
            vectors = catalog.encoder_cache.encode_items(inner.encoder_key, adapted_items)
            head = LinearLogisticHead(
                learning_rate=cfg.head.learning_rate,
                epochs=cfg.head.epochs,
                l2=cfg.head.l2,
            )
            head.fit(vectors, gold, labels)

            groups = [str(it.metadata.get("group", "") or it.content_sha) for it in items]
            trainer = LinearLogisticTrainer(
                learning_rate=cfg.head.learning_rate,
                epochs=cfg.head.epochs,
                l2=cfg.head.l2,
            )
            oof_scores, folds_used = compute_oof_scores(vectors, gold, labels, groups, trainer)
            temperature = 1.0
            if oof_scores and folds_used >= 2:
                temperature = TemperatureCalibrator().fit(oof_scores, gold)
                fold_temperature(head, temperature)
                calibrator_scores = TemperatureCalibrator(temperature).transform(oof_scores)
                source_prefix = "calibrated:oof"
            else:
                calibrator_scores = head.predict_scores(vectors)
                source_prefix = "calibrated"

            profiles = dict(inner.config.profiles)
            if calibrate_bands:
                from hybrid_classifier.calibration.bands import apply_gray_controls

                calibrator = BandCalibrator()
                tuned: dict[str, OperatingProfile] = {}
                for p_name, prof in profiles.items():
                    band = calibrator.calibrate_band(
                        calibrator_scores, gold, prof, source_prefix=source_prefix
                    )
                    band, class_bands = apply_gray_controls(
                        calibrator_scores,
                        gold,
                        prof,
                        band,
                        calibrator,
                        source_prefix=source_prefix,
                    )
                    tuned[p_name] = OperatingProfile(
                        name=prof.name,
                        preset=prof.preset,
                        default_band=band,
                        class_bands=class_bands,
                        gray_fallback=prof.gray_fallback,
                        preferred_error=prof.preferred_error,
                        rationale=prof.rationale,
                        min_support_for_band=prof.min_support_for_band,
                        max_gray_rate=prof.max_gray_rate,
                    )
                profiles = tuned

            prom = PromotionStore(inner.artifacts, lock=inner.lock, violations=catalog.violations)
            version = prom.train_publish(
                head,
                profiles,
                manifest_extra={
                    "encoder_id": cfg.encoder.encoder_id,
                    "encoder_revision": cfg.encoder.revision,
                    "train_items": len(items),
                    "task": BINARY_TASK,
                    "positive_label": positive,
                    "temperature": round(float(temperature), 6),
                    "oof_folds": int(folds_used),
                },
            )
        catalog.reload(name)
        return version

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(f"{name!r} is a binary task, not an estimator task")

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
        handle = catalog.load(name)
        inner = getattr(handle, "_inner", handle)
        check_binary_gold(name, positive_label_of(inner.config), gold_labels)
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
        raise ValueError(f"{name!r} is a binary task, not an estimator task")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        from hybrid_classifier.loop.pipeline import LoopPipeline

        return LoopPipeline(catalog, name, **options)

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        positive = str(getattr(pred, "positive_label", "") or "")
        scores = dict(pred.scores)
        if not positive and len(scores) == 1:
            positive = next(iter(scores))
        positive_score = float(
            getattr(pred, "positive_score", scores.get(positive, 0.0))
        )
        payload = {
            "task": BINARY_TASK,
            "classifier": pred.classifier,
            "item_id": pred.item_id,
            "artifact_version": pred.artifact_version,
            "positive_label": positive,
            "positive_score": round(min(1.0, max(0.0, positive_score)), 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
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
        # rebuild the binary prediction so the daemon CLI path keeps task,
        # positive_label and positive_score, matching local hc predict output.
        scores = {k: float(v) for k, v in payload.get("scores", {}).items()}
        positive = str(payload.get("positive_label", "") or "")
        if not positive and len(scores) == 1:
            positive = next(iter(scores))
        return BinaryPrediction(
            classifier=str(payload["classifier"]),
            item_id=str(payload["item_id"]),
            scores=scores,
            by_profile={
                name: ProfileDecision(
                    profile=name,
                    preset=p["preset"],
                    accepted_labels=tuple(p.get("accepted_labels", [])),
                    decisions=dict(p.get("decisions", {})),
                    gray_labels=tuple(p.get("gray_labels", [])),
                    escalated=bool(p.get("escalated", False)),
                )
                for name, p in payload.get("by_profile", {}).items()
            },
            artifact_version=str(payload.get("artifact_version", "unversioned")),
            task=str(payload.get("task", BINARY_TASK) or BINARY_TASK),
            positive_label=positive,
            positive_score=float(payload.get("positive_score", scores.get(positive, 0.0))),
        )
