"""PairwiseTask strategy registered as task = "pairwise" (aliases: similarity, pair)."""

from __future__ import annotations

from typing import Any, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator
from hybrid_classifier.loop.promote import PromotionGate
from hybrid_classifier.models import OperatingProfile, ProfileDecision
from hybrid_classifier.runtime.catalog import _build_encoder, _build_feature_adapter, _make_encoder_key
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy
from hybrid_classifier.tasks.pairwise.features import configured_signal_keys, encode_pairs
from hybrid_classifier.tasks.pairwise.handle import (
    PAIRWISE_TASK,
    PairwiseHandle,
    PairwiseJudgeContract,
    PairwisePrediction,
    check_pairwise_gold,
    positive_label_of,
)
from hybrid_classifier.tasks.pairwise.head import PairwiseSimilarityHead
from hybrid_classifier.tasks.pairwise.loop import PairwiseLoop


class PairwiseTask(TaskStrategy):
    """registered strategy for task = "pairwise" (pair similarity and deduplication).

    precision-versus-recall tradeoff:
    - recall profile favors catching all true matches (more false positives/escalations).
    - precision profile favors avoiding spurious matches (more false negatives).
    - balanced profile routes scores inside (low, high) to the judge when configured.
    """

    name = PAIRWISE_TASK
    aliases: tuple[str, ...] = ("similarity", "pair")

    def validate_config(self, spec: Any) -> None:
        spec._validate_classifier()
        if len(spec.labels) != 1:
            raise ValueError(
                f"pairwise classifier {spec.name!r} must declare exactly one positive label, "
                f"got {list(spec.labels)!r}"
            )

    @property
    def trainer(self) -> Any:
        return PairwiseSimilarityHead

    @property
    def uncertainty(self) -> Any:
        return BandCalibrator

    @property
    def judge_contract(self) -> JudgeContract:
        return PairwiseJudgeContract()

    @property
    def evaluator(self) -> Any:
        return PromotionGate

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> PairwiseHandle:
        cur = parts.store.read_current_target()
        if cur is not None:
            version, head, profiles = parts.store.load_version_verified(cur)
        else:
            version = "untrained"
            head = PairwiseSimilarityHead(
                learning_rate=spec.head.learning_rate,
                epochs=spec.head.epochs,
                l2=spec.head.l2,
                signal_keys=configured_signal_keys(parts.feature_adapter),
            )
            profiles = dict(spec.profiles)
        return PairwiseHandle(
            config=spec,
            encoder_key=parts.encoder_key,
            encoder_cache=catalog.encoder_cache,
            artifacts=parts.store,
            lock=parts.lock,
            judge=parts.judge,
            budget=parts.budget,
            ledger=parts.ledger,
            feature_adapter=parts.feature_adapter,
            head=head,
            profiles=profiles,
            artifact_version=version,
            violations=catalog.violations,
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
        spec = catalog.config.classifiers[name]
        positive = positive_label_of(spec)
        check_pairwise_gold(name, positive, gold_labels)
        encoder_key = _make_encoder_key(spec.encoder)
        if encoder_key not in catalog.encoder_cache.loaded_keys():
            catalog.encoder_cache.acquire(
                encoder_key, lambda: _build_encoder(spec.encoder)
            )
        feature_adapter = _build_feature_adapter(spec.features)
        sig_keys = configured_signal_keys(feature_adapter)
        features, _ = encode_pairs(
            catalog.encoder_cache,
            encoder_key,
            items,
            feature_adapter=feature_adapter,
            signal_keys=sig_keys,
        )
        head = PairwiseSimilarityHead(
            learning_rate=spec.head.learning_rate,
            epochs=spec.head.epochs,
            l2=spec.head.l2,
            signal_keys=sig_keys,
        )
        head.fit(features, gold_labels, spec.labels)

        profiles = dict(spec.profiles)
        if calibrate_bands:
            preset = catalog.config.presets
            calibrator = BandCalibrator(
                precision_floor=(
                    preset["recall"].precision_floor
                    if preset["recall"].precision_floor is not None
                    else 0.45
                ),
                recall_floor=(
                    preset["precision"].recall_floor
                    if preset["precision"].recall_floor is not None
                    else 0.60
                ),
            )
            scores = head.predict_scores(features)
            profiles = {
                pname: OperatingProfile(
                    name=prof.name,
                    preset=prof.preset,
                    default_band=calibrator.calibrate_band(scores, gold_labels, prof),
                    class_bands=dict(prof.class_bands),
                    gray_fallback=prof.gray_fallback,
                )
                for pname, prof in profiles.items()
            }

        from hybrid_classifier.runtime.artifacts import ArtifactStore

        store = ArtifactStore(catalog.config.runtime.artifact_dir, name)
        version = store.save_and_promote(head, profiles)
        catalog.reload(name)
        return version

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(f"{name!r} is a pairwise task, not an estimator task")

    def predict(
        self,
        handle: Any,
        items: Sequence[Any],
        *,
        profiles: Sequence[str] | None,
        allow_judge: bool,
        judge_all_labels: bool | None,
        ledger: Any = None,
    ) -> list[PairwisePrediction]:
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
        return handle.evaluate(items, gold_labels, profiles=profiles)

    def evaluate_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        raise ValueError(f"{name!r} is a pairwise task, not an estimator task")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> PairwiseLoop:
        options.pop("trainer", None)
        return PairwiseLoop(catalog, name, **options)

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        positive = str(getattr(pred, "positive_label", "") or "")
        scores = dict(pred.scores)
        if not positive and len(scores) == 1:
            positive = next(iter(scores))
        sim = float(getattr(pred, "similarity_score", scores.get(positive, 0.0)))
        return {
            "task": PAIRWISE_TASK,
            "classifier": pred.classifier,
            "item_id": pred.item_id,
            "artifact_version": pred.artifact_version,
            "positive_label": positive,
            "similarity_score": round(min(1.0, max(0.0, sim)), 4),
            "cosine_similarity": round(float(getattr(pred, "cosine_similarity", 0.0)), 4),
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

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        # rebuild the pairwise prediction so the daemon CLI path keeps task,
        # positive_label, similarity_score and cosine_similarity, matching local output.
        scores = {k: float(v) for k, v in payload.get("scores", {}).items()}
        positive = str(payload.get("positive_label", "") or "")
        if not positive and len(scores) == 1:
            positive = next(iter(scores))
        return PairwisePrediction(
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
            task=str(payload.get("task", PAIRWISE_TASK) or PAIRWISE_TASK),
            positive_label=positive or "similar",
            similarity_score=float(
                payload.get("similarity_score", scores.get(positive, 0.0))
            ),
            cosine_similarity=float(payload.get("cosine_similarity", 0.0)),
        )
