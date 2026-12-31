"""self-improvement loop for estimator mode: curate, train, evaluate, gate, promote.

Reuses the classifier loop's leak-checked CurateStage and the protocol B
PromotionStore (staged publish, held-out gate, CAS promotion, rollback). The gate
promotes a candidate only when its held-out mae is not worse than the incumbent's
by more than mae_tolerance (relative), so a regressed candidate never becomes
current.
"""

from __future__ import annotations

from hybrid_classifier.loop.manifests import ShardManifestEmitter

from dataclasses import asdict, dataclass, field, replace
import time
from typing import Any, Sequence, ClassVar
import uuid

from hybrid_classifier.estimators.handle import EstimatorHandle
from hybrid_classifier.estimators.metrics import compute_estimator_metrics
from hybrid_classifier.estimators.policy import assess_uncertainty, serialize_estimator_policy
from hybrid_classifier.estimators.ridge import RidgeEnsemble
from hybrid_classifier.loop.curate import CuratedSplit, CurateStage, LabeledRow, merge_mined_rows
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog, _make_encoder_key
from hybrid_classifier.runtime.locks import ClassifierLock


@dataclass
class EstimatorLoopResult(ShardManifestEmitter):
    producer_loop: ClassVar[str] = "estimator"

    run_id: str
    classifier: str
    task: str
    decision: str
    candidate_version: str | None
    incumbent_version: str | None
    current_version: str | None
    profile: str
    split: dict[str, Any] = field(default_factory=dict)
    candidate_eval: dict[str, Any] | None = None
    incumbent_eval: dict[str, Any] | None = None
    gate: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _estimator_miner(miner: Any) -> Any:
    """estimator log rows are labeled by a numeric target, not by escalation or verdict."""
    from hybrid_classifier.miners import EscalationLogMiner

    if isinstance(miner, EscalationLogMiner):
        miner.only_escalated = False
        miner.require_verdict = False
    return miner


def _with_target_label(mined: Any, target: str) -> Any:
    """mark a mined item as labeled when it carries the numeric estimator target."""
    from hybrid_classifier.miners.protocol import MinedItem

    if not isinstance(mined, MinedItem):
        return mined
    meta = mined.item.metadata
    raw = meta.get(target, mined.metadata.get(target))
    if raw is None or isinstance(raw, bool):
        return mined
    try:
        float(raw)
    except (TypeError, ValueError):
        return mined
    if target not in meta:
        item = replace(mined.item, metadata={**meta, target: raw})
        mined = replace(mined, item=item)
    return replace(mined, has_label=True)


def _targets(rows: Sequence[LabeledRow], target: str) -> list[float]:
    out: list[float] = []
    for idx, row in enumerate(rows, start=1):
        raw = row.item.metadata.get(target)
        if raw is None or isinstance(raw, bool):
            raise ValueError(f"row {row.item.id!r} (#{idx}) is missing numeric target {target!r}")
        out.append(float(raw))
    return out


class EstimatorLoop:
    def __init__(
        self,
        catalog: ClassifierCatalog,
        classifier: str,
        *,
        heldout_fraction: float = 0.25,
        seed: int = 0,
        mae_tolerance: float = 0.0,
        miners: Sequence[Any] | None = None,
        miner_limit: int = 200,
    ) -> None:
        if classifier not in catalog.config.classifiers:
            raise KeyError(f"unknown classifier {classifier!r}")
        self.catalog = catalog
        self.classifier = classifier
        self.spec = catalog.config.classifiers[classifier]
        if not self.spec.is_estimator:
            raise ValueError(f"{classifier!r} is not an estimator task")
        self.curate = CurateStage(heldout_fraction=heldout_fraction, seed=seed)
        self.encoder_key = _make_encoder_key(self.spec.encoder)
        self.store = ArtifactStore(catalog.config.runtime.artifact_dir, classifier)
        self.lock = ClassifierLock(catalog.config.runtime.state_dir, classifier)
        self.promotions = PromotionStore(self.store, lock=self.lock, violations=catalog.violations)
        self.mae_tolerance = mae_tolerance
        self.miner_limit = int(miner_limit)
        if miners is not None:
            self.miners: list[Any] = list(miners)
        else:
            from hybrid_classifier.miners import build_miner_from_config

            self.miners = [
                _estimator_miner(build_miner_from_config(mcfg, classifier=classifier))
                for mcfg in self.spec.miners
            ]

    def _ensure_encoder(self) -> None:
        from hybrid_classifier.runtime.catalog import _build_encoder, _build_feature_adapter

        if self.encoder_key not in self.catalog.encoder_cache.loaded_keys():
            self.catalog.encoder_cache.acquire(
                self.encoder_key, lambda: _build_encoder(self.spec.encoder)
            )
        self.feature_adapter = _build_feature_adapter(self.spec.features)

    def _vectors(self, rows: Sequence[LabeledRow]) -> list[list[float]]:
        items = self.feature_adapter.adapt_items([r.item for r in rows])
        return self.catalog.encoder_cache.encode_items(self.encoder_key, items)

    def _eval(self, model: RidgeEnsemble, rows: Sequence[LabeledRow], name: str) -> dict[str, Any]:
        gold = _targets(rows, self.spec.target)
        profile = self.spec.default_profile
        prof = self.spec.estimator_profiles[profile]
        local: list[float] = []
        covered: list[bool] = []
        gray: list[bool] = []
        for vec, g in zip(self._vectors(rows), gold):
            value, disagreement = model.predict_one(vec)
            a = assess_uncertainty(
                value=value,
                disagreement=disagreement,
                residual_std=model.residual_std,
                target_std=model.target_std,
                target_min=model.target_min,
                target_max=model.target_max,
                profile=prof,
            )
            local.append(value)
            covered.append(a.interval_low <= g <= a.interval_high)
            gray.append(a.gray)
        buckets = self.spec.buckets
        hits = None
        if buckets is not None:
            hits = [buckets.bucket_for(f) == buckets.bucket_for(g) for f, g in zip(local, gold)]
        metrics = compute_estimator_metrics(
            classifier=self.classifier,
            profile=profile,
            preset=prof.preset,
            gold=gold,
            final=local,
            local=local,
            escalated=gray,
            covered=covered,
            judge_calls=0,
            bucket_hits=hits,
        )
        payload = metrics.to_dict()
        payload["model"] = name
        return payload

    def run(
        self,
        rows: Sequence[LabeledRow],
        heldout_rows: Sequence[LabeledRow] | None = None,
        *,
        promote: bool = True,
    ) -> EstimatorLoopResult:
        run_id = uuid.uuid4().hex[:12]
        baseline = self.store.read_current_target()
        self._ensure_encoder()
        # stage 1: optional domain mining, leak-safe against an explicit held-out split.
        mined_added = 0
        mined_skipped_heldout = 0
        effective_rows: Sequence[LabeledRow] = rows
        if self.miners:
            collected: list[Any] = []
            for idx, miner in enumerate(self.miners):
                limit = (
                    self.spec.miners[idx].limit
                    if idx < len(self.spec.miners)
                    else self.miner_limit
                )
                if hasattr(miner, "mine_items"):
                    collected.extend(miner.mine_items(limit))
            # for an estimator the label is the numeric target, not a judge verdict.
            labeled = [_with_target_label(m, self.spec.target) for m in collected]
            effective_rows, mined_added, mined_skipped_heldout = merge_mined_rows(
                rows, labeled, heldout_rows=heldout_rows
            )
            _targets(effective_rows, self.spec.target)
        split: CuratedSplit = self.curate.run(self.classifier, effective_rows, heldout_rows)
        spec = self.spec
        model = RidgeEnsemble(
            kind=spec.estimator.type,
            l2=spec.estimator.l2,
            members=spec.estimator.members,
            seed=spec.estimator.seed,
        )
        model.fit(self._vectors(split.train), _targets(split.train, spec.target), target_name=spec.target)
        candidate_eval = self._eval(model, split.heldout, "candidate")

        incumbent_eval = None
        inc_version = baseline
        if baseline is not None:
            _, inc_model, _policy = self.store.load_estimator_verified(baseline)
            incumbent_eval = self._eval(inc_model, split.heldout, "incumbent")

        if incumbent_eval is None:
            gate_ok = True
            reason = "no incumbent"
        else:
            limit = incumbent_eval["mae"] * (1.0 + self.mae_tolerance)
            gate_ok = candidate_eval["mae"] <= limit
            reason = (
                "held-out mae not worse than incumbent"
                if gate_ok
                else "held-out mae regressed beyond tolerance"
            )
        gate = {
            "promote": gate_ok,
            "reason": reason,
            "metric": "mae",
            "mae_tolerance": self.mae_tolerance,
            "candidate_mae": candidate_eval["mae"],
            "incumbent_mae": incumbent_eval["mae"] if incumbent_eval else None,
        }
        policy = serialize_estimator_policy(
            spec.estimator_profiles, default_profile=spec.default_profile, buckets=spec.buckets
        )
        version = self.promotions.save_candidate(
            model,
            {},
            manifest_extra={
                "task": "estimator",
                "target": spec.target,
                "trainer": model.name,
                "loop_run_id": run_id,
                "split_manifest_hash": split.manifest_hash,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "gate": gate,
            },
            profiles_payload=policy,
        )
        if gate_ok and promote:
            self.promotions.promote(version, baseline_version=baseline)
        if not promote and gate_ok:
            gate["promotion_skipped"] = "inner shard in wave"
        self.catalog.reload(self.classifier)
        return EstimatorLoopResult(
            run_id=run_id,
            classifier=self.classifier,
            task="estimator",
            decision=("promote" if gate_ok else "reject") if promote else ("shadow" if gate_ok else "reject"),
            candidate_version=version,
            incumbent_version=inc_version,
            current_version=self.store.current_version(),
            profile=spec.default_profile,
            split={
                "method": split.split_method,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "dropped_duplicates": split.dropped_duplicates,
                "manifest_hash": split.manifest_hash,
                "mined_items": mined_added,
                "mined_skipped_heldout": mined_skipped_heldout,
            },
            candidate_eval=candidate_eval,
            incumbent_eval=incumbent_eval,
            gate=gate,
        )

    def rollback(self, target_version: str | None = None) -> str:
        target = self.promotions.rollback(target_version)
        self.catalog.reload(self.classifier)
        return target

    def lineage(self, result: Any, *, wave_id: str, parent_run_id: str | None = None) -> Any:
        """lineage envelope for a result produced by this loop."""

        return result.lineage(
            wave_id=wave_id, producer_loop="estimator", parent_run_id=parent_run_id
        )

    def to_shard_manifest(
        self,
        result: Any,
        *,
        wave_id: str,
        shard_id: str = "shard-000",
        **kwargs: Any,
    ) -> Any:
        """shard manifest for a result produced by this loop; never promotes."""

        return result.to_shard_manifest(
            wave_id=wave_id, shard_id=shard_id, producer_loop="estimator", **kwargs
        )
