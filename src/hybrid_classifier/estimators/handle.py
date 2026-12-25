"""runtime handle for one named estimator, with the same lock-free R1 reads as classifiers."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Sequence

from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.estimators.engine import EstimatePrediction, EstimatorEngine
from hybrid_classifier.estimators.metrics import EstimatorMetrics, compute_estimator_metrics
from hybrid_classifier.estimators.policy import (
    BucketSpec,
    EstimatorProfile,
    deserialize_estimator_policy,
    serialize_estimator_policy,
)
from hybrid_classifier.estimators.ridge import RidgeEnsemble
from hybrid_classifier.features.adapter import FeatureAdapter
from hybrid_classifier.judge.ledger import SqliteBudgetLedger
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.models import Item
from hybrid_classifier.protocols import JudgeAdapter
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.budget import JudgeBudget
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.telemetry.violations import ManifestHashMismatchError, ViolationRegistry


def target_from_record(record: dict[str, Any], target: str, index: int) -> float:
    """read the numeric target from a JSONL record (top-level key, else metadata)."""

    raw = record.get(target, record.get("metadata", {}).get(target) if isinstance(record.get("metadata"), dict) else None)
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"record {index} is missing numeric target {target!r}")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"record {index} target {target!r} is not numeric: {raw!r}") from exc


@dataclass(frozen=True)
class EstimatorSnapshot:
    version: str
    model: RidgeEnsemble
    profiles: dict[str, EstimatorProfile]
    default_profile: str
    buckets: BucketSpec | None


class EstimatorHandle:
    """isolated runtime state for one estimator task."""

    task = "estimator"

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
        snapshot: EstimatorSnapshot | None,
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
        self.violations = violations or ViolationRegistry()
        self._snapshot_lock = threading.Lock()
        self._snapshots: dict[str, EstimatorSnapshot] = {}
        self.snapshot = snapshot
        self.artifact_version = snapshot.version if snapshot is not None else "unfitted"
        if snapshot is not None:
            self._snapshots[snapshot.version] = snapshot

    @staticmethod
    def snapshot_from_policy(version: str, model: RidgeEnsemble, policy: dict[str, Any]) -> EstimatorSnapshot:
        profiles, default_profile, buckets = deserialize_estimator_policy(policy)
        return EstimatorSnapshot(
            version=version,
            model=model,
            profiles=profiles,
            default_profile=default_profile,
            buckets=buckets,
        )

    def _load(self, version: str) -> EstimatorSnapshot:
        try:
            ver, model, policy = self.artifacts.load_estimator_verified(version)
        except ManifestHashMismatchError:
            self.violations.record("manifest_hash_mismatch")
            raise
        return self.snapshot_from_policy(ver, model, policy)

    def _resolve_snapshot_r1(self) -> EstimatorSnapshot | None:
        """R1: readlink(current) once per request; re-verify hashes even for a cached version."""

        version = self.artifacts.read_current_target()
        if version is None:
            return None
        with self._snapshot_lock:
            cached = self._snapshots.get(version)
        if cached is not None:
            try:
                self.artifacts.verify_version(version)
            except ManifestHashMismatchError:
                self.violations.record("manifest_hash_mismatch")
                raise
            return cached
        snap = self._load(version)
        with self._snapshot_lock:
            self._snapshots[snap.version] = snap
            self.snapshot = snap
            self.artifact_version = snap.version
        return snap

    def _engine(self, snap: EstimatorSnapshot) -> EstimatorEngine:
        profiles = dict(snap.profiles)
        # Config may override profile width limits without retraining.
        for name, prof in self.config.estimator_profiles.items():
            if prof.source == "config" and name in profiles:
                profiles[name] = prof
        default_profile = (
            self.config.default_profile
            if self.config.default_profile in profiles
            else snap.default_profile
        )
        return EstimatorEngine(
            classifier=self.config.name,
            encoder_key=self.encoder_key,
            encoder_cache=self.encoder_cache,
            model=snap.model,
            profiles=profiles,
            default_profile=default_profile,
            buckets=snap.buckets,
            judge=self.judge,
            budget=self.budget,
            ledger=self.ledger,
            feature_adapter=self.feature_adapter,
            escalation_mode=self.config.judge.mode,
            artifact_version=snap.version,
            max_tokens=self.config.judge.max_tokens,
            max_retries=self.config.judge.max_retries,
        )

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[EstimatePrediction]:
        snap = self._resolve_snapshot_r1()
        if snap is None:
            raise RuntimeError(f"estimator {self.config.name!r} must be fitted before predict")
        return self._engine(snap).estimate_items(items, profiles=profiles, allow_judge=allow_judge)

    def train(self, items: Sequence[Item], targets: Sequence[float], violations: ViolationRegistry) -> str:
        if len(items) != len(targets):
            raise ValueError("items and targets must have equal length")
        spec = self.config
        adapted = self.feature_adapter.adapt_items(items)
        with self.lock.acquire():
            vectors = self.encoder_cache.encode_items(self.encoder_key, adapted)
            model = RidgeEnsemble(
                kind=spec.estimator.type,
                l2=spec.estimator.l2,
                members=spec.estimator.members,
                seed=spec.estimator.seed,
            )
            model.fit(vectors, [float(t) for t in targets], target_name=spec.target)
            policy = serialize_estimator_policy(
                spec.estimator_profiles,
                default_profile=spec.default_profile,
                buckets=spec.buckets,
            )
            prom = PromotionStore(self.artifacts, lock=self.lock, violations=violations)
            version = prom.train_publish(
                model,
                {},
                manifest_extra={
                    "task": "estimator",
                    "target": spec.target,
                    "encoder_id": spec.encoder.encoder_id,
                    "encoder_revision": spec.encoder.revision,
                    "train_items": len(items),
                },
                profiles_payload=policy,
            )
        return version

    def evaluate(
        self,
        items: Sequence[Item],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, EstimatorMetrics]:
        req = tuple(profiles) if profiles else tuple(self.config.active_profiles)
        preds = self.predict(items, profiles=req, allow_judge=True)
        out: dict[str, EstimatorMetrics] = {}
        buckets = self.snapshot.buckets if self.snapshot is not None else None
        for p_name in req:
            final = [p.by_profile[p_name].value for p in preds]
            hits = None
            if buckets is not None:
                hits = [buckets.bucket_for(f) == buckets.bucket_for(g) for f, g in zip(final, targets)]
            out[p_name] = compute_estimator_metrics(
                classifier=self.config.name,
                profile=p_name,
                preset=preds[0].by_profile[p_name].preset if preds else "",
                gold=list(targets),
                final=final,
                local=[p.local_value for p in preds],
                escalated=[p.by_profile[p_name].escalated for p in preds],
                covered=[p.interval_low <= g <= p.interval_high for p, g in zip(preds, targets)],
                judge_calls=sum(1 for p in preds if p.by_profile[p_name].source == "judge"),
                bucket_hits=hits,
            )
        return out
