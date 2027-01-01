"""five-stage self-improvement pipeline for one classifier, with protocol B CAS promotion."""

from __future__ import annotations

from hybrid_classifier.loop.manifests import ShardManifestEmitter

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Sequence, ClassVar
import uuid

from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.loop.calibrate import CalibrateStage
from hybrid_classifier.loop.curate import (
    CuratedSplit,
    CurateStage,
    LabeledRow,
    adapt_rows,
    merge_mined_rows,
)
from hybrid_classifier.calibration.protocol import compute_calibration_metrics
from hybrid_classifier.loop.error_analysis import collect_top_misses
from hybrid_classifier.loop.evaluate import HeldoutEvaluation, HeldoutEvaluator
from hybrid_classifier.loop.promote import GateDecision, PromotionGate, PromotionStore
from hybrid_classifier.loop.train import LinearLogisticTrainer, Trainer
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.protocols import HeadStrategy, ResourceMonitor
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog, _make_encoder_key
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.telemetry.bundles import (
    SCHEMA_VERSION,
    RunEnvelope,
    append_audit_jsonl,
    canonical_config_hash,
    default_env_id,
)

STAGE_ORDER = ("curate", "train", "calibrate", "evaluate", "promote")


@dataclass(frozen=True)
class StageTelemetry:
    stage: str
    elapsed_ms: float
    resources: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "elapsed_ms": self.elapsed_ms, "resources": self.resources}


@dataclass
class LoopResult(ShardManifestEmitter):
    producer_loop: ClassVar[str] = "binary"
    run_id: str
    classifier: str
    decision: str
    candidate_version: str | None
    incumbent_version: str | None
    current_version: str | None
    trainer: str
    split: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, dict[str, Any]] = field(default_factory=dict)
    candidate_eval: dict[str, Any] | None = None
    incumbent_eval: dict[str, Any] | None = None
    gate: dict[str, Any] | None = None
    telemetry: list[dict[str, Any]] = field(default_factory=list)
    envelope: dict[str, Any] = field(default_factory=dict)
    protocol_violations: dict[str, int] = field(default_factory=dict)
    prob_calibration: dict[str, Any] | None = None
    error_analysis: dict[str, Any] | None = None
    precheck: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LoopPipeline:
    """runs the five stages for one named classifier using unlocked W1/W2 and CAS W3."""

    def __init__(
        self,
        catalog: ClassifierCatalog,
        classifier: str,
        *,
        trainer: Trainer | None = None,
        gate: PromotionGate | None = None,
        monitor: ResourceMonitor | None = None,
        heldout_fraction: float = 0.25,
        val_fraction: float = 0.0,
        seed: int = 0,
        miners: Sequence[Any] | None = None,
        miner_limit: int = 200,
        calibration_method: str | None = None,
        top_misses: int = 0,
    ) -> None:
        if classifier not in catalog.config.classifiers:
            raise KeyError(f"Unknown classifier {classifier!r}")
        self.catalog = catalog
        self.classifier = classifier
        self.spec: ClassifierConfig = catalog.config.classifiers[classifier]
        self.trainer: Trainer = trainer or LinearLogisticTrainer(
            learning_rate=self.spec.head.learning_rate,
            epochs=self.spec.head.epochs,
            l2=self.spec.head.l2,
        )
        preset = catalog.config.presets
        default_gate = PromotionGate(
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
        self.gate = gate or default_gate
        self.monitor = monitor or SystemResourceMonitor(probe_gpu=False)
        self.curate = CurateStage(heldout_fraction=heldout_fraction, val_fraction=val_fraction, seed=seed)
        self.calibration_method = (
            str(calibration_method)
            if calibration_method is not None
            else str(self.spec.calibration.method)
        )
        self.calibration_bins = int(self.spec.calibration.bins)
        self.top_misses = max(0, int(top_misses))
        self.encoder_key = _make_encoder_key(self.spec.encoder)
        self.store = ArtifactStore(catalog.config.runtime.artifact_dir, classifier)
        self.lock = ClassifierLock(catalog.config.runtime.state_dir, classifier)
        self.promotions = PromotionStore(self.store, lock=self.lock)
        self.state_dir = Path(catalog.config.runtime.state_dir) / classifier
        self.audit_path = self.state_dir / "audit.jsonl"
        self.miner_limit = int(miner_limit)
        if miners is not None:
            self.miners: list[Any] = list(miners)
        else:
            from hybrid_classifier.miners import build_miner_from_config

            self.miners = [
                build_miner_from_config(mcfg, classifier=classifier)
                for mcfg in self.spec.miners
            ]
        self._telemetry: list[StageTelemetry] = []

    def _record(self, stage: str, started: float) -> None:
        snap = self.monitor.snapshot(stage=f"loop.{stage}", classifier=self.classifier)
        self._telemetry.append(
            StageTelemetry(
                stage=stage,
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                resources=asdict(snap),
            )
        )

    def _ensure_encoder(self) -> None:
        from hybrid_classifier.runtime.catalog import _build_encoder

        if self.encoder_key not in self.catalog.encoder_cache.loaded_keys():
            self.catalog.encoder_cache.acquire(
                self.encoder_key, lambda: _build_encoder(self.spec.encoder)
            )

    def _feature_adapter(self) -> Any:
        """configured [classifiers.<name>.features] adapter, honoring a catalog override."""

        override = self.catalog._feature_adapters_override.get(self.classifier)
        if override is not None:
            return override
        from hybrid_classifier.runtime.catalog import _build_feature_adapter

        return _build_feature_adapter(self.spec.features)

    def _incumbent(self) -> tuple[str | None, HeadStrategy | None, dict[str, OperatingProfile] | None]:
        version = self.store.read_current_target()
        if version is None:
            return None, None, None
        _, head, profiles = self.store.load_version_verified(version)
        return version, head, profiles

    def _audit(self, result: LoopResult) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": SCHEMA_VERSION,
            "env_id": result.envelope.get("env_id", default_env_id()),
            "config_hash": result.envelope.get("config_hash", ""),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": result.run_id,
            "classifier": result.classifier,
            "candidate_version": result.candidate_version,
            "incumbent_version": result.incumbent_version,
            "decision": result.decision,
            "gate": result.gate,
            "split_manifest_hash": result.split.get("manifest_hash"),
        }
        # Per-run/per-process strict JSONL audit file.
        append_audit_jsonl(self.state_dir / "audit", record, run_id=result.run_id)
        # Keep legacy state/<classifier>/audit.jsonl append for backward compatibility.
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def run(
        self,
        rows: Sequence[LabeledRow],
        heldout_rows: Sequence[LabeledRow] | None = None,
        val_rows: Sequence[LabeledRow] | None = None,
        *,
        promote: bool = True,
    ) -> LoopResult:
        run_id = uuid.uuid4().hex[:12]
        self._telemetry = []
        from hybrid_classifier.dashboard.recorder import report_progress
        profile_names = tuple(self.spec.active_profiles) or tuple(self.spec.profiles)
        gate_profile = self.spec.default_profile
        envelope = RunEnvelope(
            env_id=self.catalog.config.runtime.env_id or default_env_id(),
            config_hash=canonical_config_hash(self.catalog.config.to_canonical_dict()),
            judge_model_id=self.spec.judge.model or self.spec.judge.adapter,
            pricing_table_version=self.spec.judge.pricing_table_version,
            run_id=run_id,
        )

        # W1: record baseline_version before unlocked staging/gating.
        baseline_version = self.store.read_current_target()
        self._ensure_encoder()

        # Stage 1: optional domain mining + curate (preserving disjoint split invariants).
        report_progress(stage="curate", progress_pct=10, stage_detail="mining and splitting rows")
        t0 = time.perf_counter()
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
            effective_rows, mined_added, mined_skipped_heldout = merge_mined_rows(
                rows, collected, heldout_rows=heldout_rows
            )
        split: CuratedSplit = self.curate.run(self.classifier, effective_rows, heldout_rows, val_rows)
        self._record("curate", t0)

        # Apply the configured feature adapter after splitting so train,
        # calibrate, and held-out evaluation encode the same text hc predict serves.
        adapter = self._feature_adapter()
        train_rows = adapt_rows(adapter, split.train)
        val_rows_adapted = adapt_rows(adapter, split.val) if split.has_val else []
        heldout_rows_raw = list(split.heldout)

        # Stage 2: train on the train split only.
        report_progress(stage="train", progress_pct=30, stage_detail="encoding and fitting the candidate head")
        t0 = time.perf_counter()
        vectors = self.catalog.encoder_cache.encode_items(
            self.encoder_key, [r.item for r in train_rows]
        )
        head = self.trainer.fit(
            vectors, [list(r.labels) for r in train_rows], self.spec.labels
        )
        self._record("train", t0)

        # Stage 3: calibrate profiles on val scores when a val split exists,
        # otherwise on group-aware out-of-fold train scores (never held-out).
        report_progress(stage="calibrate", progress_pct=50, stage_detail="calibrating profile bands")
        t0 = time.perf_counter()
        calibrator = CalibrateStage(
            encoder_key=self.encoder_key,
            encoder_cache=self.catalog.encoder_cache,
            presets=self.catalog.config.presets,
            trainer=self.trainer,
            labels=self.spec.labels,
            n_folds=5,
            seed=self.curate.seed,
            calibration_method=self.calibration_method,
            calibration_bins=self.calibration_bins,
        )
        tuned, calibration = calibrator.run(
            head,
            self.spec.profiles,
            train_rows,
            val_rows=val_rows_adapted or None,
        )
        prob_calibrator = calibrator.last_prob_calibrator
        self._record("calibrate", t0)

        # Stage 4: held-out evaluation of candidate and incumbent.
        report_progress(stage="evaluate", progress_pct=70, stage_detail="scoring candidate and incumbent on held-out rows")
        t0 = time.perf_counter()
        evaluator = HeldoutEvaluator(
            classifier=self.classifier,
            encoder_key=self.encoder_key,
            encoder_cache=self.catalog.encoder_cache,
            labels=self.spec.labels,
            feature_adapter=adapter,
            precheck=self.spec.precheck,
        )
        candidate_eval = evaluator.evaluate(
            head,
            tuned,
            heldout_rows_raw,
            profile_names,
            model="candidate",
            calibrator=prob_calibrator,
        )
        cand_preds = evaluator.predict(
            head,
            tuned,
            heldout_rows_raw,
            profile_names,
            calibrator=prob_calibrator,
        )
        raw_preds = evaluator.predict(
            head,
            tuned,
            heldout_rows_raw,
            profile_names,
            calibrator=None,
        )
        heldout_gold = [list(r.labels) for r in heldout_rows_raw]
        test_cal_metrics = compute_calibration_metrics(
            [p.scores for p in cand_preds],
            heldout_gold,
            method=prob_calibrator.name,
            raw_scores=[p.scores for p in raw_preds],
            n_bins=self.calibration_bins,
        )
        prob_calibration_summary: dict[str, Any] = {
            "method": prob_calibrator.name,
            "fit_split": "val" if split.has_val else ("train_oof" if prob_calibrator.name != "none" else "none"),
            "params": prob_calibrator.to_dict(),
            "heldout": test_cal_metrics.to_dict(),
        }
        if calibrator.last_calibration_metrics is not None:
            prob_calibration_summary["fit_metrics"] = calibrator.last_calibration_metrics.to_dict()
        precheck_summary: dict[str, Any] | None = None
        if self.spec.precheck.enabled:
            from hybrid_classifier.precheck.engine import (
                combined_precheck_metrics,
                summarize_precheck,
            )

            precheck_summary = summarize_precheck(cand_preds)
            if precheck_summary is not None:
                precheck_summary["combined"] = combined_precheck_metrics(
                    cand_preds,
                    heldout_gold,
                    profiles=profile_names,
                )
        error_analysis_dict: dict[str, Any] | None = None
        if self.top_misses > 0:
            ea = collect_top_misses(
                heldout_rows_raw,
                cand_preds,
                heldout_gold,
                profile_name=gate_profile,
                operating_profile=tuned.get(gate_profile),
                split="test" if split.has_val else "heldout",
                top_k=self.top_misses,
                include_text=bool(self.spec.features.include_text),
            )
            error_analysis_dict = ea.to_dict()
        inc_version, inc_head, inc_profiles = self._incumbent()
        inc_calibrator = (
            self.store.load_calibrator(inc_version)
            if inc_version is not None
            else None
        )
        incumbent_eval: HeldoutEvaluation | None = None
        if inc_head is not None and inc_profiles is not None:
            inc_names = tuple(p for p in profile_names if p in inc_profiles) or tuple(
                inc_profiles
            )
            incumbent_eval = evaluator.evaluate(
                inc_head,
                inc_profiles,
                heldout_rows_raw,
                inc_names,
                model="incumbent",
                calibrator=inc_calibrator,
            )
        self._record("evaluate", t0)

        # Stage 5: gate, staged publish, then CAS promotion under lock.
        report_progress(stage="promote", progress_pct=90, stage_detail="gating and publishing the candidate")
        t0 = time.perf_counter()
        decision: GateDecision = self.gate.decide(
            gate_profile=gate_profile,
            candidate=candidate_eval,
            incumbent=incumbent_eval,
            disjoint=True,
        )
        candidate_version = self.promotions.save_candidate(
            head,
            tuned,
            calibrator=prob_calibrator,
            manifest_extra={
                "trainer": self.trainer.name,
                "loop_run_id": run_id,
                "cycle_id": run_id,
                "model_backend": head.name,
                "operating_profile": gate_profile,
                "split_manifest_hash": split.manifest_hash,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "gate": decision.to_dict(),
                **({"precheck": precheck_summary} if precheck_summary is not None else {}),
            },
        )
        if decision.promote and promote:
            self.promotions.promote(candidate_version, baseline_version=baseline_version)
            outcome = "promote"
        elif decision.promote:
            outcome = "shadow"
        else:
            outcome = "reject"
        self.catalog.reload(self.classifier) if candidate_version else None
        self._record("promote", t0)

        result = LoopResult(
            run_id=run_id,
            classifier=self.classifier,
            decision=outcome,
            candidate_version=candidate_version,
            incumbent_version=inc_version,
            current_version=self.store.current_version(),
            trainer=self.trainer.name,
            split={
                "method": split.split_method,
                "val_split_method": split.val_split_method,
                "train_items": len(split.train),
                "val_items": len(split.val),
                "heldout_items": len(split.heldout),
                "dropped_duplicates": split.dropped_duplicates,
                "mined_items": mined_added,
                "mined_skipped_heldout": mined_skipped_heldout,
                "manifest_hash": split.manifest_hash,
            },
            calibration={k: v.to_dict() for k, v in calibration.items()},
            candidate_eval=candidate_eval.to_dict(),
            incumbent_eval=incumbent_eval.to_dict() if incumbent_eval else None,
            gate=decision.to_dict(),
            telemetry=[t.to_dict() for t in self._telemetry],
            envelope=envelope.to_dict(),
            protocol_violations=self.promotions.violations.snapshot(),
            prob_calibration=prob_calibration_summary,
            error_analysis=error_analysis_dict,
            precheck=precheck_summary,
        )
        self._audit(result)
        return result

    def rollback(self, target_version: str | None = None) -> str:
        target = self.promotions.rollback(target_version)
        self.catalog.reload(self.classifier)
        return target

    def lineage(self, result: Any, *, wave_id: str, parent_run_id: str | None = None) -> Any:
        """lineage envelope for a result produced by this loop."""

        return result.lineage(
            wave_id=wave_id, producer_loop="binary", parent_run_id=parent_run_id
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
            wave_id=wave_id, shard_id=shard_id, producer_loop="binary", **kwargs
        )


def build_loop(catalog: ClassifierCatalog, classifier: str, **options: Any) -> Any:
    """build the self-improvement loop for a classifier through its task strategy."""
    from hybrid_classifier.tasks import strategy_for

    if classifier not in catalog.config.classifiers:
        # delegate so the existing unknown-classifier error is unchanged.
        return LoopPipeline(catalog, classifier, **options)
    task = catalog.config.classifiers[classifier].task
    return strategy_for(task).make_loop(catalog, classifier, **options)
