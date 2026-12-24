"""Five-stage self-improvement pipeline for one classifier, with per-stage telemetry.

Stages, in order:
  1. curate     disjoint train / held-out split (leak guard)
  2. train      fit candidate head on train split (pluggable Trainer strategy)
  3. calibrate  tune recall / balanced / precision bands on train scores
  4. evaluate   score candidate and incumbent on held-out rows, per profile
  5. promote    held-out gate; atomic promotion or keep incumbent

Calibration runs before the held-out evaluation (rather than after it) so the gated model is exactly the artifact that would be served (calibrated
bands included). Calibration still uses only train rows.

Each stage records a ResourceMonitor snapshot and wall time so the real bottleneck per
stage is visible. One loop per classifier at a time, guarded by the classifier loop lock.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Sequence
import uuid

from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.loop.calibrate import CalibrateStage
from hybrid_classifier.loop.curate import CuratedSplit, CurateStage, LabeledRow
from hybrid_classifier.loop.evaluate import HeldoutEvaluation, HeldoutEvaluator
from hybrid_classifier.loop.promote import GateDecision, PromotionGate, PromotionStore
from hybrid_classifier.loop.train import LinearLogisticTrainer, Trainer
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.protocols import HeadStrategy, ResourceMonitor
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog, _make_encoder_key
from hybrid_classifier.runtime.locks import ClassifierLock

STAGE_ORDER = ("curate", "train", "calibrate", "evaluate", "promote")


@dataclass(frozen=True)
class StageTelemetry:
    stage: str
    elapsed_ms: float
    resources: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "elapsed_ms": self.elapsed_ms, "resources": self.resources}


@dataclass
class LoopResult:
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LoopPipeline:
    """Runs the five stages for one named classifier."""

    def __init__(
        self,
        catalog: ClassifierCatalog,
        classifier: str,
        *,
        trainer: Trainer | None = None,
        gate: PromotionGate | None = None,
        monitor: ResourceMonitor | None = None,
        heldout_fraction: float = 0.25,
        seed: int = 0,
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
        self.curate = CurateStage(heldout_fraction=heldout_fraction, seed=seed)
        self.encoder_key = _make_encoder_key(self.spec.encoder)
        self.store = ArtifactStore(catalog.config.runtime.artifact_dir, classifier)
        self.promotions = PromotionStore(self.store)
        self.lock = ClassifierLock(catalog.config.runtime.state_dir, classifier)
        self.audit_path = Path(catalog.config.runtime.state_dir) / classifier / "audit.jsonl"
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

    def _incumbent(self) -> tuple[str | None, HeadStrategy | None, dict[str, OperatingProfile] | None]:
        version = self.store.current_version()
        if version is None:
            return None, None, None
        _, head, profiles = self.store.load_current()
        return version, head, profiles

    def _audit(self, result: LoopResult) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": result.run_id,
            "classifier": result.classifier,
            "candidate_version": result.candidate_version,
            "incumbent_version": result.incumbent_version,
            "decision": result.decision,
            "gate": result.gate,
            "split_manifest_hash": result.split.get("manifest_hash"),
        }
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def run(
        self,
        rows: Sequence[LabeledRow],
        heldout_rows: Sequence[LabeledRow] | None = None,
    ) -> LoopResult:
        run_id = uuid.uuid4().hex[:12]
        self._telemetry = []
        profile_names = tuple(self.spec.active_profiles) or tuple(self.spec.profiles)
        gate_profile = self.spec.default_profile

        with self.lock.acquire():
            self._ensure_encoder()

            # Stage 1: curate.
            t0 = time.perf_counter()
            split: CuratedSplit = self.curate.run(self.classifier, rows, heldout_rows)
            self._record("curate", t0)

            # Stage 2: train on the train split only.
            t0 = time.perf_counter()
            vectors = self.catalog.encoder_cache.encode_items(
                self.encoder_key, [r.item for r in split.train]
            )
            head = self.trainer.fit(
                vectors, [list(r.labels) for r in split.train], self.spec.labels
            )
            self._record("train", t0)

            # Stage 3: calibrate profiles on train scores only.
            t0 = time.perf_counter()
            calibrator = CalibrateStage(
                encoder_key=self.encoder_key,
                encoder_cache=self.catalog.encoder_cache,
                presets=self.catalog.config.presets,
            )
            tuned, calibration = calibrator.run(head, self.spec.profiles, split.train)
            self._record("calibrate", t0)

            # Stage 4: held-out evaluation of candidate and incumbent.
            t0 = time.perf_counter()
            evaluator = HeldoutEvaluator(
                classifier=self.classifier,
                encoder_key=self.encoder_key,
                encoder_cache=self.catalog.encoder_cache,
                labels=self.spec.labels,
            )
            candidate_eval = evaluator.evaluate(
                head, tuned, split.heldout, profile_names, model="candidate"
            )
            inc_version, inc_head, inc_profiles = self._incumbent()
            incumbent_eval: HeldoutEvaluation | None = None
            if inc_head is not None and inc_profiles is not None:
                inc_names = tuple(p for p in profile_names if p in inc_profiles) or tuple(
                    inc_profiles
                )
                incumbent_eval = evaluator.evaluate(
                    inc_head, inc_profiles, split.heldout, inc_names, model="incumbent"
                )
            self._record("evaluate", t0)

            # Stage 5: gate, then atomic promotion or keep incumbent.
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
                manifest_extra={
                    "trainer": self.trainer.name,
                    "loop_run_id": run_id,
                    "split_manifest_hash": split.manifest_hash,
                    "train_items": len(split.train),
                    "heldout_items": len(split.heldout),
                    "gate": decision.to_dict(),
                },
            )
            if decision.promote:
                self.promotions.promote(candidate_version)
                outcome = "promote"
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
                    "train_items": len(split.train),
                    "heldout_items": len(split.heldout),
                    "dropped_duplicates": split.dropped_duplicates,
                    "manifest_hash": split.manifest_hash,
                },
                calibration={k: v.to_dict() for k, v in calibration.items()},
                candidate_eval=candidate_eval.to_dict(),
                incumbent_eval=incumbent_eval.to_dict() if incumbent_eval else None,
                gate=decision.to_dict(),
                telemetry=[t.to_dict() for t in self._telemetry],
            )
            self._audit(result)
            return result

    def rollback(self, target_version: str | None = None) -> str:
        with self.lock.acquire():
            target = self.promotions.rollback(target_version)
            self.catalog.reload(self.classifier)
            return target
