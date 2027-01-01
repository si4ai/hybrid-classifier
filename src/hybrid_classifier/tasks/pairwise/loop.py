"""five-stage self-improvement loop for pairwise similarity classifiers."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Sequence
import uuid

from hybrid_classifier.calibration.bands import BandCalibrator
from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.loop.curate import CuratedSplit, CurateStage, LabeledRow, merge_mined_rows
from hybrid_classifier.loop.evaluate import HeldoutEvaluation, ProfileEvaluation, gray_zone_rate
from hybrid_classifier.loop.pipeline import LoopResult, StageTelemetry
from hybrid_classifier.loop.promote import GateDecision, PromotionGate, PromotionStore
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.protocols import ResourceMonitor
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import (
    ClassifierCatalog,
    _build_encoder,
    _build_feature_adapter,
    _make_encoder_key,
)
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.runtime.scorer import SinglePassScorer, compute_eval_metrics
from hybrid_classifier.tasks.pairwise.features import configured_signal_keys, encode_pairs
from hybrid_classifier.tasks.pairwise.handle import check_pairwise_gold, positive_label_of
from hybrid_classifier.tasks.pairwise.head import PairwiseSimilarityHead
from hybrid_classifier.telemetry.bundles import (
    SCHEMA_VERSION,
    RunEnvelope,
    append_audit_jsonl,
    canonical_config_hash,
    default_env_id,
)


class PairwiseLoop:
    """runs curate, train, calibrate, evaluate, promote for a pairwise classifier."""

    def __init__(
        self,
        catalog: ClassifierCatalog,
        classifier: str,
        *,
        gate: PromotionGate | None = None,
        monitor: ResourceMonitor | None = None,
        heldout_fraction: float = 0.25,
        seed: int = 0,
        miners: Sequence[Any] | None = None,
        miner_limit: int = 200,
    ) -> None:
        if classifier not in catalog.config.classifiers:
            raise KeyError(f"Unknown classifier {classifier!r}")
        self.catalog = catalog
        self.classifier = classifier
        self.spec: ClassifierConfig = catalog.config.classifiers[classifier]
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
        self.feature_adapter = _build_feature_adapter(self.spec.features)
        self.store = ArtifactStore(catalog.config.runtime.artifact_dir, classifier)
        self.lock = ClassifierLock(catalog.config.runtime.state_dir, classifier)
        self.promotions = PromotionStore(self.store, lock=self.lock)
        self.state_dir = Path(catalog.config.runtime.state_dir) / classifier
        self.audit_path = self.state_dir / "audit.jsonl"
        self.miner_limit = int(miner_limit)
        if miners is not None:
            self.miners = list(miners)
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
        if self.encoder_key not in self.catalog.encoder_cache.loaded_keys():
            self.catalog.encoder_cache.acquire(
                self.encoder_key, lambda: _build_encoder(self.spec.encoder)
            )

    def _evaluate_head(
        self,
        head: PairwiseSimilarityHead,
        profiles: dict[str, OperatingProfile],
        rows: Sequence[LabeledRow],
        profile_names: Sequence[str],
        *,
        model: str,
    ) -> HeldoutEvaluation:
        items = [r.item for r in rows]
        gold = [list(r.labels) for r in rows]
        features, _ = encode_pairs(
            self.catalog.encoder_cache,
            self.encoder_key,
            items,
            feature_adapter=self.feature_adapter,
            signal_keys=head.signal_keys,
        )
        score_rows = head.predict_scores(features)
        scorer = SinglePassScorer(
            classifier=self.classifier,
            encoder_key=self.encoder_key,
            encoder_cache=self.catalog.encoder_cache,
            head=head,
            profiles=profiles,
            default_profile=self.spec.default_profile,
            artifact_version=model,
        )
        preds = scorer.score_from_scores(
            items, score_rows, profiles=profile_names, allow_judge=False
        )
        metrics = {
            pname: compute_eval_metrics(
                classifier=self.classifier,
                profile=pname,
                labels=self.spec.labels,
                predictions=preds,
                gold_labels=gold,
            )
            for pname in profile_names
        }
        profile_evals = {
            pname: ProfileEvaluation(
                profile=pname,
                preset=profiles[pname].preset,
                metrics=m,
                gray_zone_rate=gray_zone_rate(preds, pname),
            )
            for pname, m in metrics.items()
        }
        return HeldoutEvaluation(
            classifier=self.classifier,
            model=model,
            heldout_items=len(rows),
            by_profile=profile_evals,
        )

    def run(
        self,
        rows: Sequence[LabeledRow],
        heldout_rows: Sequence[LabeledRow] | None = None,
        *,
        promote: bool = True,
    ) -> LoopResult:
        run_id = uuid.uuid4().hex[:12]
        self._telemetry = []
        positive = positive_label_of(self.spec)
        check_pairwise_gold(self.classifier, positive, [r.labels for r in rows])
        if heldout_rows is not None:
            check_pairwise_gold(self.classifier, positive, [r.labels for r in heldout_rows])

        profile_names = tuple(self.spec.active_profiles) or tuple(self.spec.profiles)
        gate_profile = self.spec.default_profile
        envelope = RunEnvelope(
            env_id=self.catalog.config.runtime.env_id or default_env_id(),
            config_hash=canonical_config_hash(self.catalog.config.to_canonical_dict()),
            judge_model_id=self.spec.judge.model or self.spec.judge.adapter,
            pricing_table_version=self.spec.judge.pricing_table_version,
            run_id=run_id,
        )
        baseline_version = self.store.read_current_target()
        self._ensure_encoder()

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
            check_pairwise_gold(self.classifier, positive, [r.labels for r in effective_rows])
        split: CuratedSplit = self.curate.run(self.classifier, effective_rows, heldout_rows)
        self._record("curate", t0)

        t0 = time.perf_counter()
        sig_keys = configured_signal_keys(self.feature_adapter)
        train_items = [r.item for r in split.train]
        train_labels = [list(r.labels) for r in split.train]
        train_feats, _ = encode_pairs(
            self.catalog.encoder_cache,
            self.encoder_key,
            train_items,
            feature_adapter=self.feature_adapter,
            signal_keys=sig_keys,
        )
        head = PairwiseSimilarityHead(
            learning_rate=self.spec.head.learning_rate,
            epochs=self.spec.head.epochs,
            l2=self.spec.head.l2,
            signal_keys=sig_keys,
        )
        head.fit(train_feats, train_labels, self.spec.labels)
        self._record("train", t0)

        t0 = time.perf_counter()
        preset = self.catalog.config.presets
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
        train_scores = head.predict_scores(train_feats)
        tuned: dict[str, OperatingProfile] = {}
        calibration_meta: dict[str, dict[str, Any]] = {}
        for pname, prof in self.spec.profiles.items():
            band = calibrator.calibrate_band(train_scores, train_labels, prof)
            tuned[pname] = OperatingProfile(
                name=prof.name,
                preset=prof.preset,
                default_band=band,
                class_bands=dict(prof.class_bands),
                gray_fallback=prof.gray_fallback,
            )
            calibration_meta[pname] = {
                "preset": prof.preset,
                "low": band.low,
                "high": band.high,
                "source": band.source,
            }
        self._record("calibrate", t0)

        t0 = time.perf_counter()
        candidate_eval = self._evaluate_head(
            head, tuned, split.heldout, profile_names, model="candidate"
        )
        inc_version = self.store.read_current_target()
        incumbent_eval: HeldoutEvaluation | None = None
        if inc_version is not None:
            _, inc_head, inc_profiles = self.store.load_version_verified(inc_version)
            if isinstance(inc_head, PairwiseSimilarityHead):
                inc_names = tuple(
                    p for p in profile_names if p in inc_profiles
                ) or tuple(inc_profiles)
                incumbent_eval = self._evaluate_head(
                    inc_head, inc_profiles, split.heldout, inc_names, model="incumbent"
                )
        self._record("evaluate", t0)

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
                "trainer": head.name,
                "loop_run_id": run_id,
                "split_manifest_hash": split.manifest_hash,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "gate": decision.to_dict(),
            },
        )
        if decision.promote and promote:
            self.promotions.promote(candidate_version, baseline_version=baseline_version)
            outcome = "promote"
        elif decision.promote:
            outcome = "shadow"
        else:
            outcome = "reject"
        self.catalog.reload(self.classifier)
        self._record("promote", t0)

        result = LoopResult(
            run_id=run_id,
            classifier=self.classifier,
            decision=outcome,
            candidate_version=candidate_version,
            incumbent_version=inc_version,
            current_version=self.store.current_version(),
            trainer=head.name,
            split={
                "method": split.split_method,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "dropped_duplicates": split.dropped_duplicates,
                "mined_items": mined_added,
                "mined_skipped_heldout": mined_skipped_heldout,
                "manifest_hash": split.manifest_hash,
            },
            calibration=calibration_meta,
            candidate_eval=candidate_eval.to_dict(),
            incumbent_eval=incumbent_eval.to_dict() if incumbent_eval else None,
            gate=decision.to_dict(),
            telemetry=[t.to_dict() for t in self._telemetry],
            envelope=envelope.to_dict(),
            protocol_violations=self.promotions.violations.snapshot(),
        )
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
        append_audit_jsonl(self.state_dir / "audit", record, run_id=result.run_id)
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        return result

    def rollback(self, target_version: str | None = None) -> str:
        target = self.promotions.rollback(target_version)
        self.catalog.reload(self.classifier)
        return target

    def lineage(self, result: Any, *, wave_id: str, parent_run_id: str | None = None) -> Any:
        """lineage envelope for a result produced by this loop."""

        return result.lineage(
            wave_id=wave_id, producer_loop="pairwise", parent_run_id=parent_run_id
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

        kwargs.setdefault("task_type", "pairwise")
        return result.to_shard_manifest(
            wave_id=wave_id, shard_id=shard_id, producer_loop="pairwise", **kwargs
        )
