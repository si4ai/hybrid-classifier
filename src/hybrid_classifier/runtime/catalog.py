"""ClassifierCatalog managing isolated named classifiers with protocol A & B integration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator, compute_oof_scores
from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.config.schema import (
    CatalogConfig,
    ClassifierConfig,
    EncoderConfig,
    FeatureAdapterConfig,
    JudgeConfig,
)
from hybrid_classifier.encoders.finetune import (
    FineTuneConfig,
    FineTunedEncoder,
    VALID_FINETUNE_STRATEGIES,
)
from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.encoders.onnx_sentence import build_onnx_encoder, wants_onnx
from hybrid_classifier.encoders.sentence_transformer import SentenceTransformerEncoder
from hybrid_classifier.features.adapter import (
    DictSignalAdapter,
    FeatureAdapter,
    TextFeatureAdapter,
)
from hybrid_classifier.features.packs import default_signal_pack_registry
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.judge.ledger import SqliteBudgetLedger
from hybrid_classifier.judges.cli_stdio import CliStdioJudge
from hybrid_classifier.judges.file_queue import FileQueueJudge
from hybrid_classifier.judges.noop import NoopJudge
from hybrid_classifier.judges.openai_compatible import OpenAICompatibleJudge
from hybrid_classifier.models import EvalMetrics, Item, OperatingProfile, Prediction
from hybrid_classifier.protocols import EncoderAdapter, HeadStrategy, JudgeAdapter
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.budget import JudgeBudget
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.runtime.scorer import SinglePassScorer, compute_eval_metrics
from hybrid_classifier.telemetry.bundles import default_env_id
from hybrid_classifier.telemetry.violations import ManifestHashMismatchError, ViolationRegistry


def _make_encoder_key(cfg: EncoderConfig) -> EncoderKey:
    return (cfg.encoder_id, cfg.revision, cfg.device, cfg.dtype)


def _build_encoder(cfg: EncoderConfig) -> EncoderAdapter:
    if cfg.type == "hash_projection":
        return HashProjectionEncoder(
            encoder_id=cfg.encoder_id,
            revision=cfg.revision,
            device=cfg.device,
            dtype=cfg.dtype,
            dims=cfg.dims,
        )
    if wants_onnx(cfg.type, cfg.backend):
        return build_onnx_encoder(cfg)
    if cfg.type == "sentence_transformer":
        return SentenceTransformerEncoder(
            cfg.model_name or cfg.encoder_id,
            encoder_id=cfg.encoder_id,
            revision=cfg.revision,
            device=cfg.device,
            dtype=cfg.dtype,
            dims=cfg.dims,
        )
    if cfg.type == "finetuned" or cfg.type in VALID_FINETUNE_STRATEGIES:
        strategy = cfg.strategy if cfg.type == "finetuned" else cfg.type
        ft_cfg = FineTuneConfig(
            strategy=strategy,
            base_encoder=cfg.base_encoder,
            model_name=cfg.model_name,
            encoder_id=cfg.encoder_id,
            revision=cfg.revision,
            device=cfg.device,
            dtype=cfg.dtype,
            dims=cfg.dims,
            input_dims=cfg.input_dims,
            epochs=cfg.epochs,
            learning_rate=cfg.learning_rate,
            l2=cfg.l2,
            margin=cfg.margin,
            pairs_per_example=cfg.pairs_per_example,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            lora_target_modules=cfg.lora_target_modules,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            checkpoint_dir=cfg.checkpoint_dir,
        )
        return FineTunedEncoder(ft_cfg)
    raise ValueError(f"Unsupported encoder type: {cfg.type!r}")


def _build_feature_adapter(cfg: FeatureAdapterConfig) -> FeatureAdapter:
    if cfg.type == "text":
        return TextFeatureAdapter(metadata_fields=cfg.metadata_fields)
    if cfg.type == "dict_signals":
        return DictSignalAdapter(
            signal_keys=cfg.signal_keys,
            include_text=cfg.include_text,
            signal_prefix=cfg.signal_prefix,
        )
    packs = default_signal_pack_registry()
    if packs.has(cfg.type):
        kwargs: dict[str, Any] = {"include_text": cfg.include_text}
        if cfg.signal_prefix != "sig":
            kwargs["signal_prefix"] = cfg.signal_prefix
        return packs.create(cfg.type, **kwargs)
    raise ValueError(f"Unsupported feature adapter type: {cfg.type!r}")


def _build_judge(cfg: JudgeConfig) -> JudgeAdapter:
    if cfg.adapter == "noop":
        return NoopJudge()
    if cfg.adapter == "file_queue":
        return FileQueueJudge(
            cfg.queue_dir or "state/judge_queue", poll_timeout_s=float(cfg.poll_timeout_s)
        )
    if cfg.adapter == "cli_stdio":
        return CliStdioJudge(cfg.command, timeout_s=cfg.timeout_s)
    if cfg.adapter == "openai_compatible":
        return OpenAICompatibleJudge(
            cfg.endpoint,
            cfg.model,
            api_key_env=cfg.api_key_env,
            timeout_s=cfg.timeout_s,
            max_tokens=cfg.max_tokens,
            include_local_scores=cfg.include_local_scores,
            local_scores_top_k=cfg.local_scores_top_k,
        )
    raise ValueError(f"Unsupported judge adapter: {cfg.adapter!r}")


@dataclass(frozen=True)
class ClassifierInfo:
    name: str
    labels: tuple[str, ...]
    default_profile: str
    active_profiles: tuple[str, ...]
    loaded: bool
    artifact_version: str | None


@dataclass(frozen=True)
class HandleParts:
    """shared per-classifier runtime pieces handed to a task strategy when loading."""

    encoder_key: EncoderKey
    store: ArtifactStore
    lock: ClassifierLock
    judge: JudgeAdapter
    feature_adapter: FeatureAdapter
    budget: JudgeBudget
    ledger: SqliteBudgetLedger


@dataclass(frozen=True)
class VerifiedSnapshot:
    """immutable hash-verified artifact snapshot pinned for the duration of a request."""

    version: str
    head: HeadStrategy
    profiles: dict[str, OperatingProfile]
    calibrator: ProbabilityCalibrator | None = None


class ClassifierHandle:
    """isolated runtime state for one named classifier with lock-free per-request R1 reads."""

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
        head: HeadStrategy,
        profiles: dict[str, OperatingProfile],
        artifact_version: str,
        calibrator: ProbabilityCalibrator | None = None,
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
        self.head = head
        self.profiles = profiles
        self.artifact_version = artifact_version
        self.calibrator = calibrator
        self.violations = violations or ViolationRegistry()
        self._snapshot_lock = threading.Lock()
        self._snapshots: dict[str, VerifiedSnapshot] = {}
        if artifact_version != "unfitted":
            self._snapshots[artifact_version] = VerifiedSnapshot(
                version=artifact_version,
                head=head,
                profiles=dict(profiles),
                calibrator=calibrator,
            )
        self._scorer = self._make_scorer(head, profiles, artifact_version, calibrator=calibrator)

    def _make_scorer(
        self,
        head: HeadStrategy,
        profiles: dict[str, OperatingProfile],
        artifact_version: str,
        *,
        calibrator: ProbabilityCalibrator | None = None,
        ledger: SqliteBudgetLedger | None = None,
        judge_all_labels: bool | None = None,
    ) -> SinglePassScorer:
        use_all = (
            self.config.judge.candidate_scope == "all"
            if judge_all_labels is None
            else bool(judge_all_labels)
        )
        return SinglePassScorer(
            classifier=self.config.name,
            encoder_key=self.encoder_key,
            encoder_cache=self.encoder_cache,
            head=head,
            profiles=profiles,
            default_profile=self.config.default_profile,
            judge=self.judge,
            budget=self.budget,
            ledger=ledger or self.ledger,
            feature_adapter=self.feature_adapter,
            escalation_mode=self.config.judge.mode,
            artifact_version=artifact_version,
            max_tokens=self.config.judge.max_tokens,
            max_retries=self.config.judge.max_retries,
            judge_all_labels=use_all,
            all_labels=self.config.labels,
            calibrator=calibrator,
        )

    def _resolve_snapshot_r1(self) -> VerifiedSnapshot | None:
        """R1 lock-free read: readlink(current) once per request and verify hashes if new."""

        version = self.artifacts.read_current_target()
        if version is None:
            return None
        with self._snapshot_lock:
            cached = self._snapshots.get(version)
        if cached is not None:
            # Re-verify the cached version on every request so a version tampered
            # after it was loaded (for example while hc serve is running) fails closed.
            try:
                self.artifacts.verify_version(version)
            except ManifestHashMismatchError:
                self.violations.record("manifest_hash_mismatch")
                raise
            return cached
        try:
            ver, head, profiles = self.artifacts.load_version_verified(version)
            calibrator = self.artifacts.load_calibrator(ver)
        except ManifestHashMismatchError:
            self.violations.record("manifest_hash_mismatch")
            raise
        snap = VerifiedSnapshot(version=ver, head=head, profiles=profiles, calibrator=calibrator)
        with self._snapshot_lock:
            self._snapshots[ver] = snap
            self.artifact_version = ver
            self.head = head
            self.profiles = profiles
            self.calibrator = calibrator
        return snap

    def _load_version_snapshot(self, version: str) -> VerifiedSnapshot:
        """Load and verify a specific artifact version without altering current."""
        try:
            ver, head, profiles = self.artifacts.load_version_verified(version)
            calibrator = self.artifacts.load_calibrator(ver)
        except ManifestHashMismatchError:
            self.violations.record("manifest_hash_mismatch")
            raise
        return VerifiedSnapshot(version=ver, head=head, profiles=profiles, calibrator=calibrator)

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
        ledger: SqliteBudgetLedger | None = None,
        version: str | None = None,
    ) -> list[Prediction]:
        snap = self._load_version_snapshot(version) if version is not None else self._resolve_snapshot_r1()
        if snap is None:
            if ledger is not None:
                scorer = self._make_scorer(
                    self.head,
                    self.profiles,
                    self.artifact_version,
                    calibrator=self.calibrator,
                    ledger=ledger,
                    judge_all_labels=judge_all_labels,
                )
                return scorer.score_items(
                    items,
                    profiles=profiles,
                    allow_judge=allow_judge,
                    judge_all_labels=judge_all_labels,
                )
            return self._scorer.score_items(
                items,
                profiles=profiles,
                allow_judge=allow_judge,
                judge_all_labels=judge_all_labels,
            )
        scorer = self._make_scorer(
            snap.head,
            snap.profiles,
            snap.version,
            calibrator=snap.calibrator,
            ledger=ledger,
            judge_all_labels=judge_all_labels,
        )
        return scorer.score_items(
            items,
            profiles=profiles,
            allow_judge=allow_judge,
            judge_all_labels=judge_all_labels,
        )


class ClassifierCatalog:
    """creates, loads, lists, reloads, and unloads isolated named classifiers."""

    def __init__(
        self,
        config: CatalogConfig,
        *,
        encoder_cache: EncoderCache | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.encoder_cache = encoder_cache or EncoderCache(
            max_batch_size=config.encoder_cache.max_batch_size,
            embedding_cache=config.encoder_cache.embedding_cache,
        )
        self._lock = threading.RLock()
        self._specs: dict[str, ClassifierConfig] = dict(config.classifiers)
        self._loaded: dict[str, ClassifierHandle] = {}
        self._judges_override: dict[str, JudgeAdapter] = {}
        self._feature_adapters_override: dict[str, FeatureAdapter] = {}
        self.violations = ViolationRegistry()

    def set_judge(self, name: str, judge: JudgeAdapter) -> None:
        with self._lock:
            self._judges_override[name] = judge
            if name in self._loaded:
                handle = self._loaded[name]
                handle.judge = judge
                if hasattr(handle, "_scorer"):
                    handle._scorer.judge = judge

    def set_feature_adapter(self, name: str, adapter: FeatureAdapter) -> None:
        with self._lock:
            self._feature_adapters_override[name] = adapter
            if name in self._loaded:
                handle = self._loaded[name]
                handle.feature_adapter = adapter
                if hasattr(handle, "_scorer"):
                    handle._scorer.feature_adapter = adapter

    def budget_ledger(
        self, name: str, *, window_id: str | None = None
    ) -> SqliteBudgetLedger:
        with self._lock:
            if window_id is None and name in self._loaded:
                return self._loaded[name].ledger
            if name not in self._specs:
                raise KeyError(f"unknown classifier {name!r}")
            spec = self._specs[name]
            effective_window = window_id if window_id is not None else spec.judge.budget_window
            db_path = Path(self.config.runtime.state_dir) / name / "judge_budget.sqlite3"
            return SqliteBudgetLedger(
                db_path,
                classifier=name,
                cap_calls=spec.judge.max_calls_per_run,
                cap_tokens=spec.judge.max_tokens_per_window,
                lease_ttl_s=spec.judge.lease_ttl_s,
                window_id=effective_window,
                host_env_id=self.config.runtime.env_id or default_env_id(),
                violations=self.violations,
            )

    def create(self, spec: ClassifierConfig) -> ClassifierConfig:
        spec.validate()
        with self._lock:
            if spec.name in self._specs:
                raise ValueError(f"Classifier {spec.name!r} already exists in catalog")
            self._specs[spec.name] = spec
            return spec

    def list(self) -> list[ClassifierInfo]:
        with self._lock:
            out: list[ClassifierInfo] = []
            for name in sorted(self._specs):
                spec = self._specs[name]
                handle = self._loaded.get(name)
                store = ArtifactStore(self.config.runtime.artifact_dir, name)
                live_ver = store.read_current_target()
                out.append(
                    ClassifierInfo(
                        name=name,
                        labels=spec.labels,
                        default_profile=spec.default_profile,
                        active_profiles=spec.active_profiles,
                        loaded=handle is not None,
                        artifact_version=(
                            live_ver
                            if live_ver is not None
                            else (handle.artifact_version if handle is not None else None)
                        ),
                    )
                )
            return out

    def artifact_includes_top_level_signals(
        self, name: str, *, version: str | None = None
    ) -> bool:
        """return True only if the loaded artifact explicitly opts into top-level signals merging."""

        with self._lock:
            if name not in self._specs:
                return False
            store = ArtifactStore(self.config.runtime.artifact_dir, name)
            return store.includes_top_level_signals(version)

    def load(self, name: str) -> ClassifierHandle:
        with self._lock:
            if name in self._loaded:
                return self._loaded[name]
            if name not in self._specs:
                raise KeyError(f"unknown classifier {name!r}")
            spec = self._specs[name]
            enc_key = _make_encoder_key(spec.encoder)
            self.encoder_cache.acquire(enc_key, lambda: _build_encoder(spec.encoder))

            store = ArtifactStore(self.config.runtime.artifact_dir, name, default_license=spec.license)
            lock = ClassifierLock(self.config.runtime.state_dir, name)
            judge = self._judges_override.get(name) or _build_judge(spec.judge)
            feature_adapter = self._feature_adapters_override.get(name) or _build_feature_adapter(
                spec.features
            )
            budget = JudgeBudget(
                max_calls_per_run=spec.judge.max_calls_per_run,
                max_concurrency=spec.judge.max_concurrency,
            )
            db_path = Path(self.config.runtime.state_dir) / name / "judge_budget.sqlite3"
            ledger = SqliteBudgetLedger(
                db_path,
                classifier=name,
                cap_calls=spec.judge.max_calls_per_run,
                cap_tokens=spec.judge.max_tokens_per_window,
                lease_ttl_s=spec.judge.lease_ttl_s,
                window_id=spec.judge.budget_window,
                host_env_id=self.config.runtime.env_id or default_env_id(),
                violations=self.violations,
            )

            from hybrid_classifier.tasks import strategy_for

            parts = HandleParts(
                encoder_key=enc_key,
                store=store,
                lock=lock,
                judge=judge,
                feature_adapter=feature_adapter,
                budget=budget,
                ledger=ledger,
            )
            handle = strategy_for(spec.task).load_handle(self, spec, parts)
            self._loaded[name] = handle
            return handle

    def _load_classifier_handle(self, spec: ClassifierConfig, parts: HandleParts) -> ClassifierHandle:
        store = parts.store
        calibrator: ProbabilityCalibrator | None = None
        if store.current_version() is not None:
            version, head, profiles = store.load_current()
            calibrator = store.load_calibrator(version)
        else:
            head = LinearLogisticHead(
                learning_rate=spec.head.learning_rate,
                epochs=spec.head.epochs,
                l2=spec.head.l2,
            )
            profiles = dict(spec.profiles)
            version = "unfitted"

        return ClassifierHandle(
            config=spec,
            encoder_key=parts.encoder_key,
            encoder_cache=self.encoder_cache,
            artifacts=store,
            lock=parts.lock,
            judge=parts.judge,
            budget=parts.budget,
            ledger=parts.ledger,
            feature_adapter=parts.feature_adapter,
            head=head,
            profiles=profiles,
            artifact_version=version,
            calibrator=calibrator,
            violations=self.violations,
        )

    def _load_estimator(
        self,
        spec: ClassifierConfig,
        enc_key: EncoderKey,
        store: ArtifactStore,
        lock: ClassifierLock,
        judge: JudgeAdapter,
        feature_adapter: FeatureAdapter,
        budget: JudgeBudget,
        ledger: SqliteBudgetLedger,
    ) -> Any:
        from hybrid_classifier.estimators.handle import EstimatorHandle

        snapshot = None
        if store.current_version() is not None:
            version, model, policy = store.load_current_estimator()
            snapshot = EstimatorHandle.snapshot_from_policy(version, model, policy)
        return EstimatorHandle(
            config=spec,
            encoder_key=enc_key,
            encoder_cache=self.encoder_cache,
            artifacts=store,
            lock=lock,
            judge=judge,
            budget=budget,
            ledger=ledger,
            feature_adapter=feature_adapter,
            snapshot=snapshot,
            violations=self.violations,
        )

    def task_of(self, name: str) -> str:
        if name not in self._specs:
            raise KeyError(f"unknown classifier {name!r}")
        return self._specs[name].task

    def get(self, name: str) -> ClassifierHandle:
        return self.load(name)

    def unload(self, name: str) -> bool:
        with self._lock:
            handle = self._loaded.pop(name, None)
            if handle is None:
                return False
            self.encoder_cache.release(handle.encoder_key)
            return True

    def reload(self, name: str) -> ClassifierHandle:
        with self._lock:
            if name in self._loaded:
                self.unload(name)
            return self.load(name)

    def preload(self, names: Sequence[str] | None = None) -> list[str]:
        with self._lock:
            targets = (
                list(names)
                if names is not None
                else [name for name, spec in self._specs.items() if spec.preload]
            )
        for name in targets:
            self.load(name)
        return targets

    def train(
        self,
        name: str,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        from hybrid_classifier.tasks import strategy_for

        handle = self.load(name)
        return strategy_for(handle.config.task).train_labels(
            self, name, items, gold_labels, calibrate_bands=calibrate_bands
        )

    def _train_classifier(
        self,
        name: str,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
        promote: bool = True,
    ) -> str:
        from hybrid_classifier.loop.promote import PromotionStore

        handle = self.load(name)
        from hybrid_classifier.dashboard.recorder import report_progress

        adapted_items = handle.feature_adapter.adapt_items(items)
        with handle.lock.acquire():
            encoder = self.encoder_cache.get_encoder(handle.encoder_key)
            if isinstance(encoder, FineTunedEncoder):
                report_progress(stage="finetune", progress_pct=20, stage_detail=f"fine-tuning encoder ({encoder.config.strategy})")
                encoder.fit(
                    [it.text for it in adapted_items],
                    gold_labels,
                    handle.config.labels,
                )
                self.encoder_cache.invalidate_embeddings(handle.encoder_key)
            report_progress(stage="encode", progress_pct=35, stage_detail=f"encoding {len(items)} items")
            vectors = self.encoder_cache.encode_items(handle.encoder_key, adapted_items)
            report_progress(stage="train", progress_pct=50, stage_detail="fitting head")
            head = LinearLogisticHead(
                learning_rate=handle.config.head.learning_rate,
                epochs=handle.config.head.epochs,
                l2=handle.config.head.l2,
            )
            head.fit(vectors, gold_labels, handle.config.labels)

            profiles = dict(handle.config.profiles)
            if calibrate_bands:
                report_progress(stage="calibrate", progress_pct=70, stage_detail="calibrating profile bands")
                from hybrid_classifier.loop.train import LinearLogisticTrainer

                groups = [str(it.metadata.get("group", "") or it.content_sha) for it in items]
                trainer = LinearLogisticTrainer(
                    learning_rate=handle.config.head.learning_rate,
                    epochs=handle.config.head.epochs,
                    l2=handle.config.head.l2,
                )
                oof_scores, folds_used = compute_oof_scores(
                    vectors, gold_labels, handle.config.labels, groups, trainer
                )
                if oof_scores and folds_used >= 2:
                    source_prefix = "calibrated:oof"
                else:
                    oof_scores = head.predict_scores(vectors)
                    source_prefix = "calibrated"
                from hybrid_classifier.calibration.bands import apply_gray_controls

                calibrator = BandCalibrator()
                tuned: dict[str, OperatingProfile] = {}
                for p_name, prof in profiles.items():
                    band = calibrator.calibrate_band(
                        oof_scores, gold_labels, prof, source_prefix=source_prefix
                    )
                    band, class_bands = apply_gray_controls(
                        oof_scores,
                        gold_labels,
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

            report_progress(stage="publish", progress_pct=90, stage_detail="publishing trained artifact")
            prom = PromotionStore(handle.artifacts, lock=handle.lock, violations=self.violations)
            manifest_extra = {
                "encoder_id": handle.config.encoder.encoder_id,
                "encoder_revision": handle.config.encoder.revision,
                "train_items": len(items),
                "include_top_level_signals": True,
            }
            if promote:
                version = prom.train_publish(
                    head,
                    profiles,
                    manifest_extra=manifest_extra,
                )
                self.reload(name)
            else:
                version = prom.save_candidate(
                    head,
                    profiles,
                    manifest_extra=manifest_extra,
                )
            return version

    def train_estimator(
        self,
        name: str,
        items: Sequence[Item],
        targets: Sequence[float],
    ) -> str:
        from hybrid_classifier.tasks import strategy_for

        handle = self.load(name)
        return strategy_for(handle.config.task).train_targets(self, name, items, targets)

    def predict(
        self,
        name: str,
        items: Sequence[Item],
        *,
        profile: str | None = None,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
        budget_window: str | None = None,
        version: str | None = None,
    ) -> list[Prediction]:
        handle = self.load(name)
        if profiles is not None:
            req_profiles: Sequence[str] | None = tuple(profiles)
        elif profile is not None:
            req_profiles = (profile,)
        else:
            req_profiles = (handle.config.default_profile,)
        ledger_override: SqliteBudgetLedger | None = None
        if budget_window is not None:
            ledger_override = self.budget_ledger(name, window_id=budget_window)
        elif handle.config.judge.budget_window == "cycle":
            # No cycle was named, so every unnamed call shares one stable
            # default cycle window and the cap holds across calls. Named
            # cycles arrive as an explicit budget_window ("cycle:<cycle_id>").
            ledger_override = self.budget_ledger(name, window_id="cycle:default")
        from hybrid_classifier.tasks import strategy_for

        def _score(residual):
            inner = getattr(handle, "_inner", handle)
            if version is not None and isinstance(inner, ClassifierHandle):
                return inner.predict(
                    residual,
                    profiles=req_profiles,
                    allow_judge=allow_judge,
                    judge_all_labels=judge_all_labels,
                    ledger=ledger_override,
                    version=version,
                )
            return strategy_for(handle.config.task).predict(
                handle,
                residual,
                profiles=req_profiles,
                allow_judge=allow_judge,
                judge_all_labels=judge_all_labels,
                ledger=ledger_override,
            )

        precheck = handle.config.precheck
        if not precheck.enabled:
            return _score(items)
        from hybrid_classifier.precheck.engine import apply_precheck

        art_version = version or getattr(handle, "artifact_version", "unversioned")
        profiles = getattr(handle, "profiles", None) or handle.config.profiles
        return apply_precheck(
            precheck,
            items,
            classifier=name,
            labels=handle.config.labels,
            profiles=profiles,
            requested=tuple(req_profiles or (handle.config.default_profile,)),
            artifact_version=art_version,
            score_residual=_score,
            task=handle.config.task,
        )

    def evaluate(
        self,
        name: str,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, EvalMetrics]:
        from hybrid_classifier.tasks import strategy_for

        handle = self.load(name)
        return strategy_for(handle.config.task).evaluate_labels(
            self, name, items, gold_labels, profiles=profiles
        )

    def _evaluate_classifier(
        self,
        name: str,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, EvalMetrics]:
        handle = self.load(name)
        req = tuple(profiles) if profiles is not None else handle.config.active_profiles
        preds = self.predict(name, items, profiles=req, allow_judge=False)
        # shadow-only hc_label_noise_triage observation (on by default; HC_META_SHADOW_LOG=off opts out);
        # read-only, never raises, and never changes the returned metrics.
        try:
            from hybrid_classifier.meta.shadow import observe_label_triage_eval, shadow_enabled

            if shadow_enabled():
                observe_label_triage_eval(name, items, preds, gold_labels, profile=req[0] if req else None)
        except Exception:
            pass
        return {
            p_name: compute_eval_metrics(
                classifier=name,
                profile=p_name,
                labels=handle.config.labels,
                predictions=preds,
                gold_labels=gold_labels,
            )
            for p_name in req
        }

    def evaluate_estimator(
        self,
        name: str,
        items: Sequence[Item],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        from hybrid_classifier.tasks import strategy_for

        handle = self.load(name)
        return strategy_for(handle.config.task).evaluate_targets(
            self, name, items, targets, profiles=profiles
        )
