"""ClassifierCatalog managing multiple isolated named classifiers over a shared EncoderCache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Sequence

from hybrid_classifier.calibration.bands import BandCalibrator
from hybrid_classifier.config.schema import CatalogConfig, ClassifierConfig, EncoderConfig, JudgeConfig
from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.encoders.sentence_transformer import SentenceTransformerEncoder
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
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
    if cfg.type == "sentence_transformer":
        return SentenceTransformerEncoder(
            cfg.model_name or cfg.encoder_id,
            encoder_id=cfg.encoder_id,
            revision=cfg.revision,
            device=cfg.device,
            dtype=cfg.dtype,
            dims=cfg.dims,
        )
    raise ValueError(f"Unsupported encoder type: {cfg.type!r}")


def _build_judge(cfg: JudgeConfig) -> JudgeAdapter:
    if cfg.adapter == "noop":
        return NoopJudge()
    if cfg.adapter == "file_queue":
        return FileQueueJudge(cfg.queue_dir or "state/judge_queue")
    if cfg.adapter == "cli_stdio":
        return CliStdioJudge(cfg.command)
    if cfg.adapter == "openai_compatible":
        return OpenAICompatibleJudge(
            cfg.endpoint,
            cfg.model,
            api_key_env=cfg.api_key_env,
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


class ClassifierHandle:
    """Isolated runtime state for one named classifier."""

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
        head: HeadStrategy,
        profiles: dict[str, OperatingProfile],
        artifact_version: str,
    ) -> None:
        self.config = config
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.artifacts = artifacts
        self.lock = lock
        self.judge = judge
        self.budget = budget
        self.head = head
        self.profiles = profiles
        self.artifact_version = artifact_version
        self._scorer = SinglePassScorer(
            classifier=config.name,
            encoder_key=encoder_key,
            encoder_cache=encoder_cache,
            head=head,
            profiles=profiles,
            default_profile=config.default_profile,
            judge=judge,
            budget=budget,
            escalation_mode=config.judge.mode,
            artifact_version=artifact_version,
        )

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[Prediction]:
        return self._scorer.score_items(items, profiles=profiles, allow_judge=allow_judge)


class ClassifierCatalog:
    """Creates, loads, lists, reloads, and unloads isolated named classifiers."""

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

    def set_judge(self, name: str, judge: JudgeAdapter) -> None:
        with self._lock:
            self._judges_override[name] = judge
            if name in self._loaded:
                handle = self._loaded[name]
                handle.judge = judge
                handle._scorer.judge = judge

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
                out.append(
                    ClassifierInfo(
                        name=name,
                        labels=spec.labels,
                        default_profile=spec.default_profile,
                        active_profiles=spec.active_profiles,
                        loaded=handle is not None,
                        artifact_version=(
                            handle.artifact_version if handle is not None else store.current_version()
                        ),
                    )
                )
            return out

    def load(self, name: str) -> ClassifierHandle:
        with self._lock:
            if name in self._loaded:
                return self._loaded[name]
            if name not in self._specs:
                raise KeyError(f"Unknown classifier {name!r}")
            spec = self._specs[name]
            enc_key = _make_encoder_key(spec.encoder)
            self.encoder_cache.acquire(enc_key, lambda: _build_encoder(spec.encoder))

            store = ArtifactStore(self.config.runtime.artifact_dir, name)
            lock = ClassifierLock(self.config.runtime.state_dir, name)
            judge = self._judges_override.get(name) or _build_judge(spec.judge)
            budget = JudgeBudget(
                max_calls_per_run=spec.judge.max_calls_per_run,
                max_concurrency=spec.judge.max_concurrency,
            )

            if store.current_version() is not None:
                version, head, profiles = store.load_current()
            else:
                head = LinearLogisticHead(
                    learning_rate=spec.head.learning_rate,
                    epochs=spec.head.epochs,
                    l2=spec.head.l2,
                )
                profiles = dict(spec.profiles)
                version = "unfitted"

            handle = ClassifierHandle(
                config=spec,
                encoder_key=enc_key,
                encoder_cache=self.encoder_cache,
                artifacts=store,
                lock=lock,
                judge=judge,
                budget=budget,
                head=head,
                profiles=profiles,
                artifact_version=version,
            )
            self._loaded[name] = handle
            return handle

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
        handle = self.load(name)
        with handle.lock.acquire():
            vectors = self.encoder_cache.encode_items(handle.encoder_key, items)
            head = LinearLogisticHead(
                learning_rate=handle.config.head.learning_rate,
                epochs=handle.config.head.epochs,
                l2=handle.config.head.l2,
            )
            head.fit(vectors, gold_labels, handle.config.labels)

            profiles = dict(handle.config.profiles)
            if calibrate_bands:
                oof_scores = head.predict_scores(vectors)
                calibrator = BandCalibrator()
                tuned: dict[str, OperatingProfile] = {}
                for p_name, prof in profiles.items():
                    band = calibrator.calibrate_band(oof_scores, gold_labels, prof)
                    tuned[p_name] = OperatingProfile(
                        name=prof.name,
                        preset=prof.preset,
                        default_band=band,
                        class_bands=dict(prof.class_bands),
                        gray_fallback=prof.gray_fallback,
                        preferred_error=prof.preferred_error,
                        rationale=prof.rationale,
                    )
                profiles = tuned

            version = handle.artifacts.save_and_promote(
                head,
                profiles,
                manifest_extra={
                    "encoder_id": handle.config.encoder.encoder_id,
                    "encoder_revision": handle.config.encoder.revision,
                    "train_items": len(items),
                },
            )
            self.reload(name)
            return version

    def predict(
        self,
        name: str,
        items: Sequence[Item],
        *,
        profile: str | None = None,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[Prediction]:
        handle = self.load(name)
        if profiles is not None:
            req_profiles: Sequence[str] | None = tuple(profiles)
        elif profile is not None:
            req_profiles = (profile,)
        else:
            req_profiles = (handle.config.default_profile,)
        return handle.predict(items, profiles=req_profiles, allow_judge=allow_judge)

    def evaluate(
        self,
        name: str,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, EvalMetrics]:
        handle = self.load(name)
        req = tuple(profiles) if profiles is not None else handle.config.active_profiles
        preds = handle.predict(items, profiles=req, allow_judge=False)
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
