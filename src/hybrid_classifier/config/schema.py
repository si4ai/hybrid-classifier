"""typed configuration schema for multi-classifier TOML configurations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetDefinition
from hybrid_classifier.estimators.policy import (
    BUILTIN_ESTIMATOR_PRESETS,
    BucketSpec,
    EstimatorProfile,
)
from hybrid_classifier.estimators.ridge import ESTIMATOR_HEAD_TYPES
from hybrid_classifier.features.packs import default_signal_pack_registry
from hybrid_classifier.models import (
    EscalationMode,
    GrayFallback,
    OperatingProfile,
    PresetKind,
    ThresholdBand,
)

CLASSIFIER_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")


@dataclass(frozen=True)
class RuntimeConfig:
    artifact_dir: str = "artifacts"
    state_dir: str = "state"
    max_workers: int = 4
    env_id: str = ""


@dataclass(frozen=True)
class EncoderCacheConfig:
    max_batch_size: int = 64
    max_wait_ms: int = 5
    embedding_cache: bool = True


@dataclass(frozen=True)
class EncoderConfig:
    type: str = "hash_projection"
    encoder_id: str = "hash-proj-v1"
    revision: str = "1"
    device: str = "cpu"
    dtype: str = "float32"
    dims: int = 128
    model_name: str = ""
    strategy: str = "projection_finetune"
    base_encoder: str = "hash_projection"
    input_dims: int = 256
    epochs: int = 15
    learning_rate: float = 0.05
    l2: float = 0.001
    margin: float = 0.25
    pairs_per_example: int = 4
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("query", "value")
    batch_size: int = 16
    seed: int = 0
    checkpoint_dir: str = ""
    backend: str = ""
    model_path: str = ""
    onnx_path: str = ""
    quantization: str = "fp32"
    pooling: str = "auto"
    intra_op_num_threads: int = 0


@dataclass(frozen=True)
class FeatureAdapterConfig:
    type: str = "text"
    metadata_fields: tuple[str, ...] = ()
    signal_keys: tuple[str, ...] = ()
    include_text: bool = True
    signal_prefix: str = "sig"


@dataclass(frozen=True)
class CalibrationConfig:
    """post-hoc probability calibration configuration fitted on validation scores."""

    method: str = "none"
    bins: int = 10


@dataclass(frozen=True)
class HeadConfig:
    type: str = "linear_logistic"
    learning_rate: float = 0.2
    epochs: int = 80
    l2: float = 0.01


@dataclass(frozen=True)
class JudgeConfig:
    adapter: str = "noop"
    mode: EscalationMode = "off"
    max_calls_per_run: int = 200
    max_concurrency: int = 4
    queue_dir: str = ""
    command: tuple[str, ...] = ()
    endpoint: str = ""
    model: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    max_tokens_per_window: int | None = None
    max_tokens: int | None = None
    lease_ttl_s: float = 60.0
    timeout_s: float = 30.0
    budget_window: str = "default"
    max_retries: int = 0
    pricing_table_version: str = "none"
    candidate_scope: str = "gray"
    include_local_scores: bool = False
    local_scores_top_k: int | None = None
    # file_queue only: seconds to wait for a verdict file after writing a request.
    # 0.0 keeps async mode non-blocking; a positive value lets a synchronous or batch
    # judge flow settle verdicts within the same predict call.
    poll_timeout_s: float = 0.0


@dataclass(frozen=True)
class PrecheckRuleConfig:
    """one custom deterministic rule in the optional precheck stage."""

    id: str
    kind: str
    label: str | None = None
    pattern: str = ""
    field: str = "text"
    value: str = ""
    limit: int = 0
    ignore_case: bool = False


@dataclass(frozen=True)
class PrecheckConfig:
    """optional deterministic stage that runs before the ML head."""

    enabled: bool = False
    preset: str = ""
    labels: tuple[tuple[str, str], ...] = ()
    rules: tuple[PrecheckRuleConfig, ...] = ()


TASK_KINDS = ("classifier", "estimator")


@dataclass(frozen=True)
class MinerConfig:
    """optional domain miner feeding candidate items into stage 1 curation."""

    type: str = "escalation_log"
    path: str = ""
    limit: int = 200
    only_escalated: bool = True
    require_verdict: bool = True
    high_confidence_fp_threshold: float = 0.70
    high_confidence_fn_threshold: float = 0.30
    boundary_center: float = 0.50
    boundary_margin: float = 0.15
    include_near_boundary: bool = True


@dataclass(frozen=True)
class PromotionGatesConfig:
    """Declarative promotion gates evaluated on single-shot locked test metrics."""

    min_f1_delta: float | None = None
    min_auc_delta: float | None = None
    min_f1: float | None = None
    min_auc: float | None = None
    unseen_f1_floor: float | None = None
    recall_stance_floor: float | None = None
    precision_stance_floor: float | None = None
    min_zero_llm_rate: float | None = None
    max_latency_ms: float | None = None
    max_artifact_bytes: int | None = None

    def has_any(self) -> bool:
        return any(
            v is not None
            for v in (
                self.min_f1_delta,
                self.min_auc_delta,
                self.min_f1,
                self.min_auc,
                self.unseen_f1_floor,
                self.recall_stance_floor,
                self.precision_stance_floor,
                self.min_zero_llm_rate,
                self.max_latency_ms,
                self.max_artifact_bytes,
            )
        )


@dataclass(frozen=True)
class HygieneConfig:
    """Generic configurable pre-flight hygiene and label-leakage checks."""

    forbidden_patterns: tuple[str, ...] = ()
    hook_command: tuple[str, ...] = ()
    check_label_leakage: bool = False
    max_label_leakage_rate: float = 0.0


@dataclass(frozen=True)
class EstimatorModelConfig:
    """estimator strategy selection: ridge (single) or ridge_ensemble (bootstrap)."""

    type: str = "ridge_ensemble"
    l2: float = 1.0
    members: int = 5
    seed: int = 0


@dataclass(frozen=True)
class ClassifierConfig:
    name: str
    labels: tuple[str, ...]
    default_profile: str
    active_profiles: tuple[str, ...]
    profiles: dict[str, OperatingProfile]
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    features: FeatureAdapterConfig = field(default_factory=FeatureAdapterConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    preload: bool = False
    task: str = "classifier"
    target: str = "target"
    estimator: EstimatorModelConfig = field(default_factory=EstimatorModelConfig)
    estimator_profiles: dict[str, EstimatorProfile] = field(default_factory=dict)
    buckets: BucketSpec | None = None
    # cascade only: None infers the delimiter from labels ("/" default, ":" when labels use it).
    cascade_delimiter: str | None = None
    # cascade only: None turns the stage 1 top-2 coarse fallback on for the recall preset only.
    cascade_top2_fallback: bool | None = None
    miners: tuple[MinerConfig, ...] = ()
    precheck: PrecheckConfig = field(default_factory=PrecheckConfig)
    gates: PromotionGatesConfig = field(default_factory=PromotionGatesConfig)
    hygiene: HygieneConfig = field(default_factory=HygieneConfig)
    license: str | None = None

    @property
    def is_estimator(self) -> bool:
        return self.task == "estimator"

    def validate(self) -> None:
        if not CLASSIFIER_NAME_RE.match(self.name):
            raise ValueError(f"Invalid classifier name: {self.name!r}")
        from hybrid_classifier.tasks import default_registry

        registry = default_registry()
        if not registry.has(self.task):
            raise ValueError(
                f"classifier {self.name!r} unsupported task {self.task!r}; "
                f"choose one of {list(registry.names())}"
            )
        registry.get(self.task).validate_config(self)
        from hybrid_classifier.miners import default_miner_registry

        miners = default_miner_registry()
        for miner in self.miners:
            if not miners.has(miner.type):
                raise ValueError(
                    f"classifier {self.name!r} unknown miner type {miner.type!r}; "
                    f"choose one of {list(miners.names())}"
                )
            if not str(miner.path or "").strip():
                raise ValueError(
                    f"classifier {self.name!r} miner {miner.type!r} requires a path"
                )
        if self.precheck.enabled or self.precheck.preset or self.precheck.rules:
            from hybrid_classifier.precheck.engine import validate_precheck

            validate_precheck(
                self.precheck,
                classifier=self.name,
                labels=self.labels,
                task=self.task,
            )
        if self.license is not None and self.license not in ("Apache-2.0", "MIT"):
            raise ValueError(
                f"classifier {self.name!r} unsupported license {self.license!r}; must be 'Apache-2.0' or 'MIT'"
            )
        self._validate_gates_and_hygiene()
        return

    def _validate_gates_and_hygiene(self) -> None:
        g = self.gates
        for fname in ("min_f1", "min_auc", "unseen_f1_floor", "recall_stance_floor", "precision_stance_floor", "min_zero_llm_rate"):
            val = getattr(g, fname)
            if val is not None and not (0.0 <= val <= 1.0):
                raise ValueError(f"classifier {self.name!r} gates.{fname} must be between 0 and 1")
        if g.max_latency_ms is not None and g.max_latency_ms <= 0.0:
            raise ValueError(f"classifier {self.name!r} gates.max_latency_ms must be positive")
        if g.max_artifact_bytes is not None and g.max_artifact_bytes <= 0:
            raise ValueError(f"classifier {self.name!r} gates.max_artifact_bytes must be positive")
        h = self.hygiene
        if not (0.0 <= h.max_label_leakage_rate <= 1.0):
            raise ValueError(f"classifier {self.name!r} hygiene.max_label_leakage_rate must be between 0 and 1")
        for pat in h.forbidden_patterns:
            try:
                re.compile(pat)
            except re.error as exc:
                raise ValueError(f"classifier {self.name!r} hygiene.forbidden_patterns invalid regex {pat!r}: {exc}") from exc

    def _validate_classifier(self) -> None:
        if not self.labels:
            raise ValueError(f"Classifier {self.name!r} must declare at least one label")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"Classifier {self.name!r} contains duplicate labels")
        if not self.profiles:
            raise ValueError(f"Classifier {self.name!r} must define at least one profile")
        if self.default_profile not in self.profiles:
            raise ValueError(
                f"Classifier {self.name!r} default_profile {self.default_profile!r} not in profiles"
            )
        for profile_name in self.active_profiles:
            if profile_name not in self.profiles:
                raise ValueError(
                    f"Classifier {self.name!r} active_profile {profile_name!r} not in profiles"
                )
        if self.encoder.dims <= 0:
            raise ValueError(f"Classifier {self.name!r} encoder.dims must be positive")
        if self.features.type not in {"text", "dict_signals"} and not default_signal_pack_registry().has(self.features.type):
            raise ValueError(
                f"Classifier {self.name!r} unsupported features.type: {self.features.type!r}"
            )
        from hybrid_classifier.calibration.strategies import CALIBRATION_METHODS

        if self.calibration.method not in CALIBRATION_METHODS:
            raise ValueError(
                f"classifier {self.name!r} unknown calibration.method {self.calibration.method!r}; "
                f"choose one of {list(CALIBRATION_METHODS)}"
            )
        if self.calibration.bins < 2:
            raise ValueError(f"classifier {self.name!r} calibration.bins must be >= 2")
        if self.judge.max_calls_per_run < 0:
            raise ValueError(f"Classifier {self.name!r} judge.max_calls_per_run must be >= 0")
        if self.judge.lease_ttl_s <= 0:
            raise ValueError(f"Classifier {self.name!r} judge.lease_ttl_s must be positive")
        if self.judge.timeout_s <= 0:
            raise ValueError(f"Classifier {self.name!r} judge.timeout_s must be positive")
        if self.judge.max_retries < 0:
            raise ValueError(f"Classifier {self.name!r} judge.max_retries must be >= 0")
        if self.judge.poll_timeout_s < 0:
            raise ValueError(f"Classifier {self.name!r} judge.poll_timeout_s must be >= 0")
        if self.judge.candidate_scope not in ("gray", "all"):
            raise ValueError(
                f"Classifier {self.name!r} judge.candidate_scope must be 'gray' or 'all'"
            )
        if self.judge.local_scores_top_k is not None and self.judge.local_scores_top_k <= 0:
            raise ValueError(
                f"Classifier {self.name!r} judge.local_scores_top_k must be positive"
            )
        if self.judge.max_tokens_per_window is not None:
            if self.judge.max_tokens_per_window < 0:
                raise ValueError(
                    f"Classifier {self.name!r} judge.max_tokens_per_window must be >= 0"
                )
            if self.judge.max_tokens is None or self.judge.max_tokens <= 0:
                raise ValueError(
                    f"Classifier {self.name!r} sets judge.max_tokens_per_window without an "
                    "explicit positive judge.max_tokens provider bound"
                )

    def _validate_estimator(self) -> None:
        if not self.target:
            raise ValueError(f"estimator {self.name!r} target must be non-empty")
        if self.estimator.type not in ESTIMATOR_HEAD_TYPES:
            raise ValueError(
                f"estimator {self.name!r} unsupported estimator.type {self.estimator.type!r}; "
                f"choose one of {list(ESTIMATOR_HEAD_TYPES)}"
            )
        if self.estimator.l2 < 0.0:
            raise ValueError(f"estimator {self.name!r} estimator.l2 must be >= 0")
        if self.estimator.members <= 0:
            raise ValueError(f"estimator {self.name!r} estimator.members must be positive")
        if not self.estimator_profiles:
            raise ValueError(f"estimator {self.name!r} must define at least one profile")
        if self.default_profile not in self.estimator_profiles:
            raise ValueError(
                f"estimator {self.name!r} default_profile {self.default_profile!r} not in profiles"
            )
        for profile_name in self.active_profiles:
            if profile_name not in self.estimator_profiles:
                raise ValueError(
                    f"estimator {self.name!r} active_profile {profile_name!r} not in profiles"
                )
        if self.encoder.dims <= 0:
            raise ValueError(f"estimator {self.name!r} encoder.dims must be positive")
        if self.features.type not in {"text", "dict_signals"} and not default_signal_pack_registry().has(self.features.type):
            raise ValueError(
                f"estimator {self.name!r} unsupported features.type: {self.features.type!r}"
            )
        if self.judge.max_calls_per_run < 0:
            raise ValueError(f"estimator {self.name!r} judge.max_calls_per_run must be >= 0")


@dataclass(frozen=True)
class CatalogConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    encoder_cache: EncoderCacheConfig = field(default_factory=EncoderCacheConfig)
    presets: dict[PresetKind, PresetDefinition] = field(
        default_factory=lambda: dict(BUILTIN_PRESETS)
    )
    classifiers: dict[str, ClassifierConfig] = field(default_factory=dict)

    def validate(self) -> None:
        if self.runtime.max_workers <= 0:
            raise ValueError("runtime.max_workers must be positive")
        if self.encoder_cache.max_batch_size <= 0:
            raise ValueError("encoder_cache.max_batch_size must be positive")
        for clf in self.classifiers.values():
            clf.validate()

    def to_canonical_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_profile(
    name: str,
    raw: dict[str, Any],
    presets: dict[PresetKind, PresetDefinition],
) -> OperatingProfile:
    preset_name = raw.get("preset", "balanced")
    if preset_name not in presets:
        raise ValueError(f"Unknown preset {preset_name!r} for profile {name!r}")
    preset = presets[preset_name]
    low = float(raw.get("low", preset.default_band.low))
    high = float(raw.get("high", preset.default_band.high))
    source = "config" if ("low" in raw or "high" in raw) else "preset"
    default_band = ThresholdBand(low=low, high=high, source=source)

    class_bands: dict[str, ThresholdBand] = {}
    for label, override in raw.get("classes", {}).items():
        c_low = float(override.get("low", low))
        c_high = float(override.get("high", high))
        class_bands[label] = ThresholdBand(low=c_low, high=c_high, source="config_class")

    gray_fallback: GrayFallback = raw.get("gray_fallback", preset.gray_fallback)
    if gray_fallback not in ("accept", "reject", "undecided"):
        raise ValueError(f"Invalid gray_fallback {gray_fallback!r} for profile {name!r}")

    min_support = raw.get("min_support_for_band", preset.min_support_for_band)
    if min_support is not None:
        min_support = int(min_support)
        if min_support < 0:
            raise ValueError(
                f"min_support_for_band for profile {name!r} must be >= 0"
            )
    max_gray = raw.get("max_gray_rate", preset.max_gray_rate)
    if max_gray is not None:
        max_gray = float(max_gray)
        if not (0.0 <= max_gray <= 1.0):
            raise ValueError(
                f"max_gray_rate for profile {name!r} must be between 0 and 1"
            )

    source_field = raw.get("source_field")
    if source_field is not None:
        source_field = str(source_field).strip() or None

    source_bands: dict[str, ThresholdBand] = {}
    raw_sources = raw.get("sources", {})
    if raw_sources and not isinstance(raw_sources, dict):
        raise ValueError(f"sources for profile {name!r} must be a TOML table")
    for src_name, override in raw_sources.items():
        if not isinstance(override, dict):
            raise ValueError(
                f"sources.{src_name} for profile {name!r} must be a table with low/high"
            )
        s_low = float(override.get("low", low))
        s_high = float(override.get("high", high))
        s_src = str(override.get("source", "config_source"))
        source_bands[str(src_name)] = ThresholdBand(low=s_low, high=s_high, source=s_src)

    source_oof_min_pos = int(raw.get("source_oof_fallback_min_positives", 10))
    if source_oof_min_pos < 0:
        raise ValueError(
            f"source_oof_fallback_min_positives for profile {name!r} must be >= 0"
        )

    source_oof_pct = raw.get("source_oof_percentile")
    if source_oof_pct is not None:
        source_oof_pct = float(source_oof_pct)
        if not (0.0 < source_oof_pct < 1.0):
            raise ValueError(
                f"source_oof_percentile for profile {name!r} must be between 0 and 1 (exclusive)"
            )

    tail_block_max = raw.get("tail_block_max_score")
    if tail_block_max is not None:
        tail_block_max = float(tail_block_max)
        if not (0.0 <= tail_block_max <= 1.0):
            raise ValueError(
                f"tail_block_max_score for profile {name!r} must be between 0 and 1"
            )

    return OperatingProfile(
        name=name,
        preset=preset_name,
        default_band=default_band,
        class_bands=class_bands,
        gray_fallback=gray_fallback,
        preferred_error=raw.get("preferred_error", preset.preferred_error),
        rationale=raw.get("rationale", preset.rationale),
        min_support_for_band=min_support,
        max_gray_rate=max_gray,
        source_field=source_field,
        source_bands=source_bands,
        source_oof_fallback_min_positives=source_oof_min_pos,
        source_oof_percentile=source_oof_pct,
        tail_block_max_score=tail_block_max,
    )
