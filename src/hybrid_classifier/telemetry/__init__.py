"""telemetry primitives: tracing, protocol violations, run bundle collation, and deterministic evaluation."""

from hybrid_classifier.telemetry.bundles import (
    SCHEMA_VERSION,
    CorruptAuditLineError,
    RunEnvelope,
    append_audit_jsonl,
    atomic_write_text,
    canonical_config_hash,
    collate_inputs,
    default_env_id,
    fsync_directory,
    read_strict_jsonl,
    write_run_bundle,
)
from hybrid_classifier.telemetry.evaluator import (
    BaselineEnvelope,
    TelemetryAlert,
    TelemetryEvaluation,
    TelemetryThresholds,
    evaluate_telemetry,
    evaluate_telemetry_file,
    parse_baseline_routing,
)
from hybrid_classifier.telemetry.schema import (
    TELEMETRY_SCHEMA_VERSION,
    VALID_BANDS,
    TelemetryRecord,
    TelemetryValidationError,
    parse_telemetry_jsonl,
    parse_telemetry_lines,
)
from hybrid_classifier.telemetry.shadow_triage import (
    SHADOW_FEATURE_ORDER,
    ShadowTelemetryTriager,
    ShadowTriageResult,
)
from hybrid_classifier.telemetry.trace import TransitionTracer
from hybrid_classifier.telemetry.violations import (
    ManifestHashMismatchError,
    ProtocolViolationError,
    StaleBaselineError,
    UnrecordedJudgeCallError,
    ViolationRegistry,
    is_strict_protocol,
)

__all__ = [
    "SCHEMA_VERSION",
    "SHADOW_FEATURE_ORDER",
    "TELEMETRY_SCHEMA_VERSION",
    "VALID_BANDS",
    "BaselineEnvelope",
    "CorruptAuditLineError",
    "ManifestHashMismatchError",
    "ProtocolViolationError",
    "RunEnvelope",
    "ShadowTelemetryTriager",
    "ShadowTriageResult",
    "StaleBaselineError",
    "TelemetryAlert",
    "TelemetryEvaluation",
    "TelemetryRecord",
    "TelemetryThresholds",
    "TelemetryValidationError",
    "TransitionTracer",
    "UnrecordedJudgeCallError",
    "ViolationRegistry",
    "append_audit_jsonl",
    "atomic_write_text",
    "canonical_config_hash",
    "collate_inputs",
    "default_env_id",
    "evaluate_telemetry",
    "evaluate_telemetry_file",
    "fsync_directory",
    "is_strict_protocol",
    "parse_baseline_routing",
    "parse_telemetry_jsonl",
    "parse_telemetry_lines",
    "read_strict_jsonl",
    "write_run_bundle",
]
