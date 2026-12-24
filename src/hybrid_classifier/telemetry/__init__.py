"""telemetry primitives: tracing, protocol violations, and run bundle collation."""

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
    "CorruptAuditLineError",
    "ManifestHashMismatchError",
    "ProtocolViolationError",
    "RunEnvelope",
    "StaleBaselineError",
    "TransitionTracer",
    "UnrecordedJudgeCallError",
    "ViolationRegistry",
    "append_audit_jsonl",
    "atomic_write_text",
    "canonical_config_hash",
    "collate_inputs",
    "default_env_id",
    "fsync_directory",
    "is_strict_protocol",
    "read_strict_jsonl",
    "write_run_bundle",
]
