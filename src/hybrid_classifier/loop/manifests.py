"""two-loop wave and shard manifests with unified lineage.

WaveManifest and ShardManifest are the per-wave mechanical record written by hc.
The cross-wave operational ledger stays a thin rollup that points at
wave_manifest_path instead of duplicating per-shard state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tempfile
from typing import Any, ClassVar, Literal, Mapping

MANIFEST_SCHEMA_VERSION = "two-loop-manifest/1"

ShardVerdict = Literal[
    "completed",
    "failed",
    "quarantined",
    "shadow_only",
    "paused_for_debug",
]
SHARD_VERDICTS: tuple[str, ...] = (
    "completed",
    "failed",
    "quarantined",
    "shadow_only",
    "paused_for_debug",
)

ProducerLoop = Literal[
    "binary",
    "multiclass",
    "estimator",
    "ranker",
    "pairwise",
    "wave_coordinator",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_posix_rel_path(rel_path: str) -> str:
    """return rel_path when it is a normalized POSIX relative path, else raise."""

    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError("rel_path must be a non-empty string")
    if "\\" in rel_path:
        raise ValueError(f"rel_path must use '/' separators: {rel_path!r}")
    if rel_path.startswith("/") or _DRIVE_RE.match(rel_path):
        raise ValueError(f"rel_path must be relative, not absolute or a drive path: {rel_path!r}")
    if PurePosixPath(rel_path).is_absolute() or PureWindowsPath(rel_path).is_absolute():
        raise ValueError(f"rel_path must be relative: {rel_path!r}")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"rel_path must be normalized without '.', '..' or empty parts: {rel_path!r}")
    return rel_path


def validate_finite(value: Any, name: str) -> float:
    """return value as float when it is a finite number, else raise."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def sha256_file(path: str | Path) -> tuple[str, int]:
    """return (sha256 hex digest, size in bytes) of a file."""

    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class LineageEnvelope:
    """join key shared by every wave and shard record."""

    run_id: str
    artifact_version: str | None
    schema_version: str
    producer_loop: str
    wave_id: str
    parent_run_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("run_id", "schema_version", "producer_loop", "wave_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"lineage {name} must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "artifact_version": self.artifact_version,
            "schema_version": self.schema_version,
            "producer_loop": self.producer_loop,
            "wave_id": self.wave_id,
            "parent_run_id": self.parent_run_id,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LineageEnvelope":
        return cls(
            run_id=str(raw["run_id"]),
            artifact_version=(
                None if raw.get("artifact_version") is None else str(raw["artifact_version"])
            ),
            schema_version=str(raw["schema_version"]),
            producer_loop=str(raw["producer_loop"]),
            wave_id=str(raw["wave_id"]),
            parent_run_id=None if raw.get("parent_run_id") is None else str(raw["parent_run_id"]),
        )

    def join_key(self) -> tuple[str, str | None, str, str]:
        return (self.run_id, self.artifact_version, self.schema_version, self.producer_loop)


@dataclass(frozen=True)
class ArtifactFileRef:
    """content-addressed reference to a file by POSIX relative path."""

    rel_path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        validate_posix_rel_path(self.rel_path)
        if not isinstance(self.sha256, str) or not _SHA256_RE.match(self.sha256):
            raise ValueError(f"sha256 must be 64 lowercase hex chars: {self.sha256!r}")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise ValueError("size_bytes must be an int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be >= 0")

    @classmethod
    def from_file(cls, path: str | Path, *, root: str | Path) -> "ArtifactFileRef":
        """build a ref for path relative to root."""

        rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        digest, size = sha256_file(path)
        return cls(rel_path=rel, sha256=digest, size_bytes=size)

    def to_dict(self) -> dict[str, Any]:
        return {"rel_path": self.rel_path, "sha256": self.sha256, "size_bytes": self.size_bytes}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArtifactFileRef":
        return cls(
            rel_path=str(raw["rel_path"]),
            sha256=str(raw["sha256"]),
            size_bytes=int(raw["size_bytes"]),
        )


def _optional_ref(raw: Any) -> ArtifactFileRef | None:
    return None if raw is None else ArtifactFileRef.from_dict(raw)


@dataclass(frozen=True)
class ProbabilityArtifactSet:
    """standardized shard probability/score files for oof, val, and test splits."""

    oof: ArtifactFileRef | None = None
    val: ArtifactFileRef | None = None
    test: ArtifactFileRef | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "oof": None if self.oof is None else self.oof.to_dict(),
            "val": None if self.val is None else self.val.to_dict(),
            "test": None if self.test is None else self.test.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ProbabilityArtifactSet":
        return cls(oof=_optional_ref(raw.get("oof")), val=_optional_ref(raw.get("val")), test=_optional_ref(raw.get("test")))


@dataclass
class ShardManifest:
    """record emitted by one inner-loop shard; inner shards never self-promote in a wave."""

    wave_id: str
    shard_id: str
    classifier: str
    task_type: str
    status: ShardVerdict
    lineage: LineageEnvelope
    n_samples: int = 0
    label_coverage: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    lease_id: str | None = None
    env_id: str | None = None
    host_class: str | None = None
    group_col: str | None = None
    cv_strategy: str | None = None
    prob_files: ProbabilityArtifactSet | None = None
    artifact_refs: list[ArtifactFileRef] = field(default_factory=list)
    error: str | None = None
    schema_version: str = MANIFEST_SCHEMA_VERSION
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.status not in SHARD_VERDICTS:
            raise ValueError(f"unknown shard status {self.status!r}; expected one of {SHARD_VERDICTS}")
        for name in ("wave_id", "shard_id", "classifier", "task_type", "schema_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"shard {name} must be a non-empty string")
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int) or self.n_samples < 0:
            raise ValueError("n_samples must be an int >= 0")
        coverage = validate_finite(self.label_coverage, "label_coverage")
        if not 0.0 <= coverage <= 1.0:
            raise ValueError("label_coverage must be within [0, 1]")
        if not isinstance(self.metrics, dict):
            raise ValueError("metrics must be a dict")
        for key, value in self.metrics.items():
            validate_finite(value, f"metrics[{key!r}]")
        if self.lineage.wave_id != self.wave_id:
            raise ValueError("lineage wave_id must match shard wave_id")
        if self.prob_files is not None and not isinstance(self.prob_files, ProbabilityArtifactSet):
            raise ValueError("prob_files must be a ProbabilityArtifactSet or None")
        for ref in self.artifact_refs:
            if not isinstance(ref, ArtifactFileRef):
                raise ValueError("artifact_refs must contain ArtifactFileRef entries")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "wave_id": self.wave_id,
            "shard_id": self.shard_id,
            "classifier": self.classifier,
            "task_type": self.task_type,
            "status": self.status,
            "n_samples": self.n_samples,
            "label_coverage": float(self.label_coverage),
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "lease_id": self.lease_id,
            "env_id": self.env_id,
            "host_class": self.host_class,
            "group_col": self.group_col,
            "cv_strategy": self.cv_strategy,
            "lineage": self.lineage.to_dict(),
            "prob_files": None if self.prob_files is None else self.prob_files.to_dict(),
            "artifact_refs": [ref.to_dict() for ref in self.artifact_refs],
            "error": self.error,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ShardManifest":
        probs = raw.get("prob_files")
        return cls(
            schema_version=str(raw.get("schema_version", MANIFEST_SCHEMA_VERSION)),
            wave_id=str(raw["wave_id"]),
            shard_id=str(raw["shard_id"]),
            classifier=str(raw["classifier"]),
            task_type=str(raw["task_type"]),
            status=raw["status"],
            n_samples=int(raw.get("n_samples", 0)),
            label_coverage=raw.get("label_coverage", 0.0),
            metrics=dict(raw.get("metrics", {})),
            lease_id=raw.get("lease_id"),
            env_id=raw.get("env_id"),
            host_class=raw.get("host_class"),
            group_col=raw.get("group_col"),
            cv_strategy=raw.get("cv_strategy"),
            lineage=LineageEnvelope.from_dict(raw["lineage"]),
            prob_files=None if probs is None else ProbabilityArtifactSet.from_dict(probs),
            artifact_refs=[ArtifactFileRef.from_dict(r) for r in raw.get("artifact_refs", [])],
            error=raw.get("error"),
            created_at=str(raw.get("created_at", "")),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        _atomic_write_json(target, self.to_dict())
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ShardManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class WaveManifest:
    """outer-loop record for one wave; n_shards=1 is the standard single-shard path."""

    wave_id: str
    classifier: str
    task_type: str
    n_shards: int
    expected_shard_ids: tuple[str, ...]
    lineage: LineageEnvelope
    quorum_min_shards: int | None = None
    strict_quorum: bool = True
    frozen_val_ref: ArtifactFileRef | None = None
    frozen_test_ref: ArtifactFileRef | None = None
    shadow_only: bool = False
    group_col: str | None = None
    cv_strategy: str | None = None
    shards: dict[str, ShardManifest] = field(default_factory=dict)
    schema_version: str = MANIFEST_SCHEMA_VERSION
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        self.expected_shard_ids = tuple(self.expected_shard_ids)
        if self.quorum_min_shards is None:
            self.quorum_min_shards = len(self.expected_shard_ids)
        self.validate()

    def validate(self) -> None:
        if isinstance(self.n_shards, bool) or not isinstance(self.n_shards, int) or self.n_shards < 1:
            raise ValueError("n_shards must be an int >= 1")
        if len(self.expected_shard_ids) != self.n_shards:
            raise ValueError("expected_shard_ids must list exactly n_shards ids")
        if len(set(self.expected_shard_ids)) != self.n_shards:
            raise ValueError("expected_shard_ids must be unique")
        q = self.quorum_min_shards
        if isinstance(q, bool) or not isinstance(q, int) or not 1 <= q <= self.n_shards:
            raise ValueError("quorum_min_shards must be within [1, n_shards]")
        for shard_id, shard in self.shards.items():
            if shard_id != shard.shard_id:
                raise ValueError(f"shard key {shard_id!r} does not match shard_id {shard.shard_id!r}")
            if shard_id not in self.expected_shard_ids:
                raise ValueError(f"unexpected shard {shard_id!r}")
            if shard.wave_id != self.wave_id:
                raise ValueError("shard wave_id must match wave wave_id")

    def missing_shard_ids(self) -> tuple[str, ...]:
        """expected shards with no manifest; a missing shard is never 'zero errors'."""

        return tuple(s for s in self.expected_shard_ids if s not in self.shards)

    def record_shard(self, shard: ShardManifest) -> None:
        self.shards[shard.shard_id] = shard
        self.updated_at = utc_now_iso()
        self.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "wave_id": self.wave_id,
            "classifier": self.classifier,
            "task_type": self.task_type,
            "n_shards": self.n_shards,
            "expected_shard_ids": list(self.expected_shard_ids),
            "quorum_min_shards": self.quorum_min_shards,
            "strict_quorum": self.strict_quorum,
            "frozen_val_ref": None if self.frozen_val_ref is None else self.frozen_val_ref.to_dict(),
            "frozen_test_ref": None if self.frozen_test_ref is None else self.frozen_test_ref.to_dict(),
            "shadow_only": self.shadow_only,
            "group_col": self.group_col,
            "cv_strategy": self.cv_strategy,
            "lineage": self.lineage.to_dict(),
            "shards": {k: v.to_dict() for k, v in self.shards.items()},
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WaveManifest":
        return cls(
            schema_version=str(raw.get("schema_version", MANIFEST_SCHEMA_VERSION)),
            wave_id=str(raw["wave_id"]),
            classifier=str(raw["classifier"]),
            task_type=str(raw["task_type"]),
            n_shards=int(raw["n_shards"]),
            expected_shard_ids=tuple(raw["expected_shard_ids"]),
            quorum_min_shards=raw.get("quorum_min_shards"),
            strict_quorum=bool(raw.get("strict_quorum", True)),
            frozen_val_ref=_optional_ref(raw.get("frozen_val_ref")),
            frozen_test_ref=_optional_ref(raw.get("frozen_test_ref")),
            shadow_only=bool(raw.get("shadow_only", False)),
            group_col=raw.get("group_col"),
            cv_strategy=raw.get("cv_strategy"),
            lineage=LineageEnvelope.from_dict(raw["lineage"]),
            shards={k: ShardManifest.from_dict(v) for k, v in raw.get("shards", {}).items()},
            created_at=str(raw.get("created_at", "")),
            updated_at=str(raw.get("updated_at", "")),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        _atomic_write_json(target, self.to_dict())
        return target

    @classmethod
    def load(cls, path: str | Path) -> "WaveManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def thin_ledger_entry(
    wave_manifest_path: str | Path,
    *,
    ledger_root: str | Path | None = None,
) -> dict[str, Any]:
    """thin cross-wave ledger rollup pointing at wave_manifest_path.

    Per-shard state stays in the wave manifest. When ledger_root is given the
    stored path is POSIX-relative to it so entries survive Linux/Windows sync.
    """

    path = Path(wave_manifest_path)
    wave = WaveManifest.load(path)
    if ledger_root is not None:
        stored = path.resolve().relative_to(Path(ledger_root).resolve()).as_posix()
    else:
        stored = path.as_posix()
    counts: dict[str, int] = {verdict: 0 for verdict in SHARD_VERDICTS}
    for shard in wave.shards.values():
        counts[shard.status] += 1
    return {
        "schema": "hc-loops-ledger/1",
        "wave_id": wave.wave_id,
        "classifier": wave.classifier,
        "loop": wave.task_type,
        "n_shards": wave.n_shards,
        "shadow_only": wave.shadow_only,
        "wave_manifest_path": stored,
        "recorded_shards": len(wave.shards),
        "missing_shards": len(wave.missing_shard_ids()),
        "status_counts": counts,
        "lineage": wave.lineage.to_dict(),
        "updated_at": wave.updated_at,
    }


def _numeric_metrics(source: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(source, Mapping):
        return out
    for key, value in source.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            out[str(key)] = float(value)
    return out


def producer_loop_for_result(result: Any) -> str:
    """map a loop result type to its producer_loop name."""

    name = type(result).__name__
    mapping = {
        "EstimatorLoopResult": "estimator",
        "MulticlassLoopResult": "multiclass",
        "RankerLoopResult": "ranker",
    }
    if name in mapping:
        return mapping[name]
    task = getattr(result, "task", None)
    if isinstance(task, str) and task:
        return task
    return "binary"


def lineage_for_result(
    result: Any,
    *,
    wave_id: str,
    producer_loop: str | None = None,
    parent_run_id: str | None = None,
    schema_version: str = MANIFEST_SCHEMA_VERSION,
) -> LineageEnvelope:
    """build the lineage envelope for a loop result."""

    version = getattr(result, "candidate_version", None) or getattr(result, "current_version", None)
    return LineageEnvelope(
        run_id=str(getattr(result, "run_id")),
        artifact_version=None if version is None else str(version),
        schema_version=schema_version,
        producer_loop=producer_loop or producer_loop_for_result(result),
        wave_id=wave_id,
        parent_run_id=parent_run_id,
    )


def build_shard_manifest_from_loop_result(
    result: Any,
    *,
    wave_id: str,
    shard_id: str,
    task_type: str | None = None,
    producer_loop: str | None = None,
    parent_run_id: str | None = None,
    status: ShardVerdict | None = None,
    lease_id: str | None = None,
    env_id: str | None = None,
    host_class: str | None = None,
    group_col: str | None = None,
    cv_strategy: str | None = None,
    prob_files: ProbabilityArtifactSet | None = None,
    artifact_refs: list[ArtifactFileRef] | None = None,
    shadow_only: bool = False,
    paused_for_debug: bool = False,
    error: str | None = None,
) -> ShardManifest:
    """adapt any of the five task loop results into a ShardManifest."""

    producer = producer_loop or producer_loop_for_result(result)
    lineage = lineage_for_result(
        result, wave_id=wave_id, producer_loop=producer, parent_run_id=parent_run_id
    )
    split = getattr(result, "split", None) or {}
    n_samples = 0
    labeled = 0
    if isinstance(split, Mapping):
        for key in ("train_items", "heldout_items", "val_items"):
            value = split.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                n_samples += max(0, value)
        labeled = n_samples - int(split.get("unlabeled_items", 0) or 0)
    coverage = 0.0 if n_samples == 0 else max(0.0, min(1.0, labeled / n_samples))

    metrics = _numeric_metrics(getattr(result, "candidate_eval", None))
    if not metrics:
        metrics = _numeric_metrics(getattr(result, "heldout_eval", None))

    if status is None:
        if error is not None:
            verdict: str = "failed"
        elif shadow_only:
            verdict = "shadow_only"
        elif paused_for_debug:
            verdict = "paused_for_debug"
        else:
            verdict = "completed"
    else:
        verdict = status

    return ShardManifest(
        wave_id=wave_id,
        shard_id=shard_id,
        classifier=str(getattr(result, "classifier")),
        task_type=task_type or producer,
        status=verdict,  # type: ignore[arg-type]
        lineage=lineage,
        n_samples=n_samples,
        label_coverage=coverage,
        metrics=metrics,
        lease_id=lease_id,
        env_id=env_id,
        host_class=host_class,
        group_col=group_col,
        cv_strategy=cv_strategy,
        prob_files=prob_files,
        artifact_refs=list(artifact_refs or []),
        error=error,
    )


class ShardManifestEmitter:
    """mixin giving loop results lineage() and to_shard_manifest()."""

    producer_loop: str = "binary"

    def lineage(
        self,
        *,
        wave_id: str,
        producer_loop: str | None = None,
        parent_run_id: str | None = None,
    ) -> LineageEnvelope:
        return lineage_for_result(
            self,
            wave_id=wave_id,
            producer_loop=producer_loop or type(self).producer_loop,
            parent_run_id=parent_run_id,
        )

    def to_shard_manifest(
        self,
        *,
        wave_id: str,
        shard_id: str = "shard-000",
        producer_loop: str | None = None,
        **kwargs: Any,
    ) -> ShardManifest:
        producer = producer_loop or type(self).producer_loop
        kwargs.setdefault("task_type", producer)
        return build_shard_manifest_from_loop_result(
            self,
            wave_id=wave_id,
            shard_id=shard_id,
            producer_loop=producer,
            **kwargs,
        )
