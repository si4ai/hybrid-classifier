"""signed standalone bundle manifest contract: schema, canonical bytes, atomic staging."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
from typing import Any, Iterable, Literal, Mapping
import uuid

BUNDLE_SCHEMA_VERSION = "hc.bundle.v1"
MANIFEST_FILENAME = "manifest.json"
ALLOWED_TARGETS = ("cpu", "gpu", "dual")
DEFAULT_ALLOWED_ARTIFACT_TYPES = ("onnx_classifier", "blend_onnx")


class BundleError(ValueError):
    """base error for bundle contract violations."""


class ManifestError(BundleError):
    """manifest is malformed or violates the bundle contract."""


class NonFiniteFloatError(BundleError):
    """a NaN or infinite float was found where only finite numbers are allowed."""


class BundlePathError(BundleError):
    """a bundle-relative path is unsafe or escapes the bundle directory."""


def assert_finite_floats(obj: Any, *, path: str = "$") -> None:
    """raise NonFiniteFloatError if any float inside obj is nan or infinite values."""

    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise NonFiniteFloatError(f"non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, float) and not math.isfinite(key):
                raise NonFiniteFloatError(f"non-finite float key at {path}: {key!r}")
            assert_finite_floats(value, path=f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            assert_finite_floats(value, path=f"{path}[{index}]")
        return
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        assert_finite_floats(obj.to_dict(), path=path)


def _reject_json_constant(name: str) -> Any:
    raise NonFiniteFloatError(f"non-finite JSON constant {name}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ManifestError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def loads_strict_json(data: str | bytes) -> Any:
    """parse JSON, rejecting nan or infinity constants and duplicate object keys."""

    try:
        parsed = json.loads(
            data,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except BundleError:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise ManifestError(f"invalid JSON: {exc}") from exc
    assert_finite_floats(parsed)
    return parsed


def canonical_json_bytes(obj: Any) -> bytes:
    """canonical UTF-8 JSON: sorted keys, compact separators, no NaN."""

    assert_finite_floats(obj)
    try:
        text = json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"value is not canonical JSON: {exc}") from exc
    return text.encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_bundle_relative_path(rel: str) -> str:
    """validate a bundle-relative path string; return it normalized with forward slashes.

    rejects empty names, absolute paths, drive-letter and UNC paths, backslashes,
    NUL bytes, and any "." or ".." component.
    """

    if not isinstance(rel, str) or not rel:
        raise BundlePathError("bundle path must be a non-empty string")
    if "\x00" in rel:
        raise BundlePathError(f"bundle path contains NUL: {rel!r}")
    if "\\" in rel:
        raise BundlePathError(f"bundle path contains backslash: {rel!r}")
    if rel.startswith("/"):
        raise BundlePathError(f"absolute bundle path rejected: {rel!r}")
    win = PureWindowsPath(rel)
    if win.drive or win.is_absolute():
        raise BundlePathError(f"drive-letter or UNC bundle path rejected: {rel!r}")
    parts = PurePosixPath(rel).parts
    if not parts:
        raise BundlePathError(f"bundle path has no components: {rel!r}")
    for part in parts:
        if part in (".", ".."):
            raise BundlePathError(f"bundle path traversal rejected: {rel!r}")
        if ":" in part:
            raise BundlePathError(f"bundle path contains colon: {rel!r}")
    return "/".join(parts)


def _is_link_like(path: Path) -> bool:
    if path.is_symlink():
        return True
    check = getattr(os.path, "isjunction", None)
    if check is None:
        return False
    try:
        return bool(check(path))
    except OSError:
        return False


def resolve_contained_file(bundle_dir: Path, rel: str) -> Path:
    """return bundle_dir/rel after checking containment; reject symlinks on any component."""

    normalized = check_bundle_relative_path(rel)
    root = Path(bundle_dir)
    if _is_link_like(root):
        raise BundlePathError(f"bundle directory is a symlink: {root}")
    current = root
    for part in normalized.split("/"):
        current = current / part
        if _is_link_like(current):
            raise BundlePathError(f"symlink inside bundle rejected: {rel!r}")
    root_abs = os.path.abspath(root)
    target_abs = os.path.abspath(current)
    if os.path.commonpath([root_abs, target_abs]) != root_abs or target_abs == root_abs:
        raise BundlePathError(f"bundle path escapes bundle directory: {rel!r}")
    return current


def _require_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ManifestError(f"{name} must be a {'string' if allow_empty else 'non-empty string'}")
    return value


def _optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, name)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{name} must be a JSON object")
    return value


_SHA256_HEX = set("0123456789abcdef")


def _check_sha256(value: str, name: str) -> str:
    if len(value) != 64 or any(ch not in _SHA256_HEX for ch in value):
        raise ManifestError(f"{name} must be a lowercase hex sha256 digest")
    return value


@dataclass(frozen=True)
class ArtifactLicense:
    """creator-supplied artifact license, separate from the Apache-2.0 license of hc itself."""

    identifier: str
    terms_ref: str | None = None
    license_file: str | None = None
    license_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_str(self.identifier, "license.identifier")
        _optional_str(self.terms_ref, "license.terms_ref")
        if self.license_file is not None:
            check_bundle_relative_path(_require_str(self.license_file, "license.license_file"))
        if self.license_sha256 is not None:
            _check_sha256(_require_str(self.license_sha256, "license.license_sha256"), "license.license_sha256")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"identifier": self.identifier}
        if self.terms_ref is not None:
            out["terms_ref"] = self.terms_ref
        if self.license_file is not None:
            out["license_file"] = self.license_file
        if self.license_sha256 is not None:
            out["license_sha256"] = self.license_sha256
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArtifactLicense":
        raw = _require_mapping(raw, "license")
        return cls(
            identifier=raw.get("identifier"),  # type: ignore[arg-type]
            terms_ref=raw.get("terms_ref"),
            license_file=raw.get("license_file"),
            license_sha256=raw.get("license_sha256"),
        )


@dataclass(frozen=True)
class BundleLineage:
    """join keys tying a bundle back to the run that produced it."""

    run_id: str
    artifact_version: str
    schema_version: str
    producer_loop: str

    def __post_init__(self) -> None:
        for name in ("run_id", "artifact_version", "schema_version", "producer_loop"):
            _require_str(getattr(self, name), f"stat_block.lineage.{name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "artifact_version": self.artifact_version,
            "schema_version": self.schema_version,
            "producer_loop": self.producer_loop,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BundleLineage":
        raw = _require_mapping(raw, "stat_block.lineage")
        return cls(
            run_id=raw.get("run_id"),  # type: ignore[arg-type]
            artifact_version=raw.get("artifact_version"),  # type: ignore[arg-type]
            schema_version=raw.get("schema_version"),  # type: ignore[arg-type]
            producer_loop=raw.get("producer_loop"),  # type: ignore[arg-type]
        )


LABEL_SOURCES = ("gold", "llm_judge", "mixed", "synthetic")
ROUTING_RATE_KEYS = ("accept", "gray", "reject")
ROUTING_RATE_SUM_TOLERANCE = 1e-4


def _check_unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{name} must be a number")
    if not math.isfinite(value):
        raise NonFiniteFloatError(f"non-finite float at {name}: {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ManifestError(f"{name} must be within [0, 1]")
    return float(value)


def _check_float_mapping(value: Any, name: str) -> None:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{name} must be a JSON object")
    for key, item in value.items():
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ManifestError(f"{name}.{key} must be a number")
    assert_finite_floats(value, path=name)


def _check_nested_mapping(value: Any, name: str) -> None:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{name} must be a JSON object")
    for key, item in value.items():
        if not isinstance(item, Mapping):
            raise ManifestError(f"{name}.{key} must be a JSON object")
    assert_finite_floats(value, path=name)


@dataclass(frozen=True)
class AdvisoryStatBlock:
    """advisory evaluation statistics covered by the signature but never trusted for gating.

    required: hardware_target, operating_profile, label_source, n_samples,
    label_coverage, metrics, routing_rates, gray_band, eval_set_digest.
    advisory is always true; eval_split defaults to test_holdout. optional:
    positive_rate, by_profile, slices (gold vs llm_judge), lineage.
    routing_rates must carry accept, gray, and reject, each in [0, 1], summing to
    1.0 within 1e-4. metrics must not repeat the gray rate.
    """

    hardware_target: str
    operating_profile: str
    label_source: str
    n_samples: int
    label_coverage: float
    metrics: Mapping[str, float]
    routing_rates: Mapping[str, float]
    gray_band: Mapping[str, Any]
    eval_set_digest: str
    eval_split: str = "test_holdout"
    positive_rate: float | None = None
    by_profile: Mapping[str, Mapping[str, Any]] | None = None
    slices: Mapping[str, Mapping[str, Any]] | None = None
    lineage: BundleLineage | None = None
    cycle_id: str | None = None
    model_backend: str | None = None
    target_perf_range: Mapping[str, Any] | None = None
    advisory: bool = True

    def __post_init__(self) -> None:
        if self.advisory is not True:
            raise ManifestError("stat_block.advisory must be true")
        _require_str(self.hardware_target, "stat_block.hardware_target")
        _require_str(self.operating_profile, "stat_block.operating_profile")
        _require_str(self.eval_split, "stat_block.eval_split")
        if self.label_source not in LABEL_SOURCES:
            raise ManifestError(f"stat_block.label_source must be one of {LABEL_SOURCES}")
        if isinstance(self.n_samples, bool) or not isinstance(self.n_samples, int) or self.n_samples < 0:
            raise ManifestError("stat_block.n_samples must be a non-negative integer")
        _check_unit_interval(self.label_coverage, "stat_block.label_coverage")
        if self.positive_rate is not None:
            _check_unit_interval(self.positive_rate, "stat_block.positive_rate")

        _check_float_mapping(self.metrics, "stat_block.metrics")
        if "gray_rate" in self.metrics:
            raise ManifestError("stat_block.metrics must not contain gray_rate; use routing_rates.gray")

        rates = self.routing_rates
        if not isinstance(rates, Mapping):
            raise ManifestError("stat_block.routing_rates must be a JSON object")
        missing = [key for key in ROUTING_RATE_KEYS if key not in rates]
        if missing:
            raise ManifestError(f"stat_block.routing_rates missing keys: {missing}")
        _check_float_mapping(rates, "stat_block.routing_rates")
        for key in ROUTING_RATE_KEYS:
            _check_unit_interval(rates[key], f"stat_block.routing_rates.{key}")
        total = sum(float(rates[key]) for key in ROUTING_RATE_KEYS)
        if abs(total - 1.0) > ROUTING_RATE_SUM_TOLERANCE:
            raise ManifestError(
                f"stat_block.routing_rates accept + gray + reject must sum to 1.0 +/- {ROUTING_RATE_SUM_TOLERANCE}, got {total}"
            )

        if not isinstance(self.gray_band, Mapping):
            raise ManifestError("stat_block.gray_band must be a JSON object")
        assert_finite_floats(self.gray_band, path="stat_block.gray_band")

        digest = _require_str(self.eval_set_digest, "stat_block.eval_set_digest")
        prefix = "sha256:"
        hexpart = digest[len(prefix):] if digest.startswith(prefix) else ""
        if len(hexpart) != 64 or any(ch not in _SHA256_HEX for ch in hexpart):
            raise ManifestError("stat_block.eval_set_digest must be 'sha256:' followed by 64 lowercase hex chars")

        if self.by_profile is not None:
            _check_nested_mapping(self.by_profile, "stat_block.by_profile")
        if self.slices is not None:
            _check_nested_mapping(self.slices, "stat_block.slices")
        if self.lineage is not None and not isinstance(self.lineage, BundleLineage):
            raise ManifestError("stat_block.lineage must be a BundleLineage")
        _optional_str(self.cycle_id, "stat_block.cycle_id")
        _optional_str(self.model_backend, "stat_block.model_backend")
        if self.target_perf_range is not None:
            if not isinstance(self.target_perf_range, Mapping):
                raise ManifestError("stat_block.target_perf_range must be a JSON object")
            assert_finite_floats(self.target_perf_range, path="stat_block.target_perf_range")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "advisory": True,
            "hardware_target": self.hardware_target,
            "operating_profile": self.operating_profile,
            "eval_split": self.eval_split,
            "label_source": self.label_source,
            "n_samples": self.n_samples,
            "label_coverage": self.label_coverage,
        }
        if self.positive_rate is not None:
            out["positive_rate"] = self.positive_rate
        out["metrics"] = dict(self.metrics)
        out["routing_rates"] = dict(self.routing_rates)
        out["gray_band"] = dict(self.gray_band)
        out["eval_set_digest"] = self.eval_set_digest
        if self.by_profile is not None:
            out["by_profile"] = {k: dict(v) for k, v in self.by_profile.items()}
        if self.slices is not None:
            out["slices"] = {k: dict(v) for k, v in self.slices.items()}
        if self.lineage is not None:
            out["lineage"] = self.lineage.to_dict()
        if self.cycle_id is not None:
            out["cycle_id"] = self.cycle_id
        if self.model_backend is not None:
            out["model_backend"] = self.model_backend
        if self.target_perf_range is not None:
            out["target_perf_range"] = dict(self.target_perf_range)
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AdvisoryStatBlock":
        raw = _require_mapping(raw, "stat_block")
        required = (
            "hardware_target",
            "operating_profile",
            "label_source",
            "n_samples",
            "label_coverage",
            "metrics",
            "routing_rates",
            "gray_band",
            "eval_set_digest",
        )
        missing = [name for name in required if name not in raw]
        if missing:
            raise ManifestError(f"stat_block missing required fields: {missing}")
        known = set(required) | {
            "advisory",
            "eval_split",
            "positive_rate",
            "by_profile",
            "slices",
            "lineage",
            "cycle_id",
            "model_backend",
            "target_perf_range",
        }
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ManifestError(f"unknown stat_block fields: {unknown}")
        lineage = raw.get("lineage")
        return cls(
            hardware_target=raw["hardware_target"],
            operating_profile=raw["operating_profile"],
            label_source=raw["label_source"],
            n_samples=raw["n_samples"],
            label_coverage=raw["label_coverage"],
            metrics=raw["metrics"],
            routing_rates=raw["routing_rates"],
            gray_band=raw["gray_band"],
            eval_set_digest=raw["eval_set_digest"],
            eval_split=raw.get("eval_split", "test_holdout"),
            positive_rate=raw.get("positive_rate"),
            by_profile=raw.get("by_profile"),
            slices=raw.get("slices"),
            lineage=BundleLineage.from_dict(lineage) if lineage is not None else None,
            cycle_id=raw.get("cycle_id"),
            model_backend=raw.get("model_backend"),
            target_perf_range=raw.get("target_perf_range"),
            advisory=raw.get("advisory", True),
        )


@dataclass(frozen=True)
class BundleFileEntry:
    """one file in the bundle with its sha256 digest and byte size."""

    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        check_bundle_relative_path(_require_str(self.path, "files[].path"))
        _check_sha256(_require_str(self.sha256, "files[].sha256"), "files[].sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ManifestError("files[].size_bytes must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BundleFileEntry":
        raw = _require_mapping(raw, "files[]")
        return cls(
            path=raw.get("path"),  # type: ignore[arg-type]
            sha256=raw.get("sha256"),  # type: ignore[arg-type]
            size_bytes=raw.get("size_bytes"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SignatureRecord:
    """one signature over canonical_manifest_bytes (which excludes signatures)."""

    alg: str
    key_id: str
    sig_b64: str
    created_at: str

    def __post_init__(self) -> None:
        _require_str(self.alg, "signatures[].alg")
        _require_str(self.key_id, "signatures[].key_id")
        _require_str(self.sig_b64, "signatures[].sig_b64")
        _require_str(self.created_at, "signatures[].created_at")

    def to_dict(self) -> dict[str, Any]:
        return {
            "alg": self.alg,
            "key_id": self.key_id,
            "sig_b64": self.sig_b64,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SignatureRecord":
        raw = _require_mapping(raw, "signatures[]")
        return cls(
            alg=raw.get("alg"),  # type: ignore[arg-type]
            key_id=raw.get("key_id"),  # type: ignore[arg-type]
            sig_b64=raw.get("sig_b64"),  # type: ignore[arg-type]
            created_at=raw.get("created_at"),  # type: ignore[arg-type]
        )


FEATURE_DTYPES = ("float", "int", "bool", "string")
UNICODE_NORMS = ("NFC", "NFKC", "NFD", "NFKD", "none")
TRUNCATIONS = ("end", "start", "none")
POOLINGS = ("mean", "cls", "max", "none")


def _optional_number(value: Any, name: str) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ManifestError(f"{name} must be a finite number or null")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ManifestError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True)
class FeatureSpec:
    """one ordered input feature frozen into the bundle contract."""

    name: str
    dtype: Literal["float", "int", "bool", "string"] = "float"
    nullable: bool = False
    min_value: float | int | None = None
    max_value: float | int | None = None

    def __post_init__(self) -> None:
        _require_str(self.name, "feature_schema[].name")
        if self.dtype not in FEATURE_DTYPES:
            raise ManifestError(f"feature_schema[] {self.name!r} dtype must be one of {FEATURE_DTYPES}, got {self.dtype!r}")
        _require_bool(self.nullable, f"feature_schema[] {self.name!r} nullable")
        low = _optional_number(self.min_value, f"feature_schema[] {self.name!r} min_value")
        high = _optional_number(self.max_value, f"feature_schema[] {self.name!r} max_value")
        if (low is not None or high is not None) and self.dtype not in ("float", "int"):
            raise ManifestError(f"feature_schema[] {self.name!r} min_value/max_value apply only to float or int dtype")
        if low is not None and high is not None and low > high:
            raise ManifestError(f"feature_schema[] {self.name!r} min_value is greater than max_value")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "dtype": self.dtype, "nullable": self.nullable}
        if self.min_value is not None:
            out["min_value"] = self.min_value
        if self.max_value is not None:
            out["max_value"] = self.max_value
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> "FeatureSpec":
        if isinstance(raw, str):
            return cls(name=raw)
        raw = _require_mapping(raw, "feature_schema[]")
        unknown = sorted(set(raw) - {"name", "dtype", "nullable", "min_value", "max_value"})
        if unknown:
            raise ManifestError(f"feature_schema[] has unknown keys {unknown}")
        if "name" not in raw:
            raise ManifestError("feature_schema[].name is required")
        return cls(
            name=raw["name"],
            dtype=raw.get("dtype", "float"),
            nullable=raw.get("nullable", False),
            min_value=raw.get("min_value"),
            max_value=raw.get("max_value"),
        )


@dataclass(frozen=True)
class TextPreprocessSpec:
    """frozen text preprocessing contract recorded in the manifest."""

    unicode_norm: Literal["NFC", "NFKC", "NFD", "NFKD", "none"] = "none"
    lowercase: bool = False
    max_length: int | None = None
    truncation: Literal["end", "start", "none"] = "none"
    pooling: Literal["mean", "cls", "max", "none"] = "none"
    l2_normalize: bool = False

    def __post_init__(self) -> None:
        if self.unicode_norm not in UNICODE_NORMS:
            raise ManifestError(f"text_preprocess.unicode_norm must be one of {UNICODE_NORMS}, got {self.unicode_norm!r}")
        _require_bool(self.lowercase, "text_preprocess.lowercase")
        if self.max_length is not None and (
            isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1
        ):
            raise ManifestError("text_preprocess.max_length must be a positive integer or null")
        if self.truncation not in TRUNCATIONS:
            raise ManifestError(f"text_preprocess.truncation must be one of {TRUNCATIONS}, got {self.truncation!r}")
        if self.pooling not in POOLINGS:
            raise ManifestError(f"text_preprocess.pooling must be one of {POOLINGS}, got {self.pooling!r}")
        _require_bool(self.l2_normalize, "text_preprocess.l2_normalize")

    def to_dict(self) -> dict[str, Any]:
        return {
            "unicode_norm": self.unicode_norm,
            "lowercase": self.lowercase,
            "max_length": self.max_length,
            "truncation": self.truncation,
            "pooling": self.pooling,
            "l2_normalize": self.l2_normalize,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> "TextPreprocessSpec":
        raw = _require_mapping(raw, "text_preprocess")
        allowed = {"unicode_norm", "lowercase", "max_length", "truncation", "pooling", "l2_normalize"}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ManifestError(f"text_preprocess has unknown keys {unknown}")
        return cls(
            unicode_norm=raw.get("unicode_norm", "none"),
            lowercase=raw.get("lowercase", False),
            max_length=raw.get("max_length"),
            truncation=raw.get("truncation", "none"),
            pooling=raw.get("pooling", "none"),
            l2_normalize=raw.get("l2_normalize", False),
        )


_PEP440_RE = re.compile(
    r"^v?(?:(?P<epoch>[0-9]+)!)?(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?P<pre>[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview)[-_.]?[0-9]*)?"
    r"(?P<post>(?:-[0-9]+)|(?:[-_.]?(?:post|rev|r)[-_.]?[0-9]*))?"
    r"(?P<dev>[-_.]?dev[-_.]?[0-9]*)?"
    r"(?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?$",
    re.IGNORECASE,
)


def is_valid_runner_version(value: Any) -> bool:
    """true when value is a PEP 440 version string such as 0.3.0 or 0.3.0rc1."""

    return isinstance(value, str) and _PEP440_RE.match(value.strip()) is not None


def runner_version_key(value: str) -> tuple[Any, ...]:
    """PEP 440 ordering key; raises ManifestError when malformed."""

    if not is_valid_runner_version(value):
        raise ManifestError(f"version {value!r} is not a valid PEP 440 version")
    match = _PEP440_RE.match(value.strip())
    assert match is not None
    epoch = int(match.group("epoch") or 0)
    release = tuple(int(part) for part in match.group("release").split("."))
    release = release + (0,) * (8 - len(release)) if len(release) < 8 else release
    pre_text = match.group("pre")
    post_text = match.group("post")
    dev_text = match.group("dev")

    def _num(text: str) -> int:
        digits = re.findall(r"[0-9]+", text)
        return int(digits[-1]) if digits else 0

    if pre_text is not None:
        letters = re.sub(r"[^a-z]", "", pre_text.lower())
        phase = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}[letters]
        pre_key: tuple[int, int, int] = (0, phase, _num(pre_text))
    elif dev_text is not None and post_text is None:
        pre_key = (-1, 0, 0)  # plain .devN sorts before any pre-release
    else:
        pre_key = (1, 0, 0)
    post_key = (1, _num(post_text)) if post_text is not None else (0, 0)
    dev_key = (0, _num(dev_text)) if dev_text is not None else (1, 0)
    local_text = match.group("local")
    if local_text is None:
        local_key: tuple[Any, ...] = (0,)
    else:
        parts = tuple(
            (1, int(part), "") if part.isdigit() else (0, 0, part.lower())
            for part in re.split(r"[-_.]", local_text)
        )
        local_key = (1, parts)
    return (epoch, release, pre_key, post_key, dev_key, local_key)


def check_min_runner_version(min_runner_version: str | None, runner_version: str) -> str | None:
    """return a fail-closed reason when runner_version is older than min_runner_version."""

    if min_runner_version is None:
        return None
    if not is_valid_runner_version(min_runner_version):
        return f"min_runner_version {min_runner_version!r} is not a valid PEP 440 version"
    if not is_valid_runner_version(runner_version):
        return f"runner version {runner_version!r} is not a valid PEP 440 version"
    if runner_version_key(runner_version) < runner_version_key(min_runner_version):
        return (
            f"bundle requires runner version >= {min_runner_version}, "
            f"but this runner is {runner_version}"
        )
    return None


def _parse_feature_schema(value: Any) -> tuple[FeatureSpec, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ManifestError("manifest.feature_schema must be a JSON array")
    return tuple(FeatureSpec.from_dict(item) for item in value)


@dataclass(frozen=True)
class BundleManifest:
    """signed standalone bundle manifest.

    artifact_type names the contract (what the bundle is); runtime_hint is only an
    advisory backend suggestion that consumer policy may override.
    """

    artifact_type: str
    classifier: str
    artifact_version: str
    license: ArtifactLicense
    stat_block: AdvisoryStatBlock
    files: tuple[BundleFileEntry, ...] = ()
    signatures: tuple[SignatureRecord, ...] = ()
    target: str = "cpu"
    runtime_hint: str | None = None
    sibling_bundles: tuple[str, ...] = ()
    schema_version: str = BUNDLE_SCHEMA_VERSION
    feature_schema: tuple[FeatureSpec, ...] | None = None
    text_preprocess: TextPreprocessSpec | None = None
    min_runner_version: str | None = None

    def __post_init__(self) -> None:
        _require_str(self.schema_version, "schema_version")
        _require_str(self.artifact_type, "artifact_type")
        _require_str(self.classifier, "classifier")
        _require_str(self.artifact_version, "artifact_version")
        if self.target not in ALLOWED_TARGETS:
            raise ManifestError(f"target must be one of {ALLOWED_TARGETS}, got {self.target!r}")
        _optional_str(self.runtime_hint, "runtime_hint")
        if not isinstance(self.license, ArtifactLicense):
            raise ManifestError("license must be an ArtifactLicense")
        if not isinstance(self.stat_block, AdvisoryStatBlock):
            raise ManifestError("stat_block must be an AdvisoryStatBlock")
        object.__setattr__(self, "files", tuple(self.files))
        object.__setattr__(self, "signatures", tuple(self.signatures))
        object.__setattr__(self, "sibling_bundles", tuple(self.sibling_bundles))
        seen: set[str] = set()
        for entry in self.files:
            if not isinstance(entry, BundleFileEntry):
                raise ManifestError("files[] entries must be BundleFileEntry")
            norm = check_bundle_relative_path(entry.path)
            if norm == MANIFEST_FILENAME:
                raise ManifestError("manifest.json must not list itself in files[]")
            if norm in seen:
                raise ManifestError(f"duplicate files[] path {entry.path!r}")
            seen.add(norm)
        for sig in self.signatures:
            if not isinstance(sig, SignatureRecord):
                raise ManifestError("signatures[] entries must be SignatureRecord")
        for sibling in self.sibling_bundles:
            _require_str(sibling, "sibling_bundles[]")
        if self.feature_schema is not None:
            schema = tuple(self.feature_schema)
            if not schema:
                raise ManifestError("feature_schema must not be empty when present")
            names: set[str] = set()
            for spec in schema:
                if not isinstance(spec, FeatureSpec):
                    raise ManifestError("feature_schema[] entries must be FeatureSpec")
                if spec.name in names:
                    raise ManifestError(f"duplicate feature_schema name {spec.name!r}")
                names.add(spec.name)
            object.__setattr__(self, "feature_schema", schema)
        if self.text_preprocess is not None and not isinstance(self.text_preprocess, TextPreprocessSpec):
            raise ManifestError("text_preprocess must be a TextPreprocessSpec")
        if self.min_runner_version is not None:
            _require_str(self.min_runner_version, "min_runner_version")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "artifact_type": self.artifact_type,
            "target": self.target,
            "classifier": self.classifier,
            "artifact_version": self.artifact_version,
            "license": self.license.to_dict(),
            "stat_block": self.stat_block.to_dict(),
            "files": [entry.to_dict() for entry in self.files],
            "signatures": [sig.to_dict() for sig in self.signatures],
        }
        if self.runtime_hint is not None:
            out["runtime_hint"] = self.runtime_hint
        if self.sibling_bundles:
            out["sibling_bundles"] = list(self.sibling_bundles)
        if self.feature_schema is not None:
            out["feature_schema"] = [spec.to_dict() for spec in self.feature_schema]
        if self.text_preprocess is not None:
            out["text_preprocess"] = self.text_preprocess.to_dict()
        if self.min_runner_version is not None:
            out["min_runner_version"] = self.min_runner_version
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BundleManifest":
        raw = _require_mapping(raw, "manifest")
        for required in ("schema_version", "artifact_type", "classifier", "artifact_version", "license", "stat_block", "files"):
            if required not in raw:
                raise ManifestError(f"manifest.{required} is required")
        files_raw = raw["files"]
        if not isinstance(files_raw, list):
            raise ManifestError("manifest.files must be a JSON array")
        sigs_raw = raw.get("signatures", [])
        if not isinstance(sigs_raw, list):
            raise ManifestError("manifest.signatures must be a JSON array")
        siblings_raw = raw.get("sibling_bundles", [])
        if not isinstance(siblings_raw, list):
            raise ManifestError("manifest.sibling_bundles must be a JSON array")
        return cls(
            schema_version=raw["schema_version"],
            artifact_type=raw["artifact_type"],
            classifier=raw["classifier"],
            artifact_version=raw["artifact_version"],
            license=ArtifactLicense.from_dict(raw["license"]),
            stat_block=AdvisoryStatBlock.from_dict(raw["stat_block"]),
            files=tuple(BundleFileEntry.from_dict(item) for item in files_raw),
            signatures=tuple(SignatureRecord.from_dict(item) for item in sigs_raw),
            target=raw.get("target", "cpu"),
            runtime_hint=raw.get("runtime_hint"),
            sibling_bundles=tuple(siblings_raw),
            feature_schema=_parse_feature_schema(raw.get("feature_schema")),
            text_preprocess=(
                TextPreprocessSpec.from_dict(raw["text_preprocess"]) if raw.get("text_preprocess") is not None else None
            ),
            min_runner_version=raw.get("min_runner_version"),
        )


    def with_signatures(self, signatures: Iterable[SignatureRecord]) -> "BundleManifest":
        return replace(self, signatures=tuple(signatures))

    def with_files(self, files: Iterable[BundleFileEntry]) -> "BundleManifest":
        return replace(self, files=tuple(files))


def canonical_manifest_bytes(manifest: BundleManifest | Mapping[str, Any]) -> bytes:
    """canonical UTF-8 JSON bytes of the manifest excluding signatures[].

    signatures[] covers everything else, including license, stat_block,
    artifact_type, runtime_hint, and the files[] digests.
    """

    if isinstance(manifest, BundleManifest):
        body = manifest.to_dict()
    elif isinstance(manifest, Mapping):
        body = dict(manifest)
    else:
        raise ManifestError("manifest must be a BundleManifest or mapping")
    body.pop("signatures", None)
    return canonical_json_bytes(body)


def _fsync_file(path: Path) -> None:
    # Windows os.fsync requires a writable handle (otherwise errno 9 EBADF).
    flags = os.O_RDWR if os.name == "nt" else os.O_RDONLY
    fd = os.open(str(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_bytes_fsync(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _file_bytes(value: bytes | str | Path) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (str, Path)):
        source = Path(value)
        if _is_link_like(source):
            raise BundlePathError(f"symlink source file rejected: {source}")
        return source.read_bytes()
    raise ManifestError(f"bundle file content must be bytes or a path, got {type(value).__name__}")


def stage_bundle_atomic(
    target_dir: str | Path,
    files_map: Mapping[str, bytes | str | Path],
    manifest: BundleManifest,
) -> BundleManifest:
    """write bundle files plus manifest.json into a sibling staging dir, then atomically swap.

    computes sha256 and size for every file. if manifest.files is non-empty it must
    match the computed digests exactly; otherwise files[] is filled in. returns the
    manifest as written. on any failure the staging dir is removed and target_dir is
    left untouched.
    """

    if not isinstance(manifest, BundleManifest):
        raise ManifestError("manifest must be a BundleManifest")
    target = Path(target_dir)
    if target.name in ("", ".", ".."):
        raise BundlePathError(f"invalid target directory: {target}")
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    if _is_link_like(target):
        raise BundlePathError(f"target directory is a symlink: {target}")
    if target.exists() and not target.is_dir():
        raise BundlePathError(f"target exists and is not a directory: {target}")

    payloads: dict[str, bytes] = {}
    for rel, value in files_map.items():
        norm = check_bundle_relative_path(rel)
        if norm == MANIFEST_FILENAME:
            raise ManifestError("files_map must not contain manifest.json")
        if norm in payloads:
            raise ManifestError(f"duplicate bundle file {rel!r}")
        payloads[norm] = _file_bytes(value)

    entries = tuple(
        BundleFileEntry(path=norm, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
        for norm, data in sorted(payloads.items())
    )
    if manifest.files:
        declared = {check_bundle_relative_path(e.path): e for e in manifest.files}
        computed = {e.path: e for e in entries}
        if set(declared) != set(computed):
            raise ManifestError(
                f"manifest.files does not match bundle files: declared={sorted(declared)} actual={sorted(computed)}"
            )
        for norm, entry in declared.items():
            if entry.sha256 != computed[norm].sha256 or entry.size_bytes != computed[norm].size_bytes:
                raise ManifestError(f"manifest.files digest or size mismatch for {norm!r}")
        written = manifest
    else:
        written = manifest.with_files(entries)

    if written.license.license_file is not None:
        lic = check_bundle_relative_path(written.license.license_file)
        if lic not in payloads:
            raise ManifestError(f"license.license_file {lic!r} is not in the bundle")
        if written.license.license_sha256 is not None:
            actual = hashlib.sha256(payloads[lic]).hexdigest()
            if actual != written.license.license_sha256:
                raise ManifestError("license.license_sha256 does not match license file")

    manifest_bytes = canonical_json_bytes(written.to_dict()) + b"\n"
    # re-parse to make sure what lands on disk round-trips through the validators
    BundleManifest.from_dict(loads_strict_json(manifest_bytes))

    staging = parent / f".{target.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=False, exist_ok=False)
    backup: Path | None = None
    try:
        for norm, data in payloads.items():
            _write_bytes_fsync(staging / Path(*norm.split("/")), data)
        _write_bytes_fsync(staging / MANIFEST_FILENAME, manifest_bytes)
        for entry in written.files:
            staged = staging / Path(*check_bundle_relative_path(entry.path).split("/"))
            if sha256_file(staged) != entry.sha256 or staged.stat().st_size != entry.size_bytes:
                raise ManifestError(f"staged file {entry.path!r} failed digest verification")
        for directory in sorted({p.parent for p in staging.rglob("*")}, key=lambda p: len(p.parts), reverse=True):
            _fsync_directory(directory)
        _fsync_directory(staging)

        if target.exists():
            backup = parent / f".{target.name}.backup.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            os.rename(target, backup)
        try:
            os.rename(staging, target)
        except OSError:
            if backup is not None:
                os.rename(backup, target)
                backup = None
            raise
        _fsync_directory(parent)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)
    return written
