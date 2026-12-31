"""strict schema and JSONL parsing for scored request telemetry records."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

TELEMETRY_SCHEMA_VERSION = "1.0.0"
VALID_BANDS: tuple[str, ...] = ("accept", "gray", "reject")
BandName = Literal["accept", "gray", "reject"]


class TelemetryValidationError(ValueError):
    """raised when a telemetry record fails schema or numeric validation."""


def _reject_non_finite_constant(token: str) -> Any:
    raise TelemetryValidationError(f"non-finite JSON constant not allowed: {token!r}")


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TelemetryValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TelemetryValidationError(f"{field_name} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise TelemetryValidationError(f"{field_name} must be finite, got {value!r}")
    return num


def _normalize_slice_tags(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise TelemetryValidationError("slice_tags must be a list or tuple of strings")
    tags: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise TelemetryValidationError("each slice_tags entry must be a non-empty string")
        tags.append(item.strip())
    return tuple(tags)


@dataclass(frozen=True)
class TelemetryRecord:
    """structured telemetry record for one scored request."""

    timestamp: str
    bundle_id: str
    artifact_version: str
    schema_version: str
    band: BandName
    score: float
    latency_ms: float
    provider: str
    input_hash: str
    error_code: str | None = None
    slice_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _require_non_empty_str(self.timestamp, "timestamp"))
        object.__setattr__(self, "bundle_id", _require_non_empty_str(self.bundle_id, "bundle_id"))
        object.__setattr__(
            self,
            "artifact_version",
            _require_non_empty_str(self.artifact_version, "artifact_version"),
        )
        object.__setattr__(
            self,
            "schema_version",
            _require_non_empty_str(self.schema_version, "schema_version"),
        )
        if not isinstance(self.band, str) or self.band not in VALID_BANDS:
            raise TelemetryValidationError(
                f"band must be one of {list(VALID_BANDS)}, got {self.band!r}"
            )
        score = _require_finite_float(self.score, "score")
        latency = _require_finite_float(self.latency_ms, "latency_ms")
        if latency < 0.0:
            raise TelemetryValidationError(f"latency_ms must be >= 0.0, got {latency!r}")
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "latency_ms", latency)
        object.__setattr__(self, "provider", _require_non_empty_str(self.provider, "provider"))
        object.__setattr__(self, "input_hash", _require_non_empty_str(self.input_hash, "input_hash"))
        if self.error_code is not None:
            if not isinstance(self.error_code, str) or not self.error_code.strip():
                raise TelemetryValidationError("error_code must be None or a non-empty string")
            object.__setattr__(self, "error_code", self.error_code.strip())
        object.__setattr__(self, "slice_tags", _normalize_slice_tags(self.slice_tags))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TelemetryRecord":
        if not isinstance(data, Mapping):
            raise TelemetryValidationError("telemetry record must be a JSON object")
        required = (
            "timestamp",
            "bundle_id",
            "artifact_version",
            "schema_version",
            "band",
            "score",
            "latency_ms",
            "provider",
            "input_hash",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise TelemetryValidationError(f"missing required fields: {', '.join(missing)}")
        return cls(
            timestamp=data["timestamp"],
            bundle_id=data["bundle_id"],
            artifact_version=data["artifact_version"],
            schema_version=data["schema_version"],
            band=data["band"],
            score=data["score"],
            latency_ms=data["latency_ms"],
            provider=data["provider"],
            input_hash=data["input_hash"],
            error_code=data.get("error_code"),
            slice_tags=_normalize_slice_tags(data.get("slice_tags")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "bundle_id": self.bundle_id,
            "artifact_version": self.artifact_version,
            "schema_version": self.schema_version,
            "band": self.band,
            "score": self.score,
            "latency_ms": self.latency_ms,
            "provider": self.provider,
            "input_hash": self.input_hash,
            "error_code": self.error_code,
            "slice_tags": list(self.slice_tags),
        }


def parse_telemetry_lines(
    lines: Iterable[str],
) -> tuple[list[TelemetryRecord], list[dict[str, Any]]]:
    """parse JSONL telemetry lines into valid records plus corrupt line reports."""

    records: list[TelemetryRecord] = []
    corrupt: list[dict[str, Any]] = []
    for line_number, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped, parse_constant=_reject_non_finite_constant)
        except (json.JSONDecodeError, TelemetryValidationError) as exc:
            corrupt.append({"line": line_number, "error": str(exc)})
            continue
        try:
            records.append(TelemetryRecord.from_dict(parsed))
        except TelemetryValidationError as exc:
            corrupt.append({"line": line_number, "error": str(exc)})
    return records, corrupt


def parse_telemetry_jsonl(
    path: str | Path,
) -> tuple[list[TelemetryRecord], list[dict[str, Any]]]:
    """read and validate a telemetry JSONL file, recording any corrupt lines."""

    text = Path(path).read_text(encoding="utf-8")
    return parse_telemetry_lines(text.splitlines())
