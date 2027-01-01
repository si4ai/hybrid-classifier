"""100% deterministic hard telemetry evaluator with additive shadow hook."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_classifier.telemetry.schema import (
    TelemetryRecord,
    TelemetryValidationError,
    parse_telemetry_jsonl,
)
from hybrid_classifier.telemetry.shadow_triage import (
    ShadowTelemetryTriager,
    ShadowTriageResult,
)


def _check_finite_rate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TelemetryValidationError(f"{name} must be a finite float in [0, 1]")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise TelemetryValidationError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return num


def parse_baseline_routing(spec: str) -> tuple[float, float, float]:
    """parse comma-separated accept,gray,reject baseline routing rates."""

    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise TelemetryValidationError(
            "baseline routing must have three comma-separated rates: accept,gray,reject"
        )
    try:
        accept, gray, reject = (float(p) for p in parts)
    except ValueError as exc:
        raise TelemetryValidationError(
            f"baseline routing rates must be numeric: {spec!r}"
        ) from exc
    accept = _check_finite_rate(accept, "accept_rate")
    gray = _check_finite_rate(gray, "gray_rate")
    reject = _check_finite_rate(reject, "reject_rate")
    total = accept + gray + reject
    if abs(total - 1.0) > 1e-3:
        raise TelemetryValidationError(
            f"baseline routing rates must sum to 1.0 (got {total:.6f})"
        )
    return accept, gray, reject


@dataclass(frozen=True)
class BaselineEnvelope:
    """expected baseline routing distribution and reference metrics."""

    accept_rate: float
    gray_rate: float
    reject_rate: float
    p95_latency_ms: float | None = None
    expected_volume: int | None = None
    expected_schema_version: str | None = None

    def __post_init__(self) -> None:
        accept = _check_finite_rate(self.accept_rate, "accept_rate")
        gray = _check_finite_rate(self.gray_rate, "gray_rate")
        reject = _check_finite_rate(self.reject_rate, "reject_rate")
        total = accept + gray + reject
        if abs(total - 1.0) > 1e-3:
            raise TelemetryValidationError(
                f"baseline routing rates must sum to 1.0 (got {total:.6f})"
            )
        object.__setattr__(self, "accept_rate", accept)
        object.__setattr__(self, "gray_rate", gray)
        object.__setattr__(self, "reject_rate", reject)
        if self.p95_latency_ms is not None:
            if isinstance(self.p95_latency_ms, bool) or not isinstance(self.p95_latency_ms, (int, float)):
                raise TelemetryValidationError("p95_latency_ms must be a positive finite number")
            p95 = float(self.p95_latency_ms)
            if not math.isfinite(p95) or p95 <= 0.0:
                raise TelemetryValidationError("p95_latency_ms must be > 0.0")
            object.__setattr__(self, "p95_latency_ms", p95)
        if self.expected_volume is not None:
            if isinstance(self.expected_volume, bool) or not isinstance(self.expected_volume, int) or self.expected_volume <= 0:
                raise TelemetryValidationError("expected_volume must be a positive integer")

    @classmethod
    def from_routing_spec(
        cls,
        spec: str,
        *,
        p95_latency_ms: float | None = None,
        expected_volume: int | None = None,
        expected_schema_version: str | None = None,
    ) -> "BaselineEnvelope":
        accept, gray, reject = parse_baseline_routing(spec)
        return cls(
            accept_rate=accept,
            gray_rate=gray,
            reject_rate=reject,
            p95_latency_ms=p95_latency_ms,
            expected_volume=expected_volume,
            expected_schema_version=expected_schema_version,
        )


@dataclass(frozen=True)
class TelemetryThresholds:
    """deterministic hard alert thresholds; hard gates never use ML."""

    max_routing_drift: float = 0.15
    max_error_rate: float = 0.05
    max_p95_ms: float | None = None
    max_corrupt_lines: int = 0
    expected_schema_version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_routing_drift",
            _check_finite_rate(self.max_routing_drift, "max_routing_drift"),
        )
        object.__setattr__(
            self,
            "max_error_rate",
            _check_finite_rate(self.max_error_rate, "max_error_rate"),
        )
        if self.max_p95_ms is not None:
            if isinstance(self.max_p95_ms, bool) or not isinstance(self.max_p95_ms, (int, float)):
                raise TelemetryValidationError("max_p95_ms must be a finite number >= 0")
            val = float(self.max_p95_ms)
            if not math.isfinite(val) or val < 0.0:
                raise TelemetryValidationError("max_p95_ms must be finite and >= 0")
            object.__setattr__(self, "max_p95_ms", val)
        if isinstance(self.max_corrupt_lines, bool) or not isinstance(self.max_corrupt_lines, int) or self.max_corrupt_lines < 0:
            raise TelemetryValidationError("max_corrupt_lines must be an integer >= 0")


@dataclass(frozen=True)
class TelemetryAlert:
    """one deterministic hard telemetry alert."""

    code: str
    severity: str
    message: str
    observed: Any
    threshold: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "observed": self.observed,
            "threshold": self.threshold,
        }


@dataclass(frozen=True)
class TelemetryEvaluation:
    """result of deterministic telemetry evaluation plus optional shadow triage."""

    ok: bool
    total_lines: int
    valid_count: int
    corrupt_count: int
    corrupt_lines: tuple[dict[str, Any], ...]
    routing: dict[str, Any]
    routing_deltas: dict[str, float]
    latency_ms: dict[str, float]
    error_count: int
    error_rate: float
    schema_versions: dict[str, int]
    providers: dict[str, int]
    alerts: tuple[TelemetryAlert, ...]
    features: dict[str, float]
    shadow_triage: ShadowTriageResult | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "total_lines": self.total_lines,
            "valid_count": self.valid_count,
            "corrupt_count": self.corrupt_count,
            "corrupt_lines": list(self.corrupt_lines),
            "routing": dict(self.routing),
            "routing_deltas": dict(self.routing_deltas),
            "latency_ms": dict(self.latency_ms),
            "error_count": self.error_count,
            "error_rate": self.error_rate,
            "schema_versions": dict(self.schema_versions),
            "providers": dict(self.providers),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "features": dict(self.features),
        }
        if self.shadow_triage is not None:
            payload["shadow_triage"] = self.shadow_triage.to_dict()
        return payload


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low_idx = int(math.floor(rank))
    high_idx = int(math.ceil(rank))
    if low_idx == high_idx:
        return float(sorted_values[low_idx])
    weight = rank - low_idx
    return float(sorted_values[low_idx] * (1.0 - weight) + sorted_values[high_idx] * weight)


def evaluate_telemetry(
    records: Sequence[TelemetryRecord],
    *,
    corrupt_lines: Sequence[Mapping[str, Any]] = (),
    baseline: BaselineEnvelope | None = None,
    thresholds: TelemetryThresholds | None = None,
    shadow_triager: ShadowTelemetryTriager | None = None,
) -> TelemetryEvaluation:
    """evaluate telemetry records with 100% deterministic hard alerts.

    Hard gates never use ML and never fail open on empty or corrupt input.
    When shadow_triager is supplied, its advisory shadow_triage output is
    logged alongside deterministic alerts and never overrides ok or alerts.
    """

    cfg = thresholds or TelemetryThresholds()
    valid_count = len(records)
    corrupt_tuple = tuple(dict(item) for item in corrupt_lines)
    corrupt_count = len(corrupt_tuple)
    total_lines = valid_count + corrupt_count

    alerts: list[TelemetryAlert] = []

    if corrupt_count > cfg.max_corrupt_lines:
        alerts.append(
            TelemetryAlert(
                code="corrupt_input",
                severity="critical",
                message=(
                    f"encountered {corrupt_count} corrupt telemetry line(s), "
                    f"exceeding max_corrupt_lines={cfg.max_corrupt_lines}"
                ),
                observed=corrupt_count,
                threshold=cfg.max_corrupt_lines,
            )
        )

    if valid_count == 0:
        alerts.append(
            TelemetryAlert(
                code="empty_input",
                severity="critical",
                message="no valid telemetry records to evaluate (hard gate fails closed)",
                observed=0,
                threshold=1,
            )
        )

    band_counts = Counter(r.band for r in records)
    accept_count = band_counts.get("accept", 0)
    gray_count = band_counts.get("gray", 0)
    reject_count = band_counts.get("reject", 0)

    if valid_count > 0:
        accept_rate = accept_count / valid_count
        gray_rate = gray_count / valid_count
        reject_rate = reject_count / valid_count
    else:
        accept_rate = 0.0
        gray_rate = 0.0
        reject_rate = 0.0

    routing = {
        "accept_count": accept_count,
        "gray_count": gray_count,
        "reject_count": reject_count,
        "accept_rate": round(accept_rate, 6),
        "gray_rate": round(gray_rate, 6),
        "reject_rate": round(reject_rate, 6),
    }

    routing_deltas: dict[str, float] = {}
    if baseline is not None and valid_count > 0:
        accept_delta = accept_rate - baseline.accept_rate
        gray_delta = gray_rate - baseline.gray_rate
        reject_delta = reject_rate - baseline.reject_rate
        max_abs_delta = max(abs(accept_delta), abs(gray_delta), abs(reject_delta))
        routing_deltas = {
            "accept_rate_delta": round(accept_delta, 6),
            "gray_rate_delta": round(gray_delta, 6),
            "reject_rate_delta": round(reject_delta, 6),
            "max_abs_delta": round(max_abs_delta, 6),
        }
        if max_abs_delta > cfg.max_routing_drift:
            alerts.append(
                TelemetryAlert(
                    code="routing_drift",
                    severity="critical",
                    message=(
                        f"routing distribution drift {max_abs_delta:.4f} exceeds "
                        f"max_routing_drift={cfg.max_routing_drift:.4f}"
                    ),
                    observed=round(max_abs_delta, 6),
                    threshold=cfg.max_routing_drift,
                )
            )
    else:
        accept_delta = 0.0
        gray_delta = 0.0
        reject_delta = 0.0

    latencies = sorted(r.latency_ms for r in records)
    p50 = _percentile(latencies, 50.0)
    p95 = _percentile(latencies, 95.0)
    p99 = _percentile(latencies, 99.0)
    mean_latency = (sum(latencies) / valid_count) if valid_count > 0 else 0.0
    max_latency = latencies[-1] if latencies else 0.0

    latency_ms = {
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "p99": round(p99, 4),
        "mean": round(mean_latency, 4),
        "max": round(max_latency, 4),
    }

    if valid_count > 0 and cfg.max_p95_ms is not None and p95 > cfg.max_p95_ms:
        alerts.append(
            TelemetryAlert(
                code="latency_spike",
                severity="critical",
                message=(
                    f"p95 latency {p95:.2f} ms exceeds max_p95_ms={cfg.max_p95_ms:.2f} ms"
                ),
                observed=round(p95, 4),
                threshold=cfg.max_p95_ms,
            )
        )

    error_count = sum(1 for r in records if r.error_code is not None)
    error_rate = (error_count / valid_count) if valid_count > 0 else 0.0
    if valid_count > 0 and error_rate > cfg.max_error_rate:
        alerts.append(
            TelemetryAlert(
                code="error_spike",
                severity="critical",
                message=(
                    f"error rate {error_rate:.4f} exceeds "
                    f"max_error_rate={cfg.max_error_rate:.4f}"
                ),
                observed=round(error_rate, 6),
                threshold=cfg.max_error_rate,
            )
        )

    schema_versions = dict(sorted(Counter(r.schema_version for r in records).items()))
    providers = dict(sorted(Counter(r.provider for r in records).items()))

    expected_schema = cfg.expected_schema_version
    if expected_schema is None and baseline is not None:
        expected_schema = baseline.expected_schema_version
    if expected_schema is not None and valid_count > 0:
        mismatched = sorted(v for v in schema_versions if v != expected_schema)
        if mismatched:
            alerts.append(
                TelemetryAlert(
                    code="schema_mismatch",
                    severity="critical",
                    message=(
                        f"unexpected schema_version values {mismatched}; "
                        f"expected {expected_schema!r}"
                    ),
                    observed=mismatched,
                    threshold=expected_schema,
                )
            )
    elif len(schema_versions) > 1:
        alerts.append(
            TelemetryAlert(
                code="schema_mismatch",
                severity="critical",
                message=(
                    f"mixed schema_version values in batch: {sorted(schema_versions)}"
                ),
                observed=sorted(schema_versions),
                threshold="single schema_version",
            )
        )

    ref_p95 = (
        baseline.p95_latency_ms
        if baseline is not None and baseline.p95_latency_ms is not None
        else cfg.max_p95_ms
    )
    if ref_p95 is not None and ref_p95 > 0.0 and valid_count > 0:
        p95_latency_ratio = p95 / ref_p95
    else:
        p95_latency_ratio = 1.0 if valid_count > 0 else 0.0

    if baseline is not None and baseline.expected_volume is not None:
        volume_ratio = valid_count / baseline.expected_volume
    else:
        volume_ratio = 1.0 if valid_count > 0 else 0.0

    features = {
        "accept_rate_delta": round(accept_delta, 6),
        "gray_rate_delta": round(gray_delta, 6),
        "reject_rate_delta": round(reject_delta, 6),
        "p95_latency_ratio": round(p95_latency_ratio, 6),
        "error_rate": round(error_rate, 6),
        "volume_ratio": round(volume_ratio, 6),
    }

    # hard gate verdict is fixed before optional additive shadow triage runs.
    deterministic_alerts = tuple(alerts)
    deterministic_ok = len(deterministic_alerts) == 0

    shadow_result: ShadowTriageResult | None = None
    if shadow_triager is not None:
        shadow_result = shadow_triager.triage(features)

    return TelemetryEvaluation(
        ok=deterministic_ok,
        total_lines=total_lines,
        valid_count=valid_count,
        corrupt_count=corrupt_count,
        corrupt_lines=corrupt_tuple,
        routing=routing,
        routing_deltas=routing_deltas,
        latency_ms=latency_ms,
        error_count=error_count,
        error_rate=round(error_rate, 6),
        schema_versions=schema_versions,
        providers=providers,
        alerts=deterministic_alerts,
        features=features,
        shadow_triage=shadow_result,
    )


def evaluate_telemetry_file(
    path: str | Path,
    *,
    baseline: BaselineEnvelope | None = None,
    thresholds: TelemetryThresholds | None = None,
    shadow_triager: ShadowTelemetryTriager | None = None,
) -> TelemetryEvaluation:
    """load a telemetry JSONL file and run deterministic evaluation."""

    records, corrupt = parse_telemetry_jsonl(path)
    return evaluate_telemetry(
        records,
        corrupt_lines=corrupt,
        baseline=baseline,
        thresholds=thresholds,
        shadow_triager=shadow_triager,
    )
