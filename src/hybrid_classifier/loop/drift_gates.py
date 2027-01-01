"""deterministic drift floor gates for the collate barrier.

Every check is an exact rule, never a learned model. Missing inputs fail
explicitly (missing_slice, missing_lineage, missing_history) instead of
passing silently.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

CheckStatus = Literal["pass", "fail"]


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class SliceGateSpec:
    """named slice gate: slice metric delta versus the champion must be >= min_delta."""

    name: str
    metric: str
    min_delta: float

    def __post_init__(self) -> None:
        if not self.name or not self.metric:
            raise ValueError("slice gate name and metric must be non-empty")
        if not _finite(self.min_delta):
            raise ValueError("slice gate min_delta must be finite")

    @classmethod
    def parse(cls, text: str) -> "SliceGateSpec":
        """parse NAME:METRIC:MIN_DELTA."""

        parts = text.split(":")
        if len(parts) != 3:
            raise ValueError(f"slice gate must be NAME:METRIC:MIN_DELTA, got {text!r}")
        name, metric, delta = (p.strip() for p in parts)
        try:
            value = float(delta)
        except ValueError as exc:
            raise ValueError(f"slice gate min_delta must be a number, got {delta!r}") from exc
        return cls(name=name, metric=metric, min_delta=value)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "metric": self.metric, "min_delta": self.min_delta}


@dataclass(frozen=True)
class RoutingEnvelope:
    """allowed [low, high] bounds for accept, gray, and reject routing rates."""

    accept: tuple[float, float] | None = None
    gray: tuple[float, float] | None = None
    reject: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("accept", "gray", "reject"):
            bounds = getattr(self, name)
            if bounds is None:
                continue
            if len(bounds) != 2 or not all(_finite(b) for b in bounds):
                raise ValueError(f"routing envelope {name} must be two finite bounds")
            if not 0.0 <= bounds[0] <= bounds[1] <= 1.0:
                raise ValueError(f"routing envelope {name} must satisfy 0 <= low <= high <= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            name: None if getattr(self, name) is None else list(getattr(self, name))
            for name in ("accept", "gray", "reject")
        }


@dataclass(frozen=True)
class DriftGateConfig:
    """configuration for the deterministic drift floor gates.

    Stance: these gates block promotion, so they fail closed on missing
    evidence, preferring to hold a candidate (paused_for_debug) over
    promoting on incomplete data.
    """

    min_holdout_metric: float | None = None
    holdout_metric: str = "micro_f1"
    max_step_delta: float | None = None
    flip_flop_window: int = 3
    routing_envelope: RoutingEnvelope | None = None
    slice_gates: tuple[SliceGateSpec, ...] = ()
    require_lineage_join: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "slice_gates", tuple(self.slice_gates))
        if self.flip_flop_window < 3:
            raise ValueError("flip_flop_window must be >= 3")
        if self.max_step_delta is not None and (
            not _finite(self.max_step_delta) or self.max_step_delta < 0.0
        ):
            raise ValueError("max_step_delta must be a finite value >= 0")
        if self.min_holdout_metric is not None and not _finite(self.min_holdout_metric):
            raise ValueError("min_holdout_metric must be finite")


@dataclass(frozen=True)
class GateCheck:
    """one explicit gate result."""

    name: str
    status: CheckStatus
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class DriftGateReport:
    """all gate checks plus the overall pass flag."""

    passed: bool
    checks: tuple[GateCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": [c.to_dict() for c in self.checks]}

    def failed_checks(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if c.status == "fail")


def _sign(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


def _check_holdout_floor(config: DriftGateConfig, metrics: Mapping[str, float] | None) -> GateCheck:
    name = "holdout_floor"
    if config.min_holdout_metric is None:
        return GateCheck(name, "pass", "no holdout floor configured")
    if metrics is None or config.holdout_metric not in metrics:
        return GateCheck(
            name, "fail", f"missing_metric: frozen holdout metric {config.holdout_metric!r} absent"
        )
    value = metrics[config.holdout_metric]
    if not _finite(value):
        return GateCheck(name, "fail", "holdout metric is not finite")
    ok = float(value) >= config.min_holdout_metric
    return GateCheck(
        name,
        "pass" if ok else "fail",
        f"{config.holdout_metric}={float(value):.6f} "
        f"{'>=' if ok else '<'} floor {config.min_holdout_metric:.6f}",
        {"value": float(value), "floor": config.min_holdout_metric},
    )


def _check_step_delta(config: DriftGateConfig, history: Sequence[float] | None) -> GateCheck:
    name = "max_step_delta"
    if config.max_step_delta is None:
        return GateCheck(name, "pass", "no max step delta configured")
    if history is None or len(history) < 2:
        return GateCheck(name, "fail", "missing_history: need at least two values for a step delta")
    if not all(_finite(v) for v in history):
        return GateCheck(name, "fail", "history contains non-finite values")
    steps = [abs(float(b) - float(a)) for a, b in zip(history, history[1:])]
    step = max(steps)
    ok = step <= config.max_step_delta
    return GateCheck(
        name,
        "pass" if ok else "fail",
        f"step={step:.6f} {'<=' if ok else '>'} max_step_delta {config.max_step_delta:.6f}",
        {"step": step, "max_step_delta": config.max_step_delta},
    )


def _check_flip_flop(config: DriftGateConfig, history: Sequence[float] | None) -> GateCheck:
    name = "flip_flop"
    window = config.flip_flop_window
    if history is None:
        return GateCheck(name, "pass", "no history supplied; flip-flop check not applicable")
    if len(history) < window + 1:
        return GateCheck(
            name, "fail", f"missing_history: need at least {window + 1} values for flip-flop check"
        )
    if not all(_finite(v) for v in history):
        return GateCheck(name, "fail", "history contains non-finite values")
    tail = [float(v) for v in history[-(window + 1):]]
    signs = [_sign(b - a) for a, b in zip(tail, tail[1:])]
    oscillating = all(s != 0 for s in signs) and all(
        signs[i] != signs[i + 1] for i in range(len(signs) - 1)
    )
    return GateCheck(
        name,
        "fail" if oscillating else "pass",
        "flip-flop oscillation detected" if oscillating else "no flip-flop oscillation",
        {"signs": signs, "window": window},
    )


def _check_routing(
    config: DriftGateConfig, routing_rates: Mapping[str, float] | None
) -> GateCheck:
    name = "routing_envelope"
    env = config.routing_envelope
    if env is None:
        return GateCheck(name, "pass", "no routing envelope configured")
    if routing_rates is None:
        return GateCheck(name, "fail", "missing_routing: routing rates absent")
    problems: list[str] = []
    detail: dict[str, Any] = {}
    for key in ("accept", "gray", "reject"):
        bounds = getattr(env, key)
        if bounds is None:
            continue
        if key not in routing_rates or not _finite(routing_rates[key]):
            problems.append(f"missing_routing: {key} rate absent")
            continue
        rate = float(routing_rates[key])
        detail[key] = rate
        if not bounds[0] <= rate <= bounds[1]:
            problems.append(f"{key} rate {rate:.6f} outside [{bounds[0]:.6f}, {bounds[1]:.6f}]")
    if problems:
        return GateCheck(name, "fail", "; ".join(problems), detail)
    return GateCheck(name, "pass", "routing rates within envelope", detail)


def _check_slices(
    config: DriftGateConfig,
    slice_metrics: Mapping[str, Mapping[str, float]] | None,
    baseline_slice_metrics: Mapping[str, Mapping[str, float]] | None,
) -> list[GateCheck]:
    checks: list[GateCheck] = []
    for spec in config.slice_gates:
        name = f"slice_gate:{spec.name}"
        cand = None if slice_metrics is None else slice_metrics.get(spec.name)
        base = None if baseline_slice_metrics is None else baseline_slice_metrics.get(spec.name)
        if cand is None or spec.metric not in cand:
            checks.append(GateCheck(name, "fail", f"missing_slice: candidate slice {spec.name!r} metric {spec.metric!r} absent"))
            continue
        if base is None or spec.metric not in base:
            checks.append(GateCheck(name, "fail", f"missing_slice: baseline slice {spec.name!r} metric {spec.metric!r} absent"))
            continue
        if not _finite(cand[spec.metric]) or not _finite(base[spec.metric]):
            checks.append(GateCheck(name, "fail", "slice metric is not finite"))
            continue
        delta = float(cand[spec.metric]) - float(base[spec.metric])
        ok = delta >= spec.min_delta
        checks.append(
            GateCheck(
                name,
                "pass" if ok else "fail",
                f"delta={delta:.6f} {'>=' if ok else '<'} min_delta {spec.min_delta:.6f}",
                {"delta": delta, "min_delta": spec.min_delta, "metric": spec.metric},
            )
        )
    return checks


def _lineage_tuple(raw: Any) -> tuple[Any, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        keys = ("run_id", "artifact_version", "schema_version", "producer_loop")
        if any(k not in raw for k in keys):
            return None
        return tuple(raw[k] for k in keys)
    keys = ("run_id", "artifact_version", "schema_version", "producer_loop")
    if any(not hasattr(raw, k) for k in keys):
        return None
    return tuple(getattr(raw, k) for k in keys)


def _check_lineage(
    config: DriftGateConfig,
    wave: Any,
    admitted_shard_ids: Collection[str] | None = None,
) -> GateCheck:
    name = "lineage_join"
    if not config.require_lineage_join:
        return GateCheck(name, "pass", "lineage join not required")
    if wave is None:
        return GateCheck(name, "fail", "missing_lineage: wave manifest absent")
    wave_lineage = _lineage_tuple(getattr(wave, "lineage", None))
    if wave_lineage is None or not wave_lineage[0] or not wave_lineage[2] or not wave_lineage[3]:
        return GateCheck(name, "fail", "missing_lineage: wave lineage incomplete")
    problems: list[str] = []
    shards = getattr(wave, "shards", {}) or {}
    shard_ids = (
        getattr(wave, "expected_shard_ids", tuple(shards))
        if admitted_shard_ids is None
        else admitted_shard_ids
    )
    for shard_id in shard_ids:
        shard = shards.get(shard_id)
        if shard is None:
            if admitted_shard_ids is not None:
                problems.append(f"missing_lineage: admitted shard {shard_id} absent")
            continue
        lin = getattr(shard, "lineage", None)
        tup = _lineage_tuple(lin)
        if tup is None or not tup[0] or not tup[2] or not tup[3]:
            problems.append(f"missing_lineage: shard {shard_id}")
            continue
        if tup[2] != wave_lineage[2]:
            problems.append(f"schema_version mismatch on shard {shard_id}")
        if tup[1] != wave_lineage[1]:
            problems.append(f"artifact_version mismatch on shard {shard_id}")
        if getattr(lin, "wave_id", None) != getattr(wave, "wave_id", None):
            problems.append(f"wave_id mismatch on shard {shard_id}")
        parent = getattr(lin, "parent_run_id", None)
        if parent is not None and parent != wave_lineage[0]:
            problems.append(f"parent_run_id mismatch on shard {shard_id}")
    if problems:
        return GateCheck(name, "fail", "; ".join(problems))
    return GateCheck(name, "pass", "lineage joins across wave and shard manifests")


def evaluate_drift_gates(
    config: DriftGateConfig,
    *,
    holdout_metrics: Mapping[str, float] | None = None,
    history: Sequence[float] | None = None,
    routing_rates: Mapping[str, float] | None = None,
    slice_metrics: Mapping[str, Mapping[str, float]] | None = None,
    baseline_slice_metrics: Mapping[str, Mapping[str, float]] | None = None,
    wave: Any = None,
    admitted_shard_ids: Collection[str] | None = None,
) -> DriftGateReport:
    """run every deterministic floor gate and return explicit per-check records.

    admitted_shard_ids limits the lineage check to those shards. When omitted,
    every expected shard present in the wave is checked.
    """

    checks: list[GateCheck] = [
        _check_holdout_floor(config, holdout_metrics),
        _check_step_delta(config, history),
        _check_flip_flop(config, history),
        _check_routing(config, routing_rates),
    ]
    checks.extend(_check_slices(config, slice_metrics, baseline_slice_metrics))
    checks.append(_check_lineage(config, wave, admitted_shard_ids))
    return DriftGateReport(
        passed=all(c.status == "pass" for c in checks),
        checks=tuple(checks),
    )
