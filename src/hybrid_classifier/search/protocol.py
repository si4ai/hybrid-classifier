"""explicit protocol interfaces and typed records for parallel recipe search."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

Direction = Literal["max", "min"]


@dataclass(frozen=True)
class ObjectiveSpec:
    """one optimization objective with direction (max or min)."""

    metric: str
    direction: Direction = "max"

    def __post_init__(self) -> None:
        if not self.metric:
            raise ValueError("objective metric must be non-empty")
        if self.direction not in ("max", "min"):
            raise ValueError(f"unsupported objective direction {self.direction!r}; use max or min")

    def to_dict(self) -> dict[str, str]:
        return {"metric": self.metric, "direction": self.direction}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ObjectiveSpec":
        direction = str(raw.get("direction", "max"))
        if direction not in ("max", "min"):
            raise ValueError(f"unsupported objective direction {direction!r}")
        return cls(metric=str(raw["metric"]), direction=direction)  # type: ignore[arg-type]


DEFAULT_OBJECTIVES: tuple[ObjectiveSpec, ...] = (
    ObjectiveSpec(metric="micro_f1", direction="max"),
    ObjectiveSpec(metric="latency_ms", direction="min"),
    ObjectiveSpec(metric="gray_zone_rate", direction="min"),
    ObjectiveSpec(metric="judge_cost", direction="min"),
)


@dataclass(frozen=True)
class SearchSpace:
    """discrete recipe search space over encoders, heads, profiles, and hyperparams."""

    classifier: str
    encoders: tuple[dict[str, Any], ...]
    heads: tuple[dict[str, Any], ...]
    profiles: tuple[str, ...]
    hyperparams: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    objectives: tuple[ObjectiveSpec, ...] = DEFAULT_OBJECTIVES
    rungs: tuple[float, ...] = (0.25, 0.5, 1.0)
    eta: int = 2
    promotion_margin: float = 0.0
    confidence_level: float = 0.95
    bootstrap_resamples: int = 500

    def __post_init__(self) -> None:
        if not self.classifier:
            raise ValueError("search space classifier must be non-empty")
        if not self.encoders:
            raise ValueError("search space requires at least one encoder candidate")
        if not self.heads:
            raise ValueError("search space requires at least one head candidate")
        if not self.profiles:
            raise ValueError("search space requires at least one profile candidate")
        if not self.objectives:
            raise ValueError("search space requires at least one objective")
        if not self.rungs:
            raise ValueError("search space requires at least one rung fraction")
        prev = 0.0
        for frac in self.rungs:
            if not (0.0 < frac <= 1.0):
                raise ValueError(f"rung fraction {frac} must be in (0.0, 1.0]")
            if frac <= prev:
                raise ValueError("rungs must be strictly increasing")
            prev = frac
        if self.eta < 2:
            raise ValueError("halving factor eta must be >= 2")
        if not (0.0 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must be in (0.0, 1.0)")
        if self.bootstrap_resamples < 10:
            raise ValueError("bootstrap_resamples must be >= 10")
        for key, vals in self.hyperparams.items():
            if not vals:
                raise ValueError(f"hyperparameter {key!r} must have at least one candidate value")

    def to_dict(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier,
            "encoders": [dict(e) for e in self.encoders],
            "heads": [dict(h) for h in self.heads],
            "profiles": list(self.profiles),
            "hyperparams": {k: list(v) for k, v in sorted(self.hyperparams.items())},
            "objectives": [o.to_dict() for o in self.objectives],
            "rungs": list(self.rungs),
            "eta": self.eta,
            "promotion_margin": self.promotion_margin,
            "confidence_level": self.confidence_level,
            "bootstrap_resamples": self.bootstrap_resamples,
        }

    def canonical_hash(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def config_fingerprint(
    *,
    encoder: Mapping[str, Any],
    head: Mapping[str, Any],
    profile: str,
    hyperparams: Mapping[str, Any],
) -> str:
    """stable short hash identifying one recipe configuration independent of rung."""

    payload = {
        "encoder": dict(encoder),
        "head": dict(head),
        "profile": profile,
        "hyperparams": dict(hyperparams),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class TrialSpec:
    """immutable specification for one search trial at a given fidelity rung."""

    trial_id: str
    config_key: str
    rung: int
    data_fraction: float
    encoder: dict[str, Any]
    head: dict[str, Any]
    profile: str
    hyperparams: dict[str, Any] = field(default_factory=dict)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "config_key": self.config_key,
            "rung": self.rung,
            "data_fraction": self.data_fraction,
            "encoder": dict(self.encoder),
            "head": dict(self.head),
            "profile": self.profile,
            "hyperparams": dict(self.hyperparams),
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TrialSpec":
        return cls(
            trial_id=str(raw["trial_id"]),
            config_key=str(raw["config_key"]),
            rung=int(raw.get("rung", 0)),
            data_fraction=float(raw.get("data_fraction", 1.0)),
            encoder=dict(raw.get("encoder", {})),
            head=dict(raw.get("head", {})),
            profile=str(raw.get("profile", "balanced")),
            hyperparams=dict(raw.get("hyperparams", {})),
            seed=int(raw.get("seed", 0)),
        )


@dataclass(frozen=True)
class ConfidenceInterval:
    """seeded bootstrap confidence interval for a scalar held-out metric."""

    metric: str
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    resamples: int
    n_items: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "estimate": round(self.estimate, 6),
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "confidence_level": self.confidence_level,
            "resamples": self.resamples,
            "n_items": self.n_items,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ConfidenceInterval":
        return cls(
            metric=str(raw["metric"]),
            estimate=float(raw["estimate"]),
            lower=float(raw["lower"]),
            upper=float(raw["upper"]),
            confidence_level=float(raw.get("confidence_level", 0.95)),
            resamples=int(raw.get("resamples", 0)),
            n_items=int(raw.get("n_items", 0)),
        )


@dataclass(frozen=True)
class TrialResult:
    """env-stamped result of executing one search trial (never stores raw payloads)."""

    trial_id: str
    config_key: str
    env_id: str
    host_class: str
    rung: int
    data_fraction: float
    status: Literal["ok", "failed"]
    metrics: dict[str, float] = field(default_factory=dict)
    ci: dict[str, ConfidenceInterval] = field(default_factory=dict)
    per_item_outcomes: tuple[float, ...] = ()
    resource_snapshot: dict[str, Any] = field(default_factory=dict)
    spec: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    calibration: dict[str, Any] = field(default_factory=dict)
    error_signature: dict[str, Any] = field(default_factory=dict)
    profile_metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_telemetry_record(self) -> dict[str, Any]:
        """serialize as an env-stamped telemetry record with no raw item payloads."""

        rec: dict[str, Any] = {
            "record_kind": "search_trial",
            "trial_id": self.trial_id,
            "config_key": self.config_key,
            "env_id": self.env_id,
            "host_class": self.host_class,
            "rung": self.rung,
            "data_fraction": self.data_fraction,
            "status": self.status,
            "metrics": {k: round(float(v), 6) for k, v in sorted(self.metrics.items())},
            "ci": {k: v.to_dict() for k, v in sorted(self.ci.items())},
            "resource_snapshot": dict(self.resource_snapshot),
            "spec": dict(self.spec),
            "error": self.error,
        }
        if self.calibration:
            rec["calibration"] = dict(self.calibration)
        if self.error_signature:
            rec["error_signature"] = dict(self.error_signature)
        if self.profile_metrics:
            rec["profile_metrics"] = {
                str(p): {str(k): round(float(v), 6) for k, v in sorted(m.items())}
                for p, m in sorted(self.profile_metrics.items())
            }
        return rec

    def to_dict(self) -> dict[str, Any]:
        return self.to_telemetry_record()

    @classmethod
    def from_telemetry_record(cls, raw: Mapping[str, Any]) -> "TrialResult":
        raw_ci = raw.get("ci", {})
        ci_map = {
            str(k): ConfidenceInterval.from_dict(v)
            for k, v in raw_ci.items()
            if isinstance(v, Mapping)
        }
        status_raw = str(raw.get("status", "ok"))
        status: Literal["ok", "failed"] = "failed" if status_raw == "failed" else "ok"
        return cls(
            trial_id=str(raw["trial_id"]),
            config_key=str(raw.get("config_key", raw["trial_id"])),
            env_id=str(raw.get("env_id", "env-default")),
            host_class=str(raw.get("host_class", "unknown")),
            rung=int(raw.get("rung", 0)),
            data_fraction=float(raw.get("data_fraction", 1.0)),
            status=status,
            metrics={str(k): float(v) for k, v in dict(raw.get("metrics", {})).items()},
            ci=ci_map,
            per_item_outcomes=(),
            resource_snapshot=dict(raw.get("resource_snapshot", {})),
            spec=dict(raw.get("spec", {})),
            error=None if raw.get("error") is None else str(raw["error"]),
            calibration=dict(raw.get("calibration", {})) if isinstance(raw.get("calibration"), Mapping) else {},
            error_signature=dict(raw.get("error_signature", {})) if isinstance(raw.get("error_signature"), Mapping) else {},
            profile_metrics={
                str(p): {str(k): float(v) for k, v in dict(m).items()}
                for p, m in dict(raw.get("profile_metrics", {})).items()
                if isinstance(m, Mapping)
            }
            if isinstance(raw.get("profile_metrics"), Mapping)
            else {},
        )


@dataclass(frozen=True)
class ParetoPoint:
    """one trial placed on or behind the multi-objective pareto frontier."""

    trial_id: str
    config_key: str
    env_id: str
    host_class: str
    objectives: dict[str, float]
    dominated_by: int
    is_frontier: bool
    rank: int
    spec: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "config_key": self.config_key,
            "env_id": self.env_id,
            "host_class": self.host_class,
            "objectives": {k: round(float(v), 6) for k, v in sorted(self.objectives.items())},
            "dominated_by": self.dominated_by,
            "is_frontier": self.is_frontier,
            "rank": self.rank,
            "spec": dict(self.spec),
        }


@dataclass(frozen=True)
class PromotionDecision:
    """challenger-vs-incumbent gate verdict with bootstrap CI lower-bound check."""

    promote: bool
    challenger_id: str
    incumbent_id: str | None
    metric: str
    delta_estimate: float
    delta_lower: float
    delta_upper: float
    margin: float
    confidence_level: float
    preferred_error: str
    rationale: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "promote": self.promote,
            "challenger_id": self.challenger_id,
            "incumbent_id": self.incumbent_id,
            "metric": self.metric,
            "delta_estimate": round(self.delta_estimate, 6),
            "delta_lower": round(self.delta_lower, 6),
            "delta_upper": round(self.delta_upper, 6),
            "margin": round(self.margin, 6),
            "confidence_level": self.confidence_level,
            "preferred_error": self.preferred_error,
            "rationale": self.rationale,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SearchReport:
    """full report emitted by a parallel search run."""

    strategy: str
    classifier: str
    env_id: str
    host_class: str
    seed: int
    total_trials: int
    completed_trials: int
    failed_trials: int
    trials: tuple[TrialResult, ...]
    pareto_frontier: tuple[ParetoPoint, ...]
    promotion: PromotionDecision | None
    resource_snapshot: dict[str, Any] = field(default_factory=dict)
    split_mode: str = "train_heldout"
    calibration_method: str = "none"
    test_evaluation: dict[str, Any] | None = None
    error_analysis: dict[str, Any] | None = None
    n_train: int | None = None
    n_val: int | None = None
    n_test: int | None = None
    n_deduped: int | None = None
    champion_artifact: dict[str, Any] | None = None
    promotion_split: str | None = None
    slice_breakdown: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "strategy": self.strategy,
            "classifier": self.classifier,
            "env_id": self.env_id,
            "host_class": self.host_class,
            "seed": self.seed,
            "split_mode": self.split_mode,
            "calibration_method": self.calibration_method,
            "total_trials": self.total_trials,
            "completed_trials": self.completed_trials,
            "failed_trials": self.failed_trials,
            "trials": [t.to_dict() for t in self.trials],
            "pareto_frontier": [p.to_dict() for p in self.pareto_frontier],
            "promotion": self.promotion.to_dict() if self.promotion is not None else None,
            "resource_snapshot": dict(self.resource_snapshot),
        }
        if self.n_train is not None:
            out["n_train"] = int(self.n_train)
        if self.n_val is not None:
            out["n_val"] = int(self.n_val)
        if self.n_test is not None:
            out["n_test"] = int(self.n_test)
        if self.n_deduped is not None:
            out["n_deduped"] = int(self.n_deduped)
        if self.test_evaluation is not None:
            out["test_evaluation"] = dict(self.test_evaluation)
        if self.error_analysis is not None:
            out["error_analysis"] = dict(self.error_analysis)
        if self.champion_artifact is not None:
            out["champion_artifact"] = dict(self.champion_artifact)
        if self.promotion_split is not None:
            out["promotion_split"] = self.promotion_split
        if self.slice_breakdown is not None:
            out["slice_breakdown"] = self.slice_breakdown
        return out


@runtime_checkable
class SearchStrategy(Protocol):
    """strategy interface planning single-stage or multi-fidelity recipe trials."""

    name: str

    def plan(self, space: SearchSpace, *, max_trials: int, seed: int) -> list[TrialSpec]: ...

    def next_rung(
        self,
        space: SearchSpace,
        previous: Sequence[TrialResult],
        *,
        seed: int,
    ) -> list[TrialSpec]: ...


class SearchStrategyRegistry:
    """registry mapping strategy names to fresh per-run SearchStrategy factories."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], SearchStrategy]] = {}

    def register_factory(self, name: str, factory: Callable[[], SearchStrategy]) -> None:
        """register a factory that builds a fresh per-run SearchStrategy instance."""

        if not name:
            raise ValueError("strategy name must be non-empty")
        if not callable(factory):
            raise TypeError(f"{factory!r} must be callable")
        self._factories[name] = factory

    def register(self, strategy: SearchStrategy) -> None:
        """register a strategy prototype; each get() returns an isolated copy."""

        if not isinstance(strategy, SearchStrategy):
            raise TypeError(f"{strategy!r} does not satisfy SearchStrategy protocol")
        prototype = strategy
        self._factories[strategy.name] = lambda proto=prototype: copy.deepcopy(proto)

    def get(self, name: str) -> SearchStrategy:
        """return a fresh isolated SearchStrategy instance safe for concurrent runs."""

        if name not in self._factories:
            known = sorted(self._factories)
            raise KeyError(f"unknown search strategy {name!r}; expected one of {known}")
        return self._factories[name]()

    def has(self, name: str) -> bool:
        return name in self._factories

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


def default_search_registry() -> SearchStrategyRegistry:
    """build a registry pre-populated with fresh per-run builtin search strategy factories."""

    from hybrid_classifier.search.bandit import BanditStrategy
    from hybrid_classifier.search.bayesian import BayesianStrategy
    from hybrid_classifier.search.evolutionary import EvolutionaryStrategy
    from hybrid_classifier.search.grid import GridStrategy
    from hybrid_classifier.search.halving import SuccessiveHalvingStrategy
    from hybrid_classifier.search.hyperband import HyperbandStrategy
    from hybrid_classifier.search.local_search import LocalSearchStrategy
    from hybrid_classifier.search.monte_carlo import MonteCarloStrategy

    reg = SearchStrategyRegistry()
    for name, factory in (
        ("monte_carlo", MonteCarloStrategy),
        ("halving", SuccessiveHalvingStrategy),
        ("grid", GridStrategy),
        ("hyperband", HyperbandStrategy),
        ("bayesian", BayesianStrategy),
        ("evolutionary", EvolutionaryStrategy),
        ("bandit", BanditStrategy),
        ("local_search", LocalSearchStrategy),
    ):
        reg.register_factory(name, factory)
    return reg


def get_search_strategy(name: str) -> SearchStrategy:
    """return a builtin search strategy by name."""

    return default_search_registry().get(name)
