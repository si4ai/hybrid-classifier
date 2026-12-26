"""explore-vs-exploit strategy allocator with exponential backoff and regime reset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

AllocationMode = Literal["exploit", "balanced", "explore"]
ResourceTier = Literal["tight", "normal", "burst"]

EXPLOIT_STRATEGIES: tuple[str, ...] = ("local_search", "bayesian")
BALANCED_STRATEGIES: tuple[str, ...] = (
    "halving",
    "bayesian",
    "bandit",
    "local_search",
    "monte_carlo",
)
ALL_STRATEGIES: tuple[str, ...] = (
    "halving",
    "bayesian",
    "bandit",
    "evolutionary",
    "hyperband",
    "monte_carlo",
    "grid",
    "local_search",
)


@dataclass
class StrategyBackoffState:
    """exponential backoff state for one search strategy or recipe family."""

    name: str
    wait_interval: int = 1
    cycles_until_eligible: int = 0
    consecutive_misses: int = 0
    total_runs: int = 0
    total_wins: int = 0
    last_gain_per_hour: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "wait_interval": self.wait_interval,
            "cycles_until_eligible": self.cycles_until_eligible,
            "consecutive_misses": self.consecutive_misses,
            "total_runs": self.total_runs,
            "total_wins": self.total_wins,
            "last_gain_per_hour": self.last_gain_per_hour,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StrategyBackoffState":
        return cls(
            name=str(raw["name"]),
            wait_interval=int(raw.get("wait_interval", 1)),
            cycles_until_eligible=int(raw.get("cycles_until_eligible", 0)),
            consecutive_misses=int(raw.get("consecutive_misses", 0)),
            total_runs=int(raw.get("total_runs", 0)),
            total_wins=int(raw.get("total_wins", 0)),
            last_gain_per_hour=float(raw.get("last_gain_per_hour", 0.0)),
        )


@dataclass(frozen=True)
class RegimeSnapshot:
    """dataset and feature regime descriptor used to trigger backoff resets."""

    dataset_version: int
    total_rows: int
    class_count: int = 0
    hard_negative_count: int = 0
    feature_signature: str = ""
    resume_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_version": self.dataset_version,
            "total_rows": self.total_rows,
            "class_count": self.class_count,
            "hard_negative_count": self.hard_negative_count,
            "feature_signature": self.feature_signature,
            "resume_count": self.resume_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RegimeSnapshot":
        return cls(
            dataset_version=int(raw["dataset_version"]),
            total_rows=int(raw["total_rows"]),
            class_count=int(raw.get("class_count", 0)),
            hard_negative_count=int(raw.get("hard_negative_count", 0)),
            feature_signature=str(raw.get("feature_signature", "")),
            resume_count=int(raw.get("resume_count", 0)),
        )


@dataclass(frozen=True)
class AllocationPlan:
    """per-cycle strategy selection and trial budget allocation."""

    mode: AllocationMode
    gap_to_target: float
    selected_strategies: tuple[str, ...]
    deferred_strategies: tuple[str, ...]
    trial_budget_by_strategy: dict[str, int]
    regime_reset_triggered: bool
    regime_reset_reasons: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "gap_to_target": self.gap_to_target,
            "selected_strategies": list(self.selected_strategies),
            "deferred_strategies": list(self.deferred_strategies),
            "trial_budget_by_strategy": dict(self.trial_budget_by_strategy),
            "regime_reset_triggered": self.regime_reset_triggered,
            "regime_reset_reasons": list(self.regime_reset_reasons),
            "reasons": list(self.reasons),
        }


class StrategyAllocator:
    """explore-vs-exploit strategy allocator with exponential backoff and regime reset.

    strategies that fail to improve top-K or add complementary coverage back off
    exponentially (1 -> 2 -> 4 -> 8 up to max_backoff) rather than being permanently
    pruned, and automatically reset to interval 1 whenever the dataset or feature
    regime changes meaningfully or a debug pause is resumed.
    """

    def __init__(
        self,
        strategies: Sequence[str] = ALL_STRATEGIES,
        *,
        max_backoff: int = 8,
        growth_reset_threshold: float = 0.20,
        exploit_gap_threshold: float = 0.02,
        explore_gap_threshold: float = 0.10,
    ) -> None:
        if not strategies:
            raise ValueError("strategies must be non-empty")
        if max_backoff < 1:
            raise ValueError("max_backoff must be >= 1")
        if growth_reset_threshold <= 0.0:
            raise ValueError("growth_reset_threshold must be > 0.0")
        self.strategies = tuple(dict.fromkeys(str(s) for s in strategies))
        self.max_backoff = int(max_backoff)
        self.growth_reset_threshold = float(growth_reset_threshold)
        self.exploit_gap_threshold = float(exploit_gap_threshold)
        self.explore_gap_threshold = float(explore_gap_threshold)
        self._states: dict[str, StrategyBackoffState] = {
            name: StrategyBackoffState(name=name) for name in self.strategies
        }
        self._baseline_regime: RegimeSnapshot | None = None

    def state_for(self, name: str) -> StrategyBackoffState:
        if name not in self._states:
            self._states[name] = StrategyBackoffState(name=name)
        return self._states[name]

    def reset_all_backoffs(self) -> None:
        """reset every strategy backoff interval back to 1 (immediately eligible)."""

        for st in self._states.values():
            st.wait_interval = 1
            st.cycles_until_eligible = 0
            st.consecutive_misses = 0

    def check_regime_reset(self, regime: RegimeSnapshot) -> tuple[bool, tuple[str, ...]]:
        """reset all backoffs if dataset growth, new classes/hard negatives, features, or resume occurred."""

        if self._baseline_regime is None:
            self._baseline_regime = regime
            return False, ()

        prev = self._baseline_regime
        reasons: list[str] = []
        if prev.total_rows > 0:
            growth = (regime.total_rows - prev.total_rows) / float(prev.total_rows)
            if growth >= self.growth_reset_threshold:
                reasons.append(
                    f"dataset rows grew by {growth:.1%} (>= {self.growth_reset_threshold:.0%})"
                )
        elif regime.total_rows > 0:
            reasons.append(f"dataset initialized with {regime.total_rows} rows")

        if regime.class_count > prev.class_count:
            reasons.append(f"class_count increased ({prev.class_count} -> {regime.class_count})")
        if regime.hard_negative_count > prev.hard_negative_count:
            reasons.append(
                f"hard_negative_count increased ({prev.hard_negative_count} -> {regime.hard_negative_count})"
            )
        if regime.feature_signature and regime.feature_signature != prev.feature_signature:
            reasons.append("feature_signature changed")
        if regime.resume_count > prev.resume_count:
            reasons.append(f"debug pause resumed ({prev.resume_count} -> {regime.resume_count})")

        if reasons:
            self.reset_all_backoffs()
            self._baseline_regime = regime
            return True, tuple(reasons)
        return False, ()

    def record_outcome(
        self,
        strategy_name: str,
        *,
        improved_top_k: bool,
        added_complementary: bool = False,
        gain_per_hour: float = 0.0,
    ) -> StrategyBackoffState:
        """record one cycle outcome; winners reset to 1, misses back off 1 -> 2 -> 4 -> 8."""

        st = self.state_for(strategy_name)
        st.total_runs += 1
        st.last_gain_per_hour = float(gain_per_hour)
        if improved_top_k or added_complementary:
            st.total_wins += 1
            st.consecutive_misses = 0
            st.wait_interval = 1
            st.cycles_until_eligible = 0
        else:
            st.consecutive_misses += 1
            if st.consecutive_misses == 1:
                st.wait_interval = min(self.max_backoff, 1)
            else:
                st.wait_interval = min(self.max_backoff, st.wait_interval * 2)
            st.cycles_until_eligible = st.wait_interval
        return st

    def _mode_for_gap(self, gap: float) -> AllocationMode:
        if gap <= self.exploit_gap_threshold:
            return "exploit"
        if gap >= self.explore_gap_threshold:
            return "explore"
        return "balanced"

    def _candidate_pool(self, mode: AllocationMode, resource_tier: ResourceTier) -> tuple[list[str], int]:
        if mode == "exploit":
            pool = [s for s in EXPLOIT_STRATEGIES if s in self._states]
            if not pool:
                pool = list(self.strategies[:2])
            cap = 1 if resource_tier == "tight" else 2
            return pool, cap
        if mode == "balanced":
            pool = [s for s in BALANCED_STRATEGIES if s in self._states]
            if not pool:
                pool = list(self.strategies)
            cap = {"tight": 2, "normal": 4, "burst": len(pool)}[resource_tier]
            return pool, cap
        # explore mode: widen across all strategies, prioritizing untried / least-run families.
        pool = list(self.strategies)
        pool.sort(key=lambda name: (self._states[name].total_runs, self._states[name].consecutive_misses))
        cap = {"tight": 2, "normal": 5, "burst": len(pool)}[resource_tier]
        return pool, cap

    def allocate(
        self,
        *,
        current_metric: float,
        target_metric: float,
        total_trial_budget: int,
        resource_tier: ResourceTier = "normal",
        regime: RegimeSnapshot | None = None,
        untried_families: Sequence[str] = (),
    ) -> AllocationPlan:
        """select strategies and split trial budget according to target gap, headroom, and backoff."""

        if total_trial_budget < 1:
            raise ValueError("total_trial_budget must be >= 1")

        reset_triggered = False
        reset_reasons: tuple[str, ...] = ()
        if regime is not None:
            reset_triggered, reset_reasons = self.check_regime_reset(regime)

        gap = round(target_metric - current_metric, 6)
        mode = self._mode_for_gap(gap)
        pool, max_strategies = self._candidate_pool(mode, resource_tier)

        eligible: list[str] = []
        deferred: list[str] = []
        for name in pool:
            st = self.state_for(name)
            if st.cycles_until_eligible <= 0:
                eligible.append(name)
            else:
                deferred.append(name)

        # advance backoff timers for deferred strategies so periodic probes always fire.
        for name in deferred:
            st = self.state_for(name)
            st.cycles_until_eligible = max(0, st.cycles_until_eligible - 1)

        reasons: list[str] = [
            f"mode={mode} (gap_to_target={gap:.4f}, resource_tier={resource_tier})"
        ]
        if untried_families and mode == "explore":
            reasons.append(f"prioritizing untried recipe families: {', '.join(untried_families)}")

        # never deadlock with zero strategies: probe the strategy closest to eligibility.
        if not eligible:
            fallback = min(
                pool,
                key=lambda n: (
                    self.state_for(n).cycles_until_eligible,
                    self.state_for(n).wait_interval,
                ),
            )
            eligible = [fallback]
            deferred = [n for n in deferred if n != fallback]
            reasons.append(f"all pool strategies backed off; probing {fallback}")

        selected = eligible[: max(1, min(max_strategies, total_trial_budget))]
        # distribute trial budget across selected strategies.
        base = total_trial_budget // len(selected)
        rem = total_trial_budget % len(selected)
        budgets: dict[str, int] = {}
        for idx, name in enumerate(selected):
            budgets[name] = base + (1 if idx < rem else 0)

        return AllocationPlan(
            mode=mode,
            gap_to_target=gap,
            selected_strategies=tuple(selected),
            deferred_strategies=tuple(deferred),
            trial_budget_by_strategy=budgets,
            regime_reset_triggered=reset_triggered,
            regime_reset_reasons=reset_reasons,
            reasons=tuple(reasons),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategies": list(self.strategies),
            "max_backoff": self.max_backoff,
            "growth_reset_threshold": self.growth_reset_threshold,
            "exploit_gap_threshold": self.exploit_gap_threshold,
            "explore_gap_threshold": self.explore_gap_threshold,
            "baseline_regime": (
                None if self._baseline_regime is None else self._baseline_regime.to_dict()
            ),
            "states": {k: v.to_dict() for k, v in self._states.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StrategyAllocator":
        alloc = cls(
            strategies=tuple(raw.get("strategies", ALL_STRATEGIES)),
            max_backoff=int(raw.get("max_backoff", 8)),
            growth_reset_threshold=float(raw.get("growth_reset_threshold", 0.20)),
            exploit_gap_threshold=float(raw.get("exploit_gap_threshold", 0.02)),
            explore_gap_threshold=float(raw.get("explore_gap_threshold", 0.10)),
        )
        if raw.get("baseline_regime") is not None:
            alloc._baseline_regime = RegimeSnapshot.from_dict(raw["baseline_regime"])
        for name, st_raw in dict(raw.get("states", {})).items():
            alloc._states[str(name)] = StrategyBackoffState.from_dict(st_raw)
        return alloc
