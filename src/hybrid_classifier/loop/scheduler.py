"""outer multi-classifier scheduler with fairness aging and per-classifier failure isolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from hybrid_classifier.loop.governor import GovernorDecision, ResourceGovernor
from hybrid_classifier.loop.tracks import TrackCState


@dataclass
class ClassifierJobSpec:
    """per-classifier scheduling metadata tracked by MultiClassifierScheduler."""

    classifier: str
    dataset_version: int
    last_trained_dataset_version: int = 0
    track_c_state: TrackCState = "idle"
    rate_per_hour: float = 0.0
    current_metric: float = 0.0
    target_metric: float = 0.85
    waiting_cycles: int = 0
    consecutive_failures: int = 0


@dataclass(frozen=True)
class ScheduledSlot:
    """one prioritized classifier slot chosen for a scheduler cycle."""

    classifier: str
    priority_score: float
    reasons: tuple[str, ...]
    waiting_cycles: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier,
            "priority_score": self.priority_score,
            "reasons": list(self.reasons),
            "waiting_cycles": self.waiting_cycles,
        }


@dataclass(frozen=True)
class SchedulerCycleReport:
    """summary of one multi-classifier scheduling cycle."""

    executed: tuple[str, ...]
    skipped: dict[str, str]
    failed: dict[str, str]
    deferred_by_governor: tuple[str, ...]
    ordered_slots: tuple[ScheduledSlot, ...]
    governor_decision: GovernorDecision | None = None
    governor_action: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed": list(self.executed),
            "skipped": dict(self.skipped),
            "failed": dict(self.failed),
            "deferred_by_governor": list(self.deferred_by_governor),
            "ordered_slots": [s.to_dict() for s in self.ordered_slots],
            "governor_decision": (
                None if self.governor_decision is None else self.governor_decision.to_dict()
            ),
            "governor_action": self.governor_action,
        }


class MultiClassifierScheduler:
    """schedules N classifiers side-by-side with fresh-data priority, aging fairness, and isolation."""

    def __init__(
        self,
        jobs: Sequence[ClassifierJobSpec] = (),
        *,
        fresh_data_bonus: float = 2.0,
        aging_weight: float = 0.5,
        max_starvation_cycles: int = 3,
        skip_unchanged: bool = True,
    ) -> None:
        if max_starvation_cycles < 1:
            raise ValueError("max_starvation_cycles must be >= 1")
        self.fresh_data_bonus = float(fresh_data_bonus)
        self.aging_weight = float(aging_weight)
        self.max_starvation_cycles = int(max_starvation_cycles)
        self.skip_unchanged = bool(skip_unchanged)
        self._jobs: dict[str, ClassifierJobSpec] = {}
        for job in jobs:
            self.register(job)

    def register(self, job: ClassifierJobSpec) -> None:
        if not job.classifier:
            raise ValueError("classifier must be non-empty")
        self._jobs[job.classifier] = job

    def get(self, classifier: str) -> ClassifierJobSpec:
        return self._jobs[classifier]

    def _score_job(self, job: ClassifierJobSpec) -> ScheduledSlot:
        reasons: list[str] = []
        score = 0.0
        has_fresh = job.dataset_version > job.last_trained_dataset_version
        if has_fresh:
            score += self.fresh_data_bonus
            reasons.append(
                f"fresh dataset_v{job.dataset_version} (last trained v{job.last_trained_dataset_version})"
            )
        if job.rate_per_hour > 0.0:
            score += job.rate_per_hour
            reasons.append(f"rate_per_hour={job.rate_per_hour:.4f}")
        gap = max(0.0, job.target_metric - job.current_metric)
        if gap > 0.0:
            score += gap
            reasons.append(f"gap_to_target={gap:.4f}")
        if job.waiting_cycles > 0:
            aging = self.aging_weight * job.waiting_cycles
            score += aging
            reasons.append(f"aging_bonus={aging:.2f} (waited {job.waiting_cycles} cycles)")
        if job.waiting_cycles >= self.max_starvation_cycles:
            # hard anti-starvation guarantee: push overdue classifier to the front.
            score += 1000.0 + job.waiting_cycles
            reasons.append("starvation_guard_triggered")
        return ScheduledSlot(
            classifier=job.classifier,
            priority_score=round(score, 6),
            reasons=tuple(reasons),
            waiting_cycles=job.waiting_cycles,
        )

    def plan_cycle(
        self,
        *,
        max_slots: int | None = None,
    ) -> tuple[list[ScheduledSlot], dict[str, str]]:
        """rank eligible classifiers and return (ordered_slots, skipped_reasons)."""

        skipped: dict[str, str] = {}
        eligible: list[ScheduledSlot] = []
        for name in sorted(self._jobs):
            job = self._jobs[name]
            if job.track_c_state == "paused_for_debug":
                skipped[name] = "paused_for_debug"
                continue
            has_fresh = job.dataset_version > job.last_trained_dataset_version
            below_target = job.current_metric < job.target_metric
            if self.skip_unchanged and not has_fresh and not below_target:
                skipped[name] = "unchanged_and_at_target"
                continue
            eligible.append(self._score_job(job))

        eligible.sort(key=lambda s: (-s.priority_score, s.classifier))
        if max_slots is not None:
            return eligible[: max(0, int(max_slots))], skipped
        return eligible, skipped

    def run_cycle(
        self,
        worker_fn: Callable[[ClassifierJobSpec], Any],
        *,
        governor: ResourceGovernor | None = None,
        max_slots: int | None = None,
    ) -> SchedulerCycleReport:
        """execute one prioritized cycle with governor backpressure and failure isolation."""

        all_slots, skipped = self.plan_cycle(max_slots=None)
        requested = len(all_slots) if max_slots is None else min(len(all_slots), max(0, int(max_slots)))

        gov_decision: GovernorDecision | None = None
        if governor is not None and requested > 0:
            gov_decision = governor.assess(requested_workers=requested, stage="scheduler")
            if not gov_decision.allowed or gov_decision.recommended_workers <= 0:
                deferred = tuple(s.classifier for s in all_slots)
                for slot in all_slots:
                    self._jobs[slot.classifier].waiting_cycles += 1
                return SchedulerCycleReport(
                    executed=(),
                    skipped=skipped,
                    failed={},
                    deferred_by_governor=deferred,
                    ordered_slots=tuple(all_slots),
                    governor_decision=gov_decision,
                    governor_action=None if gov_decision is None else gov_decision.action,
                )
            dispatch_limit = min(requested, gov_decision.recommended_workers)
        else:
            dispatch_limit = requested

        to_run = all_slots[:dispatch_limit]
        deferred_slots = all_slots[dispatch_limit:]

        executed: list[str] = []
        failed: dict[str, str] = {}
        for slot in to_run:
            job = self._jobs[slot.classifier]
            try:
                worker_fn(job)
                job.waiting_cycles = 0
                job.consecutive_failures = 0
                executed.append(job.classifier)
            except Exception as exc:
                job.waiting_cycles = 0
                job.consecutive_failures += 1
                failed[job.classifier] = f"{type(exc).__name__}: {exc}"

        for slot in deferred_slots:
            self._jobs[slot.classifier].waiting_cycles += 1

        return SchedulerCycleReport(
            executed=tuple(executed),
            skipped=skipped,
            failed=failed,
            deferred_by_governor=tuple(s.classifier for s in deferred_slots),
            ordered_slots=tuple(all_slots),
            governor_decision=gov_decision,
            governor_action=None if gov_decision is None else gov_decision.action,
        )
