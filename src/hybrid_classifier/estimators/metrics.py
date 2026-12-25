"""evaluation metrics for estimator mode: mae, rmse, r2, and escalation rate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True)
class EstimatorMetrics:
    """held-out estimator metrics for one profile.

    mae, rmse, and r2 are computed on the final served value (Judge value when a
    verdict supplied one, otherwise the local estimate). local_mae is the mae of
    the local estimate alone, so the Judge contribution is visible. escalation_rate
    is the share of items placed in the uncertainty gray zone.
    """

    classifier: str
    profile: str
    preset: str
    items: int
    mae: float
    rmse: float
    r2: float
    local_mae: float
    escalation_rate: float
    judge_calls: int
    interval_coverage: float
    bucket_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_estimator_metrics(
    *,
    classifier: str,
    profile: str,
    preset: str,
    gold: Sequence[float],
    final: Sequence[float],
    local: Sequence[float],
    escalated: Sequence[bool],
    covered: Sequence[bool],
    judge_calls: int,
    bucket_hits: Sequence[bool] | None = None,
) -> EstimatorMetrics:
    n = len(gold)
    if not (len(final) == len(local) == len(escalated) == len(covered) == n):
        raise ValueError("estimator metric inputs must have equal length")
    if n == 0:
        return EstimatorMetrics(
            classifier=classifier,
            profile=profile,
            preset=preset,
            items=0,
            mae=0.0,
            rmse=0.0,
            r2=0.0,
            local_mae=0.0,
            escalation_rate=0.0,
            judge_calls=judge_calls,
            interval_coverage=0.0,
            bucket_accuracy=None,
        )
    errors = [f - g for f, g in zip(final, gold)]
    mae = sum(abs(e) for e in errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    local_mae = sum(abs(p - g) for p, g in zip(local, gold)) / n
    mean_gold = sum(gold) / n
    ss_tot = sum((g - mean_gold) ** 2 for g in gold)
    ss_res = sum(e * e for e in errors)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    bucket_accuracy = (
        round(sum(1 for h in bucket_hits if h) / n, 4) if bucket_hits is not None else None
    )
    return EstimatorMetrics(
        classifier=classifier,
        profile=profile,
        preset=preset,
        items=n,
        mae=round(mae, 6),
        rmse=round(rmse, 6),
        r2=round(r2, 6),
        local_mae=round(local_mae, 6),
        escalation_rate=round(sum(1 for e in escalated if e) / n, 4),
        judge_calls=judge_calls,
        interval_coverage=round(sum(1 for c in covered if c) / n, 4),
        bucket_accuracy=bucket_accuracy,
    )
