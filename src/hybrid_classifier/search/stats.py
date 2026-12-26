"""bootstrap confidence intervals, multi-objective pareto selection, and promotion gate.

filtering and selection tradeoffs:
- pareto frontier selection is recall-biased for candidate discovery: every non-dominated
  recipe across quality (e.g. micro_f1) and cost (latency_ms, gray_zone_rate, judge_cost)
  stays on the frontier. false positives on the frontier are cheap to review, while a
  false negative drops a genuinely better operating point.
- challenger-vs-incumbent promotion follows the classifier's configured operating
  profile. precision profiles (preferred_error="false_negative", precision-biased, the
  default) promote a challenger only when the lower bound of its seeded bootstrap
  confidence interval on the paired held-out delta is >= margin: a false positive
  promotion risks regressing production, whereas keeping the incumbent is safe.
  recall profiles (preferred_error="false_positive", recall-biased) promote when the
  upper bound is >= margin, preferring to try a possibly better challenger over
  discarding it on noise. balanced profiles (preferred_error="equal") use the point
  estimate.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from hybrid_classifier.search.protocol import (
    ConfidenceInterval,
    ObjectiveSpec,
    ParetoPoint,
    PromotionDecision,
    TrialResult,
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def bootstrap_ci(
    outcomes: Sequence[float],
    *,
    confidence_level: float = 0.95,
    resamples: int = 500,
    seed: int = 0,
    metric: str = "score",
) -> ConfidenceInterval:
    """deterministic seeded percentile bootstrap CI over held-out per-item outcomes."""

    if not outcomes:
        raise ValueError("outcomes must be non-empty")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be in (0.0, 1.0)")
    if resamples < 10:
        raise ValueError("resamples must be >= 10")

    vals = [float(x) for x in outcomes]
    n = len(vals)
    estimate = sum(vals) / n
    if n == 1:
        return ConfidenceInterval(
            metric=metric,
            estimate=estimate,
            lower=estimate,
            upper=estimate,
            confidence_level=confidence_level,
            resamples=resamples,
            n_items=1,
        )

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += vals[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    alpha = 1.0 - confidence_level
    return ConfidenceInterval(
        metric=metric,
        estimate=estimate,
        lower=_percentile(means, alpha / 2.0),
        upper=_percentile(means, 1.0 - alpha / 2.0),
        confidence_level=confidence_level,
        resamples=resamples,
        n_items=n,
    )


def paired_delta_ci(
    challenger_outcomes: Sequence[float],
    incumbent_outcomes: Sequence[float],
    *,
    confidence_level: float = 0.95,
    resamples: int = 500,
    seed: int = 0,
    metric: str = "delta",
) -> ConfidenceInterval:
    """seeded paired bootstrap CI over per-item (challenger - incumbent) deltas."""

    if len(challenger_outcomes) != len(incumbent_outcomes):
        raise ValueError("challenger_outcomes and incumbent_outcomes must have equal length")
    if not challenger_outcomes:
        raise ValueError("outcomes must be non-empty")
    deltas = [float(c) - float(i) for c, i in zip(challenger_outcomes, incumbent_outcomes)]
    return bootstrap_ci(
        deltas,
        confidence_level=confidence_level,
        resamples=resamples,
        seed=seed,
        metric=metric,
    )


def _dominates(
    a_vals: dict[str, float],
    b_vals: dict[str, float],
    objectives: Sequence[ObjectiveSpec],
) -> bool:
    """true iff point a is at least as good as b on all objectives and strictly better on one."""

    strictly_better = False
    for obj in objectives:
        av = a_vals[obj.metric]
        bv = b_vals[obj.metric]
        if obj.direction == "max":
            if av < bv:
                return False
            if av > bv:
                strictly_better = True
        else:
            if av > bv:
                return False
            if av < bv:
                strictly_better = True
    return strictly_better


def select_pareto_frontier(
    trials: Sequence[TrialResult],
    objectives: Sequence[ObjectiveSpec],
) -> list[ParetoPoint]:
    """rank completed trials by multi-objective dominance (recall-biased discovery).

    all non-dominated points (dominated_by == 0) are marked is_frontier=True so no
    candidate operating point is dropped before operator review or promotion gating.
    """

    if not objectives:
        raise ValueError("objectives must be non-empty")
    eligible = [
        t
        for t in trials
        if t.status == "ok" and all(obj.metric in t.metrics for obj in objectives)
    ]
    if not eligible:
        return []

    obj_maps = [
        {obj.metric: float(t.metrics[obj.metric]) for obj in objectives}
        for t in eligible
    ]

    dom_counts: list[int] = []
    for i, b_map in enumerate(obj_maps):
        count = 0
        for j, a_map in enumerate(obj_maps):
            if i != j and _dominates(a_map, b_map, objectives):
                count += 1
        dom_counts.append(count)

    primary = objectives[0]

    def _sort_key(idx: int) -> tuple[int, float, str]:
        p_val = obj_maps[idx][primary.metric]
        ordered = -p_val if primary.direction == "max" else p_val
        return (dom_counts[idx], ordered, eligible[idx].trial_id)

    order = sorted(range(len(eligible)), key=_sort_key)
    points: list[ParetoPoint] = []
    for rank, idx in enumerate(order, start=1):
        t = eligible[idx]
        points.append(
            ParetoPoint(
                trial_id=t.trial_id,
                config_key=t.config_key,
                env_id=t.env_id,
                host_class=t.host_class,
                objectives=obj_maps[idx],
                dominated_by=dom_counts[idx],
                is_frontier=dom_counts[idx] == 0,
                rank=rank,
                spec=dict(t.spec),
            )
        )
    return points


_GATE_RATIONALE = {
    "false_negative": (
        "precision-biased promotion gate (preferred_error=false_negative): "
        "require bootstrap CI lower bound >= margin so noisy challengers do not regress production"
    ),
    "false_positive": (
        "recall-biased promotion gate (preferred_error=false_positive): "
        "require bootstrap CI upper bound >= margin so a possibly better challenger is not discarded on noise"
    ),
    "equal": (
        "balanced promotion gate (preferred_error=equal): "
        "require the bootstrap point estimate >= margin"
    ),
}
_BOUND_NAME = {
    "false_negative": "lower CI bound",
    "false_positive": "upper CI bound",
    "equal": "point estimate",
}


def _gate_bound(preferred_error: str, est: float, lo: float, hi: float) -> float:
    if preferred_error == "false_positive":
        return hi
    if preferred_error == "equal":
        return est
    return lo


def evaluate_promotion(
    challenger: TrialResult,
    incumbent: TrialResult | None,
    *,
    metric: str = "micro_f1",
    margin: float = 0.0,
    confidence_level: float = 0.95,
    resamples: int = 500,
    seed: int = 0,
    preferred_error: str = "false_negative",
) -> PromotionDecision:
    """challenger-vs-incumbent gate whose bound follows the operating profile.

    preferred_error comes from the classifier's configured operating profile:
    - "false_negative" (precision profile, precision-biased): promote only when the
      CI lower bound >= margin, so a noisy challenger does not regress production.
    - "false_positive" (recall profile, recall-biased): promote when the CI upper
      bound >= margin, so a possibly better challenger is not discarded on noise.
    - "equal" (balanced profile): promote when the point estimate >= margin.
    The default stays "false_negative" for callers that do not name a profile.
    """

    if preferred_error not in ("false_negative", "false_positive", "equal"):
        raise ValueError(
            f"unsupported preferred_error {preferred_error!r}; "
            "use false_negative, false_positive, or equal"
        )
    rationale = _GATE_RATIONALE[preferred_error]
    if challenger.status != "ok" or metric not in challenger.metrics:
        return PromotionDecision(
            promote=False,
            challenger_id=challenger.trial_id,
            incumbent_id=incumbent.trial_id if incumbent is not None else None,
            metric=metric,
            delta_estimate=0.0,
            delta_lower=0.0,
            delta_upper=0.0,
            margin=margin,
            confidence_level=confidence_level,
            preferred_error=preferred_error,
            rationale=rationale,
            reason="challenger trial did not complete with required metric",
        )

    if incumbent is None:
        c_ci = challenger.ci.get(metric)
        if c_ci is not None:
            est, lo, hi = c_ci.estimate, c_ci.lower, c_ci.upper
        else:
            est = lo = hi = float(challenger.metrics[metric])
        ok = _gate_bound(preferred_error, est, lo, hi) >= margin
        reason = (
            f"no incumbent; challenger {_BOUND_NAME[preferred_error]} {_gate_bound(preferred_error, est, lo, hi):.4f} >= margin {margin:.4f}"
            if ok
            else f"no incumbent; challenger {_BOUND_NAME[preferred_error]} {_gate_bound(preferred_error, est, lo, hi):.4f} < margin {margin:.4f}"
        )
        return PromotionDecision(
            promote=ok,
            challenger_id=challenger.trial_id,
            incumbent_id=None,
            metric=metric,
            delta_estimate=est,
            delta_lower=lo,
            delta_upper=hi,
            margin=margin,
            confidence_level=confidence_level,
            preferred_error=preferred_error,
            rationale=rationale,
            reason=reason,
        )

    if incumbent.status != "ok" or metric not in incumbent.metrics:
        return PromotionDecision(
            promote=False,
            challenger_id=challenger.trial_id,
            incumbent_id=incumbent.trial_id,
            metric=metric,
            delta_estimate=0.0,
            delta_lower=0.0,
            delta_upper=0.0,
            margin=margin,
            confidence_level=confidence_level,
            preferred_error=preferred_error,
            rationale=rationale,
            reason="incumbent trial missing required metric; refusing unsafe comparison",
        )

    if (
        challenger.per_item_outcomes
        and incumbent.per_item_outcomes
        and len(challenger.per_item_outcomes) == len(incumbent.per_item_outcomes)
    ):
        delta_ci = paired_delta_ci(
            challenger.per_item_outcomes,
            incumbent.per_item_outcomes,
            confidence_level=confidence_level,
            resamples=resamples,
            seed=seed,
            metric=f"delta_{metric}",
        )
        est, lo, hi = delta_ci.estimate, delta_ci.lower, delta_ci.upper
        method = "paired bootstrap CI"
    else:
        # conservative fallback when only summary CIs are present (e.g. collated bundles):
        # lower bound on difference is challenger.lower - incumbent.upper.
        c_ci = challenger.ci.get(metric)
        i_ci = incumbent.ci.get(metric)
        c_est = float(challenger.metrics[metric])
        i_est = float(incumbent.metrics[metric])
        c_lo = c_ci.lower if c_ci is not None else c_est
        c_hi = c_ci.upper if c_ci is not None else c_est
        i_lo = i_ci.lower if i_ci is not None else i_est
        i_hi = i_ci.upper if i_ci is not None else i_est
        est = c_est - i_est
        lo = c_lo - i_hi
        hi = c_hi - i_lo
        method = "conservative interval bound"

    ok = _gate_bound(preferred_error, est, lo, hi) >= margin
    reason = (
        f"{method} {_BOUND_NAME[preferred_error]} {_gate_bound(preferred_error, est, lo, hi):.4f} >= margin {margin:.4f} (promote challenger)"
        if ok
        else f"{method} {_BOUND_NAME[preferred_error]} {_gate_bound(preferred_error, est, lo, hi):.4f} < margin {margin:.4f} (keep incumbent)"
    )
    return PromotionDecision(
        promote=ok,
        challenger_id=challenger.trial_id,
        incumbent_id=incumbent.trial_id,
        metric=metric,
        delta_estimate=est,
        delta_lower=lo,
        delta_upper=hi,
        margin=margin,
        confidence_level=confidence_level,
        preferred_error=preferred_error,
        rationale=rationale,
        reason=reason,
    )
