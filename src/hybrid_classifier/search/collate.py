"""cross-environment collation of search trial telemetry bundles."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from hybrid_classifier.search.protocol import (
    DEFAULT_OBJECTIVES,
    ObjectiveSpec,
    TrialResult,
)
from hybrid_classifier.search.complementarity import analyze_complementarity
from hybrid_classifier.search.stats import evaluate_promotion, select_pareto_frontier


def _extract_objectives(bundles: Sequence[Mapping[str, Any]]) -> tuple[ObjectiveSpec, ...]:
    for bundle in bundles:
        summary = bundle.get("summary", {})
        if summary.get("bundle_kind") == "search_trials":
            raw_obj = summary.get("objectives", ())
            if raw_obj:
                return tuple(ObjectiveSpec.from_dict(o) for o in raw_obj)
    return DEFAULT_OBJECTIVES


def _extract_margin(bundles: Sequence[Mapping[str, Any]]) -> float:
    for bundle in bundles:
        summary = bundle.get("summary", {})
        if summary.get("bundle_kind") == "search_trials" and "promotion_margin" in summary:
            return float(summary["promotion_margin"])
    return 0.0


def collate_search_bundles(
    merged: Mapping[str, Any],
    *,
    objectives: Sequence[ObjectiveSpec] | None = None,
    margin: float | None = None,
    incumbent_trial_id: str | None = None,
) -> dict[str, Any] | None:
    """build a ranked cross-env pareto leaderboard and challenger decision from merged inputs.

    returns None when no search_trial records are present so ordinary hc collate output
    remains unchanged.
    """

    raw_records = merged.get("records", ())
    bundles = merged.get("bundles", ())

    trials: list[TrialResult] = []
    for rec in raw_records:
        if isinstance(rec, Mapping) and rec.get("record_kind") == "search_trial":
            trials.append(TrialResult.from_telemetry_record(rec))

    if not trials:
        return None

    active_objectives = tuple(objectives) if objectives else _extract_objectives(bundles)
    active_margin = _extract_margin(bundles) if margin is None else float(margin)
    primary = active_objectives[0]

    # keep full-fidelity / highest-rung trial per (env_id, config_key) for fair ranking.
    best_rung_by_key: dict[tuple[str, str], TrialResult] = {}
    for t in trials:
        key = (t.env_id, t.config_key)
        prev = best_rung_by_key.get(key)
        if prev is None or t.rung > prev.rung:
            best_rung_by_key[key] = t
    eval_pool = list(best_rung_by_key.values())

    ranked_points = select_pareto_frontier(eval_pool, active_objectives)
    frontier_points = [p for p in ranked_points if p.is_frontier]
    by_id = {t.trial_id: t for t in eval_pool}

    leaderboard: list[dict[str, Any]] = []
    for pt in ranked_points:
        tr = by_id[pt.trial_id]
        leaderboard.append(
            {
                "rank": pt.rank,
                "trial_id": pt.trial_id,
                "config_key": pt.config_key,
                "env_id": pt.env_id,
                "host_class": pt.host_class,
                "rung": tr.rung,
                "data_fraction": tr.data_fraction,
                "is_frontier": pt.is_frontier,
                "dominated_by": pt.dominated_by,
                "objectives": pt.objectives,
                "metrics": {k: round(float(v), 6) for k, v in sorted(tr.metrics.items())},
                "ci": {k: v.to_dict() for k, v in sorted(tr.ci.items())},
                "spec": dict(tr.spec),
            }
        )

    by_env: dict[str, dict[str, Any]] = {}
    frontier_ids = {p.trial_id for p in frontier_points}
    for tr in trials:
        entry = by_env.setdefault(
            tr.env_id,
            {
                "host_class": tr.host_class,
                "total_trials": 0,
                "completed_trials": 0,
                "frontier_trials": 0,
                "best_primary": None,
            },
        )
        entry["total_trials"] += 1
        if tr.status == "ok":
            entry["completed_trials"] += 1
            if tr.trial_id in frontier_ids:
                entry["frontier_trials"] += 1
            val = tr.metrics.get(primary.metric)
            if val is not None:
                cur = entry["best_primary"]
                if cur is None or (
                    (val > cur) if primary.direction == "max" else (val < cur)
                ):
                    entry["best_primary"] = round(float(val), 6)

    best_challenger_decision = None
    if frontier_points:
        challenger = by_id[frontier_points[0].trial_id]
        incumbent: TrialResult | None = None
        if incumbent_trial_id is not None and incumbent_trial_id in by_id:
            incumbent = by_id[incumbent_trial_id]
        elif len(ranked_points) >= 2:
            # compare best frontier challenger against next-ranked distinct candidate.
            for pt in ranked_points[1:]:
                if pt.trial_id != challenger.trial_id:
                    incumbent = by_id[pt.trial_id]
                    break
        best_challenger_decision = evaluate_promotion(
            challenger,
            incumbent,
            metric=primary.metric,
            margin=active_margin,
        ).to_dict()

    complementarity = analyze_complementarity(eval_pool)
    test_evaluations: list[dict[str, Any]] = []
    error_analysis: dict[str, Any] | None = None
    for bundle in bundles:
        summary = bundle.get("summary", {})
        if not isinstance(summary, Mapping):
            continue
        if isinstance(summary.get("test_evaluation"), Mapping):
            test_evaluations.append(
                {
                    "env_id": str(summary.get("env_id", bundle.get("envelope", {}).get("env_id", "env-default"))),
                    "strategy": summary.get("strategy"),
                    "test_evaluation": dict(summary["test_evaluation"]),
                }
            )
        if error_analysis is None and isinstance(summary.get("error_analysis"), Mapping):
            error_analysis = dict(summary["error_analysis"])

    out: dict[str, Any] = {
        "total_search_trials": len(trials),
        "ranked_trials": len(ranked_points),
        "frontier_count": len(frontier_points),
        "objectives": [o.to_dict() for o in active_objectives],
        "by_environment": dict(sorted(by_env.items())),
        "pareto_frontier": [p.to_dict() for p in frontier_points],
        "leaderboard": leaderboard,
        "best_challenger": best_challenger_decision,
        "complementarity": complementarity,
    }
    if test_evaluations:
        out["test_evaluations"] = test_evaluations
    if error_analysis is not None:
        out["error_analysis"] = error_analysis
    return out
