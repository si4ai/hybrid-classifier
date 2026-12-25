"""dashboard rows for the recipe leaderboard and pareto frontier of a search run.

hc search records its report summary in the run journal. This module turns the
full report (trials plus frontier) into the flat rows the dashboard shows:
{trial_id, rank, is_pareto, encoder, head, profile, hyperparams, objectives, status}.
"""

from __future__ import annotations

from typing import Any

OBJECTIVE_KEYS = ("micro_f1", "latency_ms", "gray_zone_rate")


def _objectives(source: Any, fallback: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src in (fallback, source):
        if isinstance(src, dict):
            for key, value in src.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    out[str(key)] = value
    for key in OBJECTIVE_KEYS:
        out.setdefault(key, None)
    return out


def _row(
    *,
    trial_id: Any,
    rank: int | None,
    is_pareto: bool,
    spec: Any,
    objectives: dict[str, Any],
    status: Any,
) -> dict[str, Any]:
    spec = spec if isinstance(spec, dict) else {}
    return {
        "trial_id": trial_id,
        "rank": rank,
        "is_pareto": bool(is_pareto),
        "encoder": spec.get("encoder"),
        "head": spec.get("head"),
        "profile": spec.get("profile"),
        "hyperparams": spec.get("hyperparams"),
        "objectives": objectives,
        "status": status,
    }


def _ranked_points(report: dict[str, Any], trials: list[dict[str, Any]]) -> list[Any]:
    """all ranked pareto points (frontier and dominated) on the highest completed rung."""
    from hybrid_classifier.search.protocol import DEFAULT_OBJECTIVES, TrialResult
    from hybrid_classifier.search.stats import select_pareto_frontier

    parsed = []
    for raw in trials:
        try:
            parsed.append(TrialResult.from_telemetry_record(raw))
        except (KeyError, TypeError, ValueError):
            continue
    completed = [t for t in parsed if t.status == "ok"]
    if not completed:
        return []
    top_rung = max(t.rung for t in completed)
    pool = [t for t in completed if t.rung == top_rung]
    objectives = [o for o in DEFAULT_OBJECTIVES if all(o.metric in t.metrics for t in pool)]
    if not objectives:
        return []
    try:
        return list(select_pareto_frontier(pool, objectives))
    except (TypeError, ValueError):
        return []


def search_rows(report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """leaderboard and pareto_frontier rows for one search report dict."""
    trials = [t for t in (report.get("trials") or []) if isinstance(t, dict)]
    by_id = {t.get("trial_id"): t for t in trials}
    frontier_ids = {
        p.get("trial_id")
        for p in (report.get("pareto_frontier") or [])
        if isinstance(p, dict)
    }
    leaderboard: list[dict[str, Any]] = []
    ranked_ids: set[Any] = set()
    for point in _ranked_points(report, trials):
        trial = by_id.get(point.trial_id, {})
        spec = point.spec or trial.get("spec") or {}
        ranked_ids.add(point.trial_id)
        leaderboard.append(
            _row(
                trial_id=point.trial_id,
                rank=point.rank,
                is_pareto=point.trial_id in frontier_ids or bool(point.is_frontier),
                spec=spec,
                objectives=_objectives(point.objectives, trial.get("metrics")),
                status=trial.get("status", "ok"),
            )
        )
    # completed trials below the top rung, then failed trials, follow unranked.
    rest = [t for t in trials if t.get("trial_id") not in ranked_ids]
    rest.sort(key=lambda t: (t.get("status") != "ok", str(t.get("trial_id"))))
    for trial in rest:
        leaderboard.append(
            _row(
                trial_id=trial.get("trial_id"),
                rank=None,
                is_pareto=False,
                spec=trial.get("spec"),
                objectives=_objectives(trial.get("metrics")),
                status=trial.get("status"),
            )
        )
    pareto = [row for row in leaderboard if row["is_pareto"]]
    if not pareto and frontier_ids:
        for point in report.get("pareto_frontier") or []:
            if isinstance(point, dict):
                pareto.append(
                    _row(
                        trial_id=point.get("trial_id"),
                        rank=point.get("rank"),
                        is_pareto=True,
                        spec=point.get("spec"),
                        objectives=_objectives(point.get("objectives")),
                        status="ok",
                    )
                )
    return {"leaderboard": leaderboard, "pareto_frontier": pareto}
