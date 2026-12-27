"""read-only dashboard routes served by hc serve."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from hybrid_classifier.dashboard.provider import DashboardProvider
from hybrid_classifier.dashboard.view import DASHBOARD_HTML

PATH_DASHBOARD = "/dashboard"
PATH_DASHBOARD_SUMMARY = "/api/dashboard/summary"
PATH_DASHBOARD_RUNS = "/api/dashboard/runs"
PATH_DASHBOARD_RESOURCES = "/api/dashboard/resources"
PATH_DASHBOARD_SEARCH = "/api/dashboard/search"
PATH_DASHBOARD_LEARNING = "/api/dashboard/learning-curves"
PATH_DASHBOARD_LOOPS = "/api/dashboard/loops"
PATH_DASHBOARD_TOKEN_EFFICIENCY = "/api/dashboard/token-efficiency"

JSON = "application/json"
HTML = "text/html; charset=utf-8"


class DashboardRoutes:
    """maps dashboard GET paths to JSON payloads or the HTML view."""

    def __init__(self, provider: DashboardProvider) -> None:
        self.provider = provider
        self._json: dict[str, Callable[[], dict[str, Any]]] = {
            PATH_DASHBOARD_SUMMARY: provider.summary,
            PATH_DASHBOARD_RUNS: provider.runs,
            PATH_DASHBOARD_RESOURCES: provider.resources,
        }
        self._query: dict[str, Callable[[Mapping[str, str]], dict[str, Any]]] = {
            PATH_DASHBOARD_SEARCH: lambda q: provider.search(q.get("run_key") or None),
            PATH_DASHBOARD_LEARNING: lambda q: provider.learning_curves(q.get("classifier") or None),
            PATH_DASHBOARD_LOOPS: lambda q: provider.loops(q.get("classifier") or None),
            PATH_DASHBOARD_TOKEN_EFFICIENCY: lambda q: provider.token_efficiency(
                q.get("classifier") or None
            ),
        }

    def handles(self, path: str) -> bool:
        return path == PATH_DASHBOARD or path in self._json or path in self._query

    def get(self, path: str, query: Mapping[str, str] | None = None) -> tuple[int, str, bytes]:
        """return (status, content type, body) for a dashboard GET path."""
        if path == PATH_DASHBOARD:
            return 200, HTML, DASHBOARD_HTML.encode("ascii")
        from hybrid_classifier.daemon import protocol as wire

        query_handler = self._query.get(path)
        if query_handler is not None:
            return 200, JSON, wire.encode_json(query_handler(query or {}))
        handler = self._json.get(path)
        if handler is None:
            raise KeyError(path)
        return 200, JSON, wire.encode_json(handler())

    @staticmethod
    def paths() -> tuple[str, ...]:
        return (
            PATH_DASHBOARD,
            PATH_DASHBOARD_SUMMARY,
            PATH_DASHBOARD_RUNS,
            PATH_DASHBOARD_RESOURCES,
            PATH_DASHBOARD_SEARCH,
            PATH_DASHBOARD_LEARNING,
            PATH_DASHBOARD_LOOPS,
            PATH_DASHBOARD_TOKEN_EFFICIENCY,
        )
