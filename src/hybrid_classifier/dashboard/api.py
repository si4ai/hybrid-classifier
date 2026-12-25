"""read-only dashboard routes served by hc serve."""

from __future__ import annotations

from typing import Any, Callable

from hybrid_classifier.dashboard.provider import DashboardProvider
from hybrid_classifier.dashboard.view import DASHBOARD_HTML

PATH_DASHBOARD = "/dashboard"
PATH_DASHBOARD_SUMMARY = "/api/dashboard/summary"
PATH_DASHBOARD_RUNS = "/api/dashboard/runs"
PATH_DASHBOARD_RESOURCES = "/api/dashboard/resources"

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

    def handles(self, path: str) -> bool:
        return path == PATH_DASHBOARD or path in self._json

    def get(self, path: str) -> tuple[int, str, bytes]:
        """return (status, content type, body) for a dashboard GET path."""
        if path == PATH_DASHBOARD:
            return 200, HTML, DASHBOARD_HTML.encode("ascii")
        handler = self._json.get(path)
        if handler is None:
            raise KeyError(path)
        from hybrid_classifier.daemon import protocol as wire

        return 200, JSON, wire.encode_json(handler())

    @staticmethod
    def paths() -> tuple[str, ...]:
        return (PATH_DASHBOARD, PATH_DASHBOARD_SUMMARY, PATH_DASHBOARD_RUNS, PATH_DASHBOARD_RESOURCES)
