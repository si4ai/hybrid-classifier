"""in-memory prediction and gray-zone escalation counters for the hc serve dashboard."""

from __future__ import annotations

import threading
from typing import Any, Sequence

RECENT_LIMIT = 20


class PredictionStats:
    """thread-safe counters of served predictions per classifier and profile."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_classifier: dict[str, dict[str, Any]] = {}
        self._recent: list[dict[str, Any]] = []

    def record(self, classifier: str, predictions: Sequence[Any]) -> None:
        with self._lock:
            row = self._by_classifier.setdefault(
                classifier, {"predictions": 0, "profiles": {}}
            )
            for pred in predictions:
                row["predictions"] += 1
                by_profile = getattr(pred, "by_profile", None) or {}
                summary: dict[str, Any] = {"classifier": classifier, "item_id": getattr(pred, "item_id", None), "profiles": {}}
                for pname, decision in by_profile.items():
                    prof = row["profiles"].setdefault(
                        pname,
                        {
                            "decisions": 0,
                            "gray_zone": 0,
                            "escalated": 0,
                            "preset": getattr(decision, "preset", None),
                        },
                    )
                    gray = bool(getattr(decision, "gray_labels", ()) or ())
                    escalated = bool(getattr(decision, "escalated", False))
                    prof["decisions"] += 1
                    prof["gray_zone"] += int(gray)
                    prof["escalated"] += int(escalated)
                    summary["profiles"][pname] = {
                        "accepted_labels": list(getattr(decision, "accepted_labels", ()) or ()),
                        "gray": gray,
                        "escalated": escalated,
                    }
                self._recent.append(summary)
            del self._recent[:-RECENT_LIMIT]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            classifiers: dict[str, Any] = {}
            for name, row in sorted(self._by_classifier.items()):
                profiles = {}
                for pname, prof in sorted(row["profiles"].items()):
                    decisions = prof["decisions"]
                    profiles[pname] = {
                        **prof,
                        "gray_zone_rate": round(prof["gray_zone"] / decisions, 4) if decisions else 0.0,
                        "escalation_rate": round(prof["escalated"] / decisions, 4) if decisions else 0.0,
                    }
                classifiers[name] = {"predictions": row["predictions"], "profiles": profiles}
            return {
                "total_predictions": sum(r["predictions"] for r in self._by_classifier.values()),
                "classifiers": classifiers,
                "recent": list(reversed(self._recent)),
            }
