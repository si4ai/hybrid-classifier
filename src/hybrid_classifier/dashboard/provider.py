"""read-only dashboard state: runs, classifier presets, predictions, and resources."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import time
from typing import Any

from hybrid_classifier import __version__
from hybrid_classifier.dashboard.recorder import ACTIVE_DIR, RUNS_DIR, dashboard_dir
from hybrid_classifier.dashboard.stats import PredictionStats
from hybrid_classifier.protocols import ResourceMonitor

RECENT_RUNS_LIMIT = 50


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, TypeError):
        return True
    return True


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class DashboardProvider:
    """collects read-only dashboard views from the catalog, state dir, and monitor."""

    def __init__(
        self,
        catalog: Any,
        monitor: ResourceMonitor,
        predictions: PredictionStats,
        *,
        started_at: float | None = None,
    ) -> None:
        self.catalog = catalog
        self.monitor = monitor
        self.predictions = predictions
        self.started_at = started_at if started_at is not None else time.monotonic()

    @property
    def state_dir(self) -> Path:
        return Path(self.catalog.config.runtime.state_dir)

    def runs(self) -> dict[str, Any]:
        base = dashboard_dir(self.state_dir)
        active: list[dict[str, Any]] = []
        stale: list[dict[str, Any]] = []
        active_dir = base / ACTIVE_DIR
        if active_dir.is_dir():
            for path in sorted(active_dir.glob("*.json")):
                row = _read_json(path)
                if row is None:
                    continue
                if _pid_alive(row.get("pid")):
                    active.append(row)
                else:
                    stale.append({**row, "status": "interrupted"})
        recent: list[dict[str, Any]] = []
        runs_dir = base / RUNS_DIR
        if runs_dir.is_dir():
            for path in runs_dir.glob("*.json"):
                row = _read_json(path)
                if row is not None:
                    recent.append(row)
        seen_loop_ids = {r.get("run_id") for r in recent if r.get("run_id")}
        recent.extend(self._audit_runs(seen_loop_ids))
        recent.extend(stale)
        recent.sort(key=lambda r: str(r.get("finished_at") or r.get("started_at") or ""), reverse=True)
        return {
            "active": active,
            "recent": recent[:RECENT_RUNS_LIMIT],
            "sources": {
                "journal": str(base),
                "loop_audit": str(self.state_dir / "<classifier>" / "audit"),
            },
        }

    def _audit_runs(self, seen: set[Any]) -> list[dict[str, Any]]:
        """loop runs recorded in state/<classifier>/audit before or without the journal."""
        out: list[dict[str, Any]] = []
        if not self.state_dir.is_dir():
            return out
        for cdir in sorted(p for p in self.state_dir.iterdir() if p.is_dir()):
            audit = cdir / "audit"
            if not audit.is_dir():
                continue
            for path in sorted(audit.glob("*.jsonl")):
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    continue
                for line in lines:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict) or rec.get("run_id") in seen:
                        continue
                    seen.add(rec.get("run_id"))
                    out.append(
                        {
                            "kind": "loop",
                            "classifier": rec.get("classifier", cdir.name),
                            "status": "completed",
                            "run_id": rec.get("run_id"),
                            "decision": rec.get("decision"),
                            "candidate_version": rec.get("candidate_version"),
                            "incumbent_version": rec.get("incumbent_version"),
                            "finished_at": rec.get("timestamp"),
                            "source": "loop_audit",
                        }
                    )
        return out

    def classifiers(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        cfg = self.catalog.config
        for info in self.catalog.list():
            spec = cfg.classifiers.get(info.name)
            profiles = []
            if spec is not None:
                for pname in spec.active_profiles:
                    prof = spec.profiles.get(pname)
                    if prof is None:
                        continue
                    profiles.append(
                        {
                            "profile": pname,
                            "preset": prof.preset,
                            "low": prof.default_band.low,
                            "high": prof.default_band.high,
                            "gray_fallback": prof.gray_fallback,
                            "preferred_error": prof.preferred_error,
                            "rationale": prof.rationale,
                        }
                    )
            rows.append(
                {
                    "classifier": info.name,
                    "task": getattr(spec, "task", None),
                    "default_profile": info.default_profile,
                    "artifact_version": info.artifact_version,
                    "warm": info.loaded,
                    "judge_mode": getattr(getattr(spec, "judge", None), "mode", None),
                    "profiles": profiles,
                }
            )
        return rows

    def resources(self) -> dict[str, Any]:
        snap = asdict(self.monitor.snapshot(stage="dashboard"))
        return {"resources": snap, "bottleneck": snap.get("bottleneck")}

    def _search_records(self) -> list[dict[str, Any]]:
        """search run records, newest first: finished runs, then active runs."""
        runs = self.runs()
        finished = [r for r in runs["recent"] if r.get("kind") == "search"]
        active = [r for r in runs["active"] if r.get("kind") == "search"]
        active.sort(key=lambda r: str(r.get("started_at") or ""), reverse=True)
        return finished + active

    def search(self, run_key: str | None = None) -> dict[str, Any]:
        """leaderboard and pareto frontier of one search run (latest when run_key is None)."""
        records = self._search_records()
        chosen: dict[str, Any] | None = None
        if run_key is None:
            chosen = records[0] if records else None
        else:
            chosen = next((r for r in records if r.get("run_key") == run_key), None)
        if chosen is None:
            return {"run_key": None, "leaderboard": [], "pareto_frontier": []}
        leaderboard = chosen.get("leaderboard")
        pareto = chosen.get("pareto_frontier")
        return {
            "run_key": chosen.get("run_key"),
            "classifier": chosen.get("classifier"),
            "status": chosen.get("status"),
            "strategy": chosen.get("strategy"),
            "finished_at": chosen.get("finished_at"),
            "best_trial_id": chosen.get("best_trial_id"),
            "leaderboard": leaderboard if isinstance(leaderboard, list) else [],
            "pareto_frontier": pareto if isinstance(pareto, list) else [],
        }

    def learning_curves(self, classifier: str | None = None) -> dict[str, Any]:
        """learning-curve record for one classifier, or the most recent record."""
        from hybrid_classifier.dashboard.learning import (
            empty_learning_curve,
            read_learning_curves,
        )

        records = read_learning_curves(self.state_dir)
        curves = {
            name: {
                "classifier": rec.get("classifier"),
                "generated_at": rec.get("generated_at"),
                "diagnosis": rec.get("diagnosis"),
                "rationale": rec.get("rationale"),
                "points": rec.get("points") if isinstance(rec.get("points"), list) else [],
            }
            for name, rec in records.items()
        }
        if classifier is not None:
            top = curves.get(classifier) or empty_learning_curve(classifier)
        elif curves:
            latest = max(curves.values(), key=lambda c: str(c.get("generated_at") or ""))
            top = latest
        else:
            top = empty_learning_curve(None)
        return {**top, "classifiers": curves}

    def summary(self) -> dict[str, Any]:
        runs = self.runs()
        resources = self.resources()
        return {
            "version": __version__,
            "uptime_s": round(time.monotonic() - self.started_at, 3),
            "classifiers": self.classifiers(),
            "predictions": self.predictions.snapshot(),
            "runs": {"active": runs["active"], "recent": runs["recent"][:10]},
            "resources": resources["resources"],
            "bottleneck": resources["bottleneck"],
        }
