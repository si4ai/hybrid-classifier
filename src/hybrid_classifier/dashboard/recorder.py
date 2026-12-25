"""best-effort run journal so the hc serve dashboard can list training and search runs.

Each CLI training command (hc train, hc loop run) and each hc search writes one
small JSON record under <state_dir>/dashboard/runs when it finishes, and keeps a
marker under <state_dir>/dashboard/active while it runs. Journal failures never
change the command result: the dashboard is an observer, not part of the run.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator
import uuid

RUNS_DIR = "runs"
ACTIVE_DIR = "active"
MAX_RUN_RECORDS = 200


def dashboard_dir(state_dir: str | Path) -> Path:
    return Path(state_dir) / "dashboard"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _prune(runs: Path) -> None:
    files = sorted(runs.glob("*.json"))
    for old in files[:-MAX_RUN_RECORDS]:
        try:
            old.unlink()
        except OSError:
            pass


class RunJournal:
    """records one run: an active marker on enter, a finished record on exit."""

    def __init__(self, state_dir: str | Path, *, kind: str, classifier: str) -> None:
        self.base = dashboard_dir(state_dir)
        self.kind = kind
        self.classifier = classifier
        self.run_key = f"{int(time.time() * 1000)}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.started_at = _now()
        self.details: dict[str, Any] = {}
        self.status = "completed"

    @property
    def marker(self) -> Path:
        return self.base / ACTIVE_DIR / f"{self.run_key}.json"

    def update(self, **details: Any) -> None:
        self.details.update(details)

    def _record(self, status: str) -> dict[str, Any]:
        return {
            "run_key": self.run_key,
            "kind": self.kind,
            "classifier": self.classifier,
            "status": status,
            "started_at": self.started_at,
            "finished_at": _now(),
            "pid": os.getpid(),
            **self.details,
        }

    def start(self) -> None:
        try:
            _write_json(
                self.marker,
                {
                    "run_key": self.run_key,
                    "kind": self.kind,
                    "classifier": self.classifier,
                    "status": "running",
                    "started_at": self.started_at,
                    "pid": os.getpid(),
                },
            )
        except OSError:
            pass

    def finish(self, status: str) -> None:
        try:
            runs = self.base / RUNS_DIR
            _write_json(runs / f"{self.run_key}.json", self._record(status))
            _prune(runs)
        except (OSError, TypeError, ValueError):
            pass
        try:
            self.marker.unlink()
        except OSError:
            pass


@contextmanager
def journal_run(state_dir: str | Path | None, *, kind: str, classifier: str) -> Iterator[RunJournal | None]:
    """journal one CLI run; status is failed when the body raises or sets journal.status."""
    if state_dir is None:
        yield None
        return
    journal = RunJournal(state_dir, kind=kind, classifier=classifier)
    journal.start()
    try:
        yield journal
    except BaseException:
        journal.finish("failed")
        raise
    else:
        journal.finish(journal.status)


def state_dir_of(config_path: str | Path) -> str | None:
    """state_dir from a config file, or None when the config cannot be loaded."""
    try:
        from hybrid_classifier.config.loader import load_config

        return str(load_config(config_path).runtime.state_dir)
    except Exception:
        return None


def summarize_loop_result(result: dict[str, Any]) -> dict[str, Any]:
    """compact metrics from a loop result dict for the journal."""
    metrics: dict[str, Any] = {}
    candidate = result.get("candidate_eval") or {}
    by_profile = candidate.get("by_profile") if isinstance(candidate, dict) else None
    if isinstance(by_profile, dict):
        for profile, row in by_profile.items():
            if isinstance(row, dict):
                metrics[profile] = {
                    k: row.get(k)
                    for k in ("precision", "recall", "micro_f1", "gray_zone_rate")
                    if k in row
                }
    elif isinstance(candidate, dict):
        metrics = {k: v for k, v in candidate.items() if isinstance(v, (int, float))}
    return {
        "run_id": result.get("run_id"),
        "decision": result.get("decision"),
        "candidate_version": result.get("candidate_version"),
        "incumbent_version": result.get("incumbent_version"),
        "current_version": result.get("current_version"),
        "trainer": result.get("trainer"),
        "metrics": metrics,
    }


def summarize_search_report(report: dict[str, Any]) -> dict[str, Any]:
    """compact best recipe, trial counts, and bottleneck from a search report dict."""
    frontier = report.get("pareto_frontier") or []
    best = None
    promotion = report.get("promotion") or {}
    challenger = promotion.get("challenger_id") if isinstance(promotion, dict) else None
    trials = report.get("trials") or []
    for trial in trials:
        if isinstance(trial, dict) and challenger and trial.get("trial_id") == challenger:
            best = trial
            break
    if best is None and frontier:
        best = sorted(frontier, key=lambda r: r.get("rank", 1 << 30))[0]
    best_recipe = None
    best_metrics = None
    if isinstance(best, dict):
        spec = best.get("spec") or {}
        best_recipe = {
            k: spec.get(k) for k in ("encoder", "head", "profile", "hyperparams") if k in spec
        } or {"config_key": best.get("config_key")}
        best_metrics = best.get("objectives") or best.get("metrics")
    snap = report.get("resource_snapshot") or {}
    return {
        "strategy": report.get("strategy"),
        "total_trials": report.get("total_trials"),
        "completed_trials": report.get("completed_trials"),
        "failed_trials": report.get("failed_trials"),
        "best_trial_id": best.get("trial_id") if isinstance(best, dict) else challenger,
        "best_recipe": best_recipe,
        "metrics": best_metrics,
        "promotion": promotion if isinstance(promotion, dict) else None,
        "bottleneck": snap.get("bottleneck") if isinstance(snap, dict) else None,
        "resources": snap if isinstance(snap, dict) else None,
    }
