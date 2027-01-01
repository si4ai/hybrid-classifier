"""read-only dashboard state: runs, classifier presets, predictions, loops, and resources."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

from hybrid_classifier import __version__
from hybrid_classifier.dashboard.loops import (
    build_loops_payload,
    build_operational_stat_block,
    load_loops_ledger,
)
from hybrid_classifier.dashboard.recorder import ACTIVE_DIR, RUNS_DIR, dashboard_dir
from hybrid_classifier.dashboard.stats import DEFAULT_AVG_TOKENS_PER_LLM_CALL, PredictionStats
from hybrid_classifier.governor.slots import pid_alive
from hybrid_classifier.protocols import ResourceMonitor

RECENT_RUNS_LIMIT = 50


def _pid_alive(pid: Any) -> bool:
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return True
    # os.kill(pid, 0) raises a bare OSError for a dead pid on Windows, so use the
    # governor's cross-platform probe (OpenProcess on Windows).
    return pid_alive(pid_int)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _artifact_manifest_fields(
    artifact_dir: Path, classifier: str, version: str | None
) -> dict[str, Any]:
    """read backend, precheck, and bundle-format fields from the current artifact manifest."""

    if not version:
        return {}
    vdir = artifact_dir / classifier / version
    manifest = _read_json(vdir / "manifest.json")
    if manifest is None:
        return {}
    out: dict[str, Any] = {}
    for key in ("cycle_id", "model_backend", "head_type", "operating_profile", "target_perf_range", "precheck"):
        if manifest.get(key) is not None:
            out[key] = manifest[key]
    if (vdir / "model.onnx").is_file():
        out["model_file"] = "model.onnx"
        out.setdefault("artifact_type", "onnx_classifier")
    elif (vdir / "head.json").is_file() or (vdir / "head_linear.json").is_file():
        out["model_file"] = "head_linear.json" if (vdir / "head_linear.json").is_file() else "head.json"
    for key in ("artifact_type", "runtime_hint", "target", "export_format", "bundle_format"):
        if isinstance(manifest.get(key), str) and manifest[key]:
            out[key] = manifest[key]
    stat = manifest.get("stat_block")
    if isinstance(stat, dict):
        out["stat_block"] = stat
    return out


def _artifact_bytes(artifact_dir: Path, classifier: str, version: str | None) -> int | None:
    if not version:
        return None
    vdir = artifact_dir / classifier / version
    if not vdir.is_dir():
        return None
    total = 0
    try:
        for path in vdir.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
    except OSError:
        return None
    return total


class DashboardProvider:
    """collects read-only dashboard views from the catalog, state dir, ledger, and monitor."""

    def __init__(
        self,
        catalog: Any,
        monitor: ResourceMonitor,
        predictions: PredictionStats,
        *,
        started_at: float | None = None,
        ledger_path: str | Path | None = None,
        avg_tokens_per_llm_call: int | None = None,
    ) -> None:
        self.catalog = catalog
        self.monitor = monitor
        self.predictions = predictions
        self.started_at = started_at if started_at is not None else time.monotonic()
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.avg_tokens_per_llm_call = (
            int(avg_tokens_per_llm_call)
            if avg_tokens_per_llm_call is not None
            else getattr(predictions, "avg_tokens_per_llm_call", DEFAULT_AVG_TOKENS_PER_LLM_CALL)
        )

    @property
    def state_dir(self) -> Path:
        return Path(self.catalog.config.runtime.state_dir)

    @property
    def artifact_dir(self) -> Path:
        return Path(self.catalog.config.runtime.artifact_dir)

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

    def _raw_catalog_classifiers(self) -> list[dict[str, Any]]:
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
                    "artifact_bytes": _artifact_bytes(
                        self.artifact_dir, info.name, info.artifact_version
                    ),
                    "encoder_type": getattr(getattr(spec, "encoder", None), "type", None),
                    **_artifact_manifest_fields(
                        self.artifact_dir, info.name, info.artifact_version
                    ),
                    "warm": info.loaded,
                    "judge_mode": getattr(getattr(spec, "judge", None), "mode", None),
                    "profiles": profiles,
                }
            )
        return rows

    def classifiers(self) -> list[dict[str, Any]]:
        raw_rows = self._raw_catalog_classifiers()
        _, ledger = load_loops_ledger(self.state_dir, self.ledger_path)
        loops_map = (
            ledger.get("loops")
            if isinstance(ledger, dict) and isinstance(ledger.get("loops"), dict)
            else {}
        )
        pred_snap = self.predictions.snapshot()
        pred_map = pred_snap.get("classifiers") if isinstance(pred_snap, dict) else {}
        enriched: list[dict[str, Any]] = []
        for row in raw_rows:
            name = row["classifier"]
            l_entry = loops_map.get(name) if isinstance(loops_map.get(name), dict) else None
            p_entry = pred_map.get(name) if isinstance(pred_map.get(name), dict) else None
            stat_block = build_operational_stat_block(
                name,
                catalog_row=row,
                ledger_entry=l_entry,
                pred_entry=p_entry,
                state_dir=self.state_dir,
                avg_tokens_per_llm_call=self.avg_tokens_per_llm_call,
            )
            enriched.append({**row, **stat_block, "operational_stat_block": stat_block})
        return enriched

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

    def loops(self, classifier: str | None = None) -> dict[str, Any]:
        """all-classifiers operational stat blocks plus secondary ML loop drill-down."""
        from hybrid_classifier.dashboard.learning import read_learning_curves

        return build_loops_payload(
            self.state_dir,
            catalog_classifiers=self._raw_catalog_classifiers(),
            prediction_snapshot=self.predictions.snapshot(),
            learning_curves=read_learning_curves(self.state_dir),
            ledger_path=self.ledger_path,
            classifier_filter=classifier,
            avg_tokens_per_llm_call=self.avg_tokens_per_llm_call,
        )

    def token_efficiency(self, classifier: str | None = None) -> dict[str, Any]:
        """persistent token-efficiency, shadow-agreement, and worst-slice view per classifier."""
        loops_payload = self.loops(classifier)
        pred_snap = self.predictions.snapshot()
        rows: list[dict[str, Any]] = []
        total_avoided = 0
        total_tokens_saved = 0
        total_judge_tokens = 0
        for item in loops_payload["classifiers"]:
            op = item["operational_stat_block"]
            tr = op["token_and_runtime"]
            total_avoided += int(tr["llm_calls_avoided"])
            total_tokens_saved += int(tr["tokens_saved"])
            total_judge_tokens += int(tr["judge_tokens_used"])
            pred_row = (pred_snap.get("classifiers") or {}).get(item["classifier"]) or {}
            rows.append(
                {
                    "classifier": item["classifier"],
                    "state": op["state"],
                    "token_and_runtime": tr,
                    "trust_health": op["trust_health"],
                    "worst_slice": op["worst_slice"],
                    "traffic": pred_row.get("traffic") or {},
                    "shadow_telemetry": pred_row.get("shadow_telemetry") or {},
                }
            )
        return {
            "persisted": pred_snap.get("persisted", False),
            "persist_path": pred_snap.get("persist_path"),
            "avg_tokens_per_llm_call": self.avg_tokens_per_llm_call,
            "totals": {
                "llm_calls_avoided": total_avoided,
                "tokens_saved": total_tokens_saved,
                "judge_tokens_used": total_judge_tokens,
                "net_tokens_saved": max(0, total_tokens_saved - total_judge_tokens),
            },
            "classifiers": rows,
        }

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
