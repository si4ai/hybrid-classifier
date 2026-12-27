"""persistent prediction, token-efficiency, and shadow-agreement counters for hc serve."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

RECENT_LIMIT = 20
DEFAULT_AVG_TOKENS_PER_LLM_CALL = 1500
ROLLOUT_STAGES: tuple[str, ...] = (
    "training",
    "shadow_pending",
    "shadow",
    "remeasure",
    "active",
    "default",
)
STATS_SCHEMA = "hc-prediction-stats/1"


def normalize_stage(stage: str | None) -> str:
    """validate and normalize a classifier rollout stage."""
    if not stage:
        return "default"
    text = str(stage).strip().lower()
    if text in ROLLOUT_STAGES:
        return text
    if text == "live":
        return "active"
    return "default"


def _empty_traffic_bucket() -> dict[str, Any]:
    return {
        "predictions": 0,
        "decisions": 0,
        "gray_zone": 0,
        "escalated": 0,
        "llm_calls_avoided": 0,
        "judge_tokens_used": 0,
        "latency_ms_sum": 0.0,
        "latency_samples": 0,
    }


def _empty_shadow_telemetry() -> dict[str, Any]:
    return {
        "comparisons": 0,
        "agreements": 0,
        "disagreement_count": 0,
        "resolved_disagreements": 0,
        "disagreement_wins": 0,
        "disagreement_losses": 0,
        "false_negative_escapes": 0,
    }


def _empty_classifier_row(stage: str = "default") -> dict[str, Any]:
    return {
        "stage": normalize_stage(stage),
        "predictions": 0,
        "profiles": {},
        "traffic": {
            "live": _empty_traffic_bucket(),
            "shadow": _empty_traffic_bucket(),
        },
        "shadow_telemetry": _empty_shadow_telemetry(),
    }


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def _optional_rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _finalize_bucket(bucket: Mapping[str, Any], avg_tokens_per_llm_call: int) -> dict[str, Any]:
    decisions = int(bucket.get("decisions", 0))
    gray_zone = int(bucket.get("gray_zone", 0))
    escalated = int(bucket.get("escalated", 0))
    avoided = int(bucket.get("llm_calls_avoided", max(0, decisions - escalated)))
    judge_tokens = int(bucket.get("judge_tokens_used", 0))
    tokens_saved = avoided * avg_tokens_per_llm_call
    samples = int(bucket.get("latency_samples", 0))
    latency_sum = float(bucket.get("latency_ms_sum", 0.0))
    return {
        "predictions": int(bucket.get("predictions", 0)),
        "decisions": decisions,
        "gray_zone": gray_zone,
        "escalated": escalated,
        "gray_zone_rate": _rate(gray_zone, decisions),
        "escalation_rate": _rate(escalated, decisions),
        "llm_calls_avoided": avoided,
        "avoidance_rate": _rate(avoided, decisions),
        "avg_tokens_per_llm_call": avg_tokens_per_llm_call,
        "tokens_saved": tokens_saved,
        "judge_tokens_used": judge_tokens,
        "net_tokens_saved": max(0, tokens_saved - judge_tokens),
        "latency_ms_avg": round(latency_sum / samples, 3) if samples else None,
    }


def _finalize_shadow(shadow: Mapping[str, Any]) -> dict[str, Any]:
    comparisons = int(shadow.get("comparisons", 0))
    agreements = int(shadow.get("agreements", 0))
    disagreements = int(shadow.get("disagreement_count", max(0, comparisons - agreements)))
    resolved = int(shadow.get("resolved_disagreements", 0))
    wins = int(shadow.get("disagreement_wins", 0))
    losses = int(shadow.get("disagreement_losses", 0))
    fn_escapes = int(shadow.get("false_negative_escapes", 0))
    return {
        "comparisons": comparisons,
        "agreements": agreements,
        "disagreement_count": disagreements,
        "agreement_rate": _optional_rate(agreements, comparisons),
        "resolved_disagreements": resolved,
        "disagreement_wins": wins,
        "disagreement_losses": losses,
        "disagreement_win_rate": _optional_rate(wins, resolved),
        "disagreement_loss_rate": _optional_rate(losses, resolved),
        "false_negative_escapes": fn_escapes,
        "false_negative_escape_rate": _optional_rate(fn_escapes, comparisons),
    }


class PredictionStats:
    """thread-safe, optionally persistent counters of served predictions per classifier and profile."""

    def __init__(
        self,
        *,
        persist_path: str | Path | None = None,
        avg_tokens_per_llm_call: int = DEFAULT_AVG_TOKENS_PER_LLM_CALL,
    ) -> None:
        self._lock = threading.Lock()
        self._persist_path = Path(persist_path) if persist_path is not None else None
        self._avg_tokens_per_llm_call = max(1, int(avg_tokens_per_llm_call))
        self._by_classifier: dict[str, dict[str, Any]] = {}
        self._recent: list[dict[str, Any]] = []
        if self._persist_path is not None:
            self._load_locked()

    @property
    def persist_path(self) -> Path | None:
        return self._persist_path

    @property
    def avg_tokens_per_llm_call(self) -> int:
        return self._avg_tokens_per_llm_call

    def _load_locked(self) -> None:
        if self._persist_path is None or not self._persist_path.is_file():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        avg_tok = raw.get("avg_tokens_per_llm_call")
        if isinstance(avg_tok, int) and avg_tok > 0:
            self._avg_tokens_per_llm_call = avg_tok
        by_clf = raw.get("classifiers")
        if isinstance(by_clf, dict):
            for name, entry in by_clf.items():
                if not isinstance(name, str) or not isinstance(entry, dict):
                    continue
                row = _empty_classifier_row(str(entry.get("stage", "default")))
                row["predictions"] = int(entry.get("predictions", 0))
                profiles = entry.get("profiles")
                if isinstance(profiles, dict):
                    for pname, prof in profiles.items():
                        if isinstance(pname, str) and isinstance(prof, dict):
                            row["profiles"][pname] = {
                                "decisions": int(prof.get("decisions", 0)),
                                "gray_zone": int(prof.get("gray_zone", 0)),
                                "escalated": int(prof.get("escalated", 0)),
                                "preset": prof.get("preset"),
                                "judge_tokens_used": int(prof.get("judge_tokens_used", 0)),
                            }
                traffic = entry.get("traffic")
                if isinstance(traffic, dict):
                    for mode in ("live", "shadow"):
                        tb = traffic.get(mode)
                        if isinstance(tb, dict):
                            target = row["traffic"][mode]
                            for key in target:
                                if key in tb and tb[key] is not None:
                                    target[key] = (
                                        float(tb[key])
                                        if key == "latency_ms_sum"
                                        else int(tb[key])
                                    )
                shadow = entry.get("shadow_telemetry")
                if isinstance(shadow, dict):
                    for key in row["shadow_telemetry"]:
                        if key in shadow and shadow[key] is not None:
                            row["shadow_telemetry"][key] = int(shadow[key])
                self._by_classifier[name] = row
        recent = raw.get("recent")
        if isinstance(recent, list):
            self._recent = [r for r in recent if isinstance(r, dict)][-RECENT_LIMIT:]

    def _save_locked(self) -> None:
        if self._persist_path is None:
            return
        payload = {
            "schema": STATS_SCHEMA,
            "avg_tokens_per_llm_call": self._avg_tokens_per_llm_call,
            "classifiers": self._by_classifier,
            "recent": self._recent[-RECENT_LIMIT:],
        }
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._persist_path.with_name(
                f".{self._persist_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self._persist_path)
        except OSError:
            return

    def set_stage(self, classifier: str, stage: str) -> str:
        norm = normalize_stage(stage)
        with self._lock:
            row = self._by_classifier.setdefault(classifier, _empty_classifier_row(norm))
            row["stage"] = norm
            self._save_locked()
        return norm

    def record(
        self,
        classifier: str,
        predictions: Sequence[Any],
        *,
        stage: str | None = None,
        avg_tokens_per_llm_call: int | None = None,
        judge_tokens_used: int = 0,
        latency_ms: float | None = None,
    ) -> None:
        with self._lock:
            if avg_tokens_per_llm_call is not None and int(avg_tokens_per_llm_call) > 0:
                self._avg_tokens_per_llm_call = int(avg_tokens_per_llm_call)
            row = self._by_classifier.setdefault(
                classifier, _empty_classifier_row(stage or "default")
            )
            if stage is not None:
                row["stage"] = normalize_stage(stage)
            traffic_mode = "shadow" if row["stage"] == "shadow" else "live"
            bucket = row["traffic"][traffic_mode]

            if latency_ms is not None and latency_ms >= 0.0:
                bucket["latency_ms_sum"] += float(latency_ms)
                bucket["latency_samples"] += 1

            per_pred_judge_tokens = (
                int(judge_tokens_used) // len(predictions)
                if predictions and judge_tokens_used > 0
                else 0
            )
            remainder_tokens = (
                int(judge_tokens_used) % len(predictions)
                if predictions and judge_tokens_used > 0
                else 0
            )

            for idx, pred in enumerate(predictions):
                row["predictions"] += 1
                bucket["predictions"] += 1
                pred_judge_tokens = int(getattr(pred, "judge_tokens", 0) or 0)
                if pred_judge_tokens == 0 and judge_tokens_used > 0:
                    pred_judge_tokens = per_pred_judge_tokens + (1 if idx < remainder_tokens else 0)
                bucket["judge_tokens_used"] += pred_judge_tokens

                by_profile = getattr(pred, "by_profile", None) or {}
                summary: dict[str, Any] = {
                    "classifier": classifier,
                    "item_id": getattr(pred, "item_id", None),
                    "stage": row["stage"],
                    "traffic": traffic_mode,
                    "profiles": {},
                }
                for pname, decision in by_profile.items():
                    prof = row["profiles"].setdefault(
                        pname,
                        {
                            "decisions": 0,
                            "gray_zone": 0,
                            "escalated": 0,
                            "preset": getattr(decision, "preset", None),
                            "judge_tokens_used": 0,
                        },
                    )
                    gray = bool(getattr(decision, "gray_labels", ()) or ())
                    escalated = bool(getattr(decision, "escalated", False))
                    prof["decisions"] += 1
                    prof["gray_zone"] += int(gray)
                    prof["escalated"] += int(escalated)
                    if escalated and pred_judge_tokens > 0:
                        prof["judge_tokens_used"] += pred_judge_tokens

                    bucket["decisions"] += 1
                    bucket["gray_zone"] += int(gray)
                    bucket["escalated"] += int(escalated)
                    if not escalated:
                        bucket["llm_calls_avoided"] += 1

                    summary["profiles"][pname] = {
                        "accepted_labels": list(getattr(decision, "accepted_labels", ()) or ()),
                        "gray": gray,
                        "escalated": escalated,
                    }
                self._recent.append(summary)
            del self._recent[:-RECENT_LIMIT]
            self._save_locked()

    def record_shadow_comparison(
        self,
        classifier: str,
        *,
        agreed: bool,
        outcome_winner: str | None = None,
        false_negative_escape: bool = False,
    ) -> None:
        """record one shadow-vs-status-quo comparison and optional outcome resolution."""
        with self._lock:
            row = self._by_classifier.setdefault(classifier, _empty_classifier_row("shadow"))
            shadow = row["shadow_telemetry"]
            shadow["comparisons"] += 1
            if agreed:
                shadow["agreements"] += 1
            else:
                shadow["disagreement_count"] += 1
                if outcome_winner in ("classifier", "status_quo", "tie"):
                    shadow["resolved_disagreements"] += 1
                    if outcome_winner == "classifier":
                        shadow["disagreement_wins"] += 1
                    elif outcome_winner == "status_quo":
                        shadow["disagreement_losses"] += 1
            if false_negative_escape:
                shadow["false_negative_escapes"] += 1
            self._save_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_tok = self._avg_tokens_per_llm_call
            classifiers: dict[str, Any] = {}
            for name, row in sorted(self._by_classifier.items()):
                profiles: dict[str, Any] = {}
                total_decisions = 0
                total_escalated = 0
                total_judge_tokens = 0
                for pname, prof in sorted(row["profiles"].items()):
                    decisions = int(prof["decisions"])
                    escalated = int(prof["escalated"])
                    avoided = max(0, decisions - escalated)
                    jtok = int(prof.get("judge_tokens_used", 0))
                    tokens_saved = avoided * avg_tok
                    total_decisions += decisions
                    total_escalated += escalated
                    total_judge_tokens += jtok
                    profiles[pname] = {
                        "decisions": decisions,
                        "gray_zone": int(prof["gray_zone"]),
                        "escalated": escalated,
                        "preset": prof.get("preset"),
                        "gray_zone_rate": _rate(int(prof["gray_zone"]), decisions),
                        "escalation_rate": _rate(escalated, decisions),
                        "llm_calls_avoided": avoided,
                        "avoidance_rate": _rate(avoided, decisions),
                        "tokens_saved": tokens_saved,
                        "judge_tokens_used": jtok,
                        "net_tokens_saved": max(0, tokens_saved - jtok),
                    }

                live_bucket = _finalize_bucket(row["traffic"]["live"], avg_tok)
                shadow_bucket = _finalize_bucket(row["traffic"]["shadow"], avg_tok)
                combined_avoided = max(0, total_decisions - total_escalated)
                combined_saved = combined_avoided * avg_tok
                combined_judge_tokens = max(
                    total_judge_tokens,
                    live_bucket["judge_tokens_used"] + shadow_bucket["judge_tokens_used"],
                )
                lat_sum = float(row["traffic"]["live"]["latency_ms_sum"]) + float(
                    row["traffic"]["shadow"]["latency_ms_sum"]
                )
                lat_n = int(row["traffic"]["live"]["latency_samples"]) + int(
                    row["traffic"]["shadow"]["latency_samples"]
                )
                classifiers[name] = {
                    "stage": row["stage"],
                    "predictions": row["predictions"],
                    "profiles": profiles,
                    "traffic": {
                        "live": live_bucket,
                        "shadow": shadow_bucket,
                    },
                    "token_efficiency": {
                        "decisions": total_decisions,
                        "escalated": total_escalated,
                        "llm_calls_avoided": combined_avoided,
                        "avoidance_rate": _rate(combined_avoided, total_decisions),
                        "avg_tokens_per_llm_call": avg_tok,
                        "tokens_saved": combined_saved,
                        "judge_tokens_used": combined_judge_tokens,
                        "net_tokens_saved": max(0, combined_saved - combined_judge_tokens),
                        "latency_ms_avg": round(lat_sum / lat_n, 3) if lat_n else None,
                    },
                    "shadow_telemetry": _finalize_shadow(row["shadow_telemetry"]),
                }
            return {
                "schema": STATS_SCHEMA,
                "persisted": self._persist_path is not None,
                "persist_path": str(self._persist_path) if self._persist_path is not None else None,
                "avg_tokens_per_llm_call": avg_tok,
                "total_predictions": sum(r["predictions"] for r in self._by_classifier.values()),
                "classifiers": classifiers,
                "recent": list(reversed(self._recent)),
            }
