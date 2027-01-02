"""Generic shadow-telemetry ingestion and promotion-gate checker."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_classifier.ledger.store import (
    LedgerError,
    atomic_write_json,
    file_lock,
    load_ledger,
    utc_now_iso,
)


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(float(ordered[idx]), 4)


def _extract_pred(row: Mapping[str, Any]) -> str | None:
    for key in ("pred", "classifier_pred", "predicted_label", "prediction"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_gold(row: Mapping[str, Any]) -> str | None:
    for key in ("gold", "label", "truth", "actual", "gold_label"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _is_gray(row: Mapping[str, Any]) -> bool:
    for key in ("band", "decision", "routing"):
        val = row.get(key)
        if isinstance(val, str) and val.strip().lower() == "gray":
            return True
    return bool(row.get("gray", False))


def evaluate_shadow_telemetry(
    input_path: str | Path,
    *,
    classifier: str | None = None,
    positive_label: str | None = None,
    min_samples: int = 1,
    min_labeled: int = 1,
    min_per_class: int = 0,
    min_precision: float | None = None,
    min_recall: float | None = None,
    min_f1: float | None = None,
    max_fpr: float | None = None,
    max_gray_rate: float | None = None,
    max_p95_latency_ms: float | None = None,
    ledger_path: str | Path | None = None,
    update_ledger: bool = False,
) -> dict[str, Any]:
    """read JSONL shadow telemetry and evaluate configurable promotion gates."""

    ipath = Path(input_path)
    if not ipath.is_file():
        raise LedgerError(f"shadow telemetry file not found: {ipath}")

    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(ipath.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise LedgerError(f"shadow JSONL line {idx} must be a JSON object")
        if classifier and parsed.get("classifier") and str(parsed.get("classifier")) != classifier:
            continue
        rows.append(parsed)

    n_total = len(rows)
    latencies: list[float] = []
    n_gray = 0
    n_errors = 0
    gold_counts: Counter[str] = Counter()
    pairs: list[tuple[str, str]] = []

    for row in rows:
        if _is_gray(row):
            n_gray += 1
        if row.get("shadow_error") or row.get("error"):
            n_errors += 1
        lat = row.get("latency_ms")
        if not isinstance(lat, bool) and isinstance(lat, (int, float)) and math.isfinite(float(lat)):
            latencies.append(float(lat))
        g = _extract_gold(row)
        p = _extract_pred(row)
        if g is not None:
            gold_counts[g] += 1
            if p is not None and not _is_gray(row):
                pairs.append((g, p))

    n_labeled = sum(gold_counts.values())
    gray_rate = (n_gray / n_total) if n_total else 0.0
    error_rate = (n_errors / n_total) if n_total else 0.0
    p50_ms = _percentile(latencies, 50.0)
    p95_ms = _percentile(latencies, 95.0)

    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    fpr: float | None = None

    if pairs:
        if positive_label is not None:
            tp = sum(1 for g, p in pairs if g == positive_label and p == positive_label)
            fp = sum(1 for g, p in pairs if g != positive_label and p == positive_label)
            fn = sum(1 for g, p in pairs if g == positive_label and p != positive_label)
            tn = sum(1 for g, p in pairs if g != positive_label and p != positive_label)
            precision = (tp / (tp + fp)) if (tp + fp) else 0.0
            recall = (tp / (tp + fn)) if (tp + fn) else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            fpr = (fp / (fp + tn)) if (fp + tn) else 0.0
        else:
            classes = sorted(set(gold_counts.keys()))
            per_p, per_r, per_f1 = [], [], []
            for cls in classes:
                tp = sum(1 for g, p in pairs if g == cls and p == cls)
                fp = sum(1 for g, p in pairs if g != cls and p == cls)
                fn = sum(1 for g, p in pairs if g == cls and p != cls)
                pr = (tp / (tp + fp)) if (tp + fp) else 0.0
                rc = (tp / (tp + fn)) if (tp + fn) else 0.0
                per_p.append(pr)
                per_r.append(rc)
                per_f1.append((2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0)
            precision = sum(per_p) / len(per_p) if per_p else 0.0
            recall = sum(per_r) / len(per_r) if per_r else 0.0
            f1 = sum(per_f1) / len(per_f1) if per_f1 else 0.0
            fpr = 0.0

    failed_gates: list[str] = []
    if n_total < min_samples:
        failed_gates.append(f"min_samples:{n_total}<{min_samples}")
    if min_labeled > 0 and n_labeled < min_labeled:
        failed_gates.append(f"min_labeled:{n_labeled}<{min_labeled}")
    elif min_labeled > 0 and n_labeled > 0 and not pairs:
        failed_gates.append("no_evaluable_labeled_pairs")
    if min_per_class > 0:
        for cls, cnt in sorted(gold_counts.items()):
            if cnt < min_per_class:
                failed_gates.append(f"min_per_class:{cls}:{cnt}<{min_per_class}")
        if not gold_counts:
            failed_gates.append(f"min_per_class:no_labeled_rows<{min_per_class}")
    if min_precision is not None and (precision is None or precision < min_precision):
        failed_gates.append(f"min_precision:{precision}<{min_precision}")
    if min_recall is not None and (recall is None or recall < min_recall):
        failed_gates.append(f"min_recall:{recall}<{min_recall}")
    if min_f1 is not None and (f1 is None or f1 < min_f1):
        failed_gates.append(f"min_f1:{f1}<{min_f1}")
    if max_fpr is not None and (fpr is None or fpr > max_fpr):
        failed_gates.append(f"max_fpr:{fpr}>{max_fpr}")
    if max_gray_rate is not None and gray_rate > max_gray_rate:
        failed_gates.append(f"max_gray_rate:{gray_rate:.4f}>{max_gray_rate}")
    if max_p95_latency_ms is not None and (p95_ms is None or p95_ms > max_p95_latency_ms):
        failed_gates.append(f"max_p95_latency_ms:{p95_ms}>{max_p95_latency_ms}")

    promote_ready = len(failed_gates) == 0
    report: dict[str, Any] = {
        "classifier": classifier,
        "input": str(ipath),
        "n_samples": n_total,
        "n_labeled": n_labeled,
        "gold_class_counts": dict(sorted(gold_counts.items())),
        "metrics": {
            "precision": round(precision, 6) if precision is not None else None,
            "recall": round(recall, 6) if recall is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
            "fpr": round(fpr, 6) if fpr is not None else None,
            "gray_rate": round(gray_rate, 6),
            "error_rate": round(error_rate, 6),
            "latency_ms_p50": p50_ms,
            "latency_ms_p95": p95_ms,
        },
        "promote_ready": promote_ready,
        "failed_gates": failed_gates,
    }

    if update_ledger and ledger_path is not None and classifier:
        lpath = Path(ledger_path)
        lock_path = lpath.parent / f".{lpath.name}.lock"
        with file_lock(lock_path):
            ledger = load_ledger(lpath)
            entry = dict(ledger["loops"].get(classifier, {"classifier": classifier}))
            entry["shadow_report"] = {
                "checked_at_utc": utc_now_iso(),
                "promote_ready": promote_ready,
                "failed_gates": failed_gates,
                "n_samples": n_total,
                "metrics": report["metrics"],
            }
            if promote_ready:
                entry["rollout_state"] = "active"
                entry["status"] = "active"
                entry["blocker_reason"] = ""
            else:
                entry["rollout_state"] = "shadow"
                entry["status"] = "shadow"
                entry["blocker_reason"] = "; ".join(failed_gates)
            ledger["loops"][classifier] = entry
            ledger["updated_at_utc"] = utc_now_iso()
            atomic_write_json(lpath, ledger, keep_backup=True)
            report["ledger_updated"] = True

    return report
