"""Single-shot locked-test evaluation, seen/unseen group deltas, and declarative promotion gates."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from hybrid_classifier.config.schema import PromotionGatesConfig
from hybrid_classifier.models import Item, Prediction


class TestOnceError(ValueError):
    """raised when a locked test split has already been evaluated for this selection."""


@dataclass(frozen=True)
class GateCheckResult:
    name: str
    passed: bool
    actual: Any
    threshold: Any
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "actual": self.actual,
            "threshold": self.threshold,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PromotionGateReport:
    passed: bool
    checks: tuple[GateCheckResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }


def roc_auc(y_true: Sequence[float], y_score: Sequence[float]) -> float | None:
    """Exact rank-based ROC-AUC in pure Python; returns None for single-class slices."""
    pairs = [(float(s), 1 if float(y) >= 0.5 else 0) for y, s in zip(y_true, y_score)]
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda t: t[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        pos_in_tie = sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j + 1
    u = rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return u / float(n_pos * n_neg)


def compute_eval_metrics(
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
    profile: str,
    *,
    latencies_ms: Sequence[float] | None = None,
    artifact_bytes: int = 0,
) -> dict[str, Any]:
    """compute micro/macro F1, precision, recall, ROC-AUC, brier, NLL, zero-LLM rate, latency."""
    tp = fp = fn = 0
    gray_items = 0
    y_true: list[float] = []
    y_score: list[float] = []
    per_label: dict[str, list[int]] = {lbl: [0, 0, 0] for lbl in labels}

    for pred, gold in zip(predictions, gold_labels):
        gold_set = set(gold)
        decision = pred.by_profile.get(profile)
        accepted = set(decision.accepted_labels) if decision is not None else set()
        if decision is not None and decision.gray_labels:
            gray_items += 1
        tp += len(accepted & gold_set)
        fp += len(accepted - gold_set)
        fn += len(gold_set - accepted)
        scores = pred.scores or {}
        for lbl in labels:
            y = 1.0 if lbl in gold_set else 0.0
            p = min(max(float(scores.get(lbl, 0.0)), 1e-9), 1.0 - 1e-9)
            y_true.append(y)
            y_score.append(p)
            if lbl in accepted and lbl in gold_set:
                per_label[lbl][0] += 1
            elif lbl in accepted and lbl not in gold_set:
                per_label[lbl][1] += 1
            elif lbl not in accepted and lbl in gold_set:
                per_label[lbl][2] += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    macro_f1s: list[float] = []
    for ltp, lfp, lfn in per_label.values():
        lp = ltp / (ltp + lfp) if (ltp + lfp) else 0.0
        lr = ltp / (ltp + lfn) if (ltp + lfn) else 0.0
        macro_f1s.append((2.0 * lp * lr / (lp + lr)) if (lp + lr) else 0.0)
    macro_f1 = sum(macro_f1s) / float(len(macro_f1s)) if macro_f1s else 0.0

    n_items = len(predictions)
    gray_rate = gray_items / float(n_items) if n_items else 0.0
    zero_llm_rate = 1.0 - gray_rate
    auc = roc_auc(y_true, y_score)
    brier = (
        sum((p - y) ** 2 for p, y in zip(y_score, y_true)) / float(len(y_true))
        if y_true
        else 0.0
    )
    nll = (
        -sum(y * math.log(p) + (1.0 - y) * math.log(1.0 - p) for p, y in zip(y_score, y_true))
        / float(len(y_true))
        if y_true
        else 0.0
    )
    med_lat = float(median(latencies_ms)) if latencies_ms else None

    out: dict[str, Any] = {
        "n_items": n_items,
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "brier": round(brier, 6),
        "nll": round(nll, 6),
        "gray_rate": round(gray_rate, 4),
        "zero_llm_rate": round(zero_llm_rate, 4),
    }
    if med_lat is not None:
        out["median_latency_ms"] = round(med_lat, 4)
    if artifact_bytes > 0:
        out["artifact_bytes"] = int(artifact_bytes)
    return out


def evaluate_seen_unseen(
    items: Sequence[Item],
    raw_rows: Sequence[Mapping[str, Any]] | None,
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
    profile: str,
    *,
    group_by: str,
    train_groups: set[str],
) -> dict[str, dict[str, Any]]:
    """Split evaluation metrics into groups seen in train vs unseen in train."""
    seen_p: list[Prediction] = []
    seen_g: list[Sequence[str]] = []
    unseen_p: list[Prediction] = []
    unseen_g: list[Sequence[str]] = []

    for idx, (it, pred, gold) in enumerate(zip(items, predictions, gold_labels)):
        grp = it.metadata.get(group_by)
        if grp is None and raw_rows is not None and idx < len(raw_rows):
            grp = raw_rows[idx].get(group_by)
        key = str(grp) if grp is not None else ""
        if key in train_groups:
            seen_p.append(pred)
            seen_g.append(gold)
        else:
            unseen_p.append(pred)
            unseen_g.append(gold)

    return {
        "seen": compute_eval_metrics(seen_p, seen_g, labels, profile),
        "unseen": compute_eval_metrics(unseen_p, unseen_g, labels, profile),
    }


def _baseline_metric(baseline: Mapping[str, Any] | None, keys: Sequence[str]) -> float | None:
    if not baseline:
        return None
    for k in keys:
        if k in baseline and baseline[k] is not None:
            return float(baseline[k])
    overall = baseline.get("overall")
    if isinstance(overall, Mapping):
        for k in keys:
            if k in overall and overall[k] is not None:
                return float(overall[k])
    return None


def compute_deltas(
    overall: Mapping[str, Any],
    seen_unseen: Mapping[str, Mapping[str, Any]] | None,
    baseline: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """compute overall, seen, and unseen deltas against a baseline metrics JSON."""
    if not baseline:
        return {}
    deltas: dict[str, Any] = {}
    base_f1 = _baseline_metric(baseline, ("micro_f1", "f1"))
    if base_f1 is not None and overall.get("micro_f1") is not None:
        deltas["overall_f1_delta"] = round(float(overall["micro_f1"]) - base_f1, 4)
    base_auc = _baseline_metric(baseline, ("roc_auc", "auc"))
    if base_auc is not None and overall.get("roc_auc") is not None:
        deltas["overall_auc_delta"] = round(float(overall["roc_auc"]) - base_auc, 4)
    if seen_unseen:
        for split_name in ("seen", "unseen"):
            b_sub = baseline.get(split_name)
            c_sub = seen_unseen.get(split_name)
            if isinstance(b_sub, Mapping) and isinstance(c_sub, Mapping):
                bf1 = _baseline_metric(b_sub, ("micro_f1", "f1"))
                if bf1 is not None and c_sub.get("micro_f1") is not None:
                    deltas[f"{split_name}_f1_delta"] = round(float(c_sub["micro_f1"]) - bf1, 4)
                bauc = _baseline_metric(b_sub, ("roc_auc", "auc"))
                if bauc is not None and c_sub.get("roc_auc") is not None:
                    deltas[f"{split_name}_auc_delta"] = round(float(c_sub["roc_auc"]) - bauc, 4)
    return deltas


def acquire_test_once_guard(
    marker_path: str | Path,
    *,
    selection_digest: str,
    test_sha256: str,
) -> Path:
    """atomically claim single-shot locked-test evaluation; fail closed on repeat."""
    path = Path(marker_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"selection_digest": selection_digest, "test_sha256": test_sha256},
        sort_keys=True,
    ) + "\n"
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise TestOnceError(
            f"locked test split already evaluated (test_once guard exists at {path}); "
            "locked test splits are single-shot after threshold locking"
        ) from exc
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    return path


def selection_digest_for(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def evaluate_promotion_gates(
    *,
    overall: Mapping[str, Any],
    seen_unseen: Mapping[str, Mapping[str, Any]] | None,
    stance_metrics: Mapping[str, Mapping[str, Any]],
    deltas: Mapping[str, Any],
    gates: PromotionGatesConfig,
) -> PromotionGateReport:
    """Evaluate declarative [classifiers.<name>.gates] criteria against test metrics."""
    checks: list[GateCheckResult] = []

    if gates.min_f1 is not None:
        val = float(overall.get("micro_f1", 0.0))
        ok = val >= gates.min_f1
        checks.append(GateCheckResult("min_f1", ok, val, gates.min_f1, f"micro_f1 {val} >= {gates.min_f1}"))

    if gates.min_auc is not None:
        val = overall.get("roc_auc")
        ok = val is not None and float(val) >= gates.min_auc
        checks.append(GateCheckResult("min_auc", ok, val, gates.min_auc, f"roc_auc {val} >= {gates.min_auc}"))

    if gates.min_f1_delta is not None:
        val = deltas.get("overall_f1_delta")
        ok = val is not None and float(val) >= gates.min_f1_delta
        checks.append(
            GateCheckResult(
                "min_f1_delta",
                ok,
                val,
                gates.min_f1_delta,
                f"overall_f1_delta {val} >= {gates.min_f1_delta}",
            )
        )

    if gates.min_auc_delta is not None:
        val = deltas.get("overall_auc_delta")
        ok = val is not None and float(val) >= gates.min_auc_delta
        checks.append(
            GateCheckResult(
                "min_auc_delta",
                ok,
                val,
                gates.min_auc_delta,
                f"overall_auc_delta {val} >= {gates.min_auc_delta}",
            )
        )

    if gates.unseen_f1_floor is not None:
        unseen = (seen_unseen or {}).get("unseen", {})
        val = unseen.get("micro_f1") if unseen.get("n_items", 0) > 0 else None
        ok = val is not None and float(val) >= gates.unseen_f1_floor
        checks.append(
            GateCheckResult(
                "unseen_f1_floor",
                ok,
                val,
                gates.unseen_f1_floor,
                f"unseen micro_f1 {val} >= {gates.unseen_f1_floor}",
            )
        )

    if gates.recall_stance_floor is not None:
        rec_m = stance_metrics.get("recall") or {}
        val = rec_m.get("recall")
        ok = val is not None and float(val) >= gates.recall_stance_floor
        checks.append(
            GateCheckResult(
                "recall_stance_floor",
                ok,
                val,
                gates.recall_stance_floor,
                f"recall stance recall {val} >= {gates.recall_stance_floor}",
            )
        )

    if gates.precision_stance_floor is not None:
        prec_m = stance_metrics.get("precision") or {}
        val = prec_m.get("precision")
        ok = val is not None and float(val) >= gates.precision_stance_floor
        checks.append(
            GateCheckResult(
                "precision_stance_floor",
                ok,
                val,
                gates.precision_stance_floor,
                f"precision stance precision {val} >= {gates.precision_stance_floor}",
            )
        )

    if gates.min_zero_llm_rate is not None:
        val = float(overall.get("zero_llm_rate", 0.0))
        ok = val >= gates.min_zero_llm_rate
        checks.append(
            GateCheckResult(
                "min_zero_llm_rate",
                ok,
                val,
                gates.min_zero_llm_rate,
                f"zero_llm_rate {val} >= {gates.min_zero_llm_rate}",
            )
        )

    if gates.max_latency_ms is not None:
        val = overall.get("median_latency_ms")
        ok = val is not None and float(val) <= gates.max_latency_ms
        checks.append(
            GateCheckResult(
                "max_latency_ms",
                ok,
                val,
                gates.max_latency_ms,
                f"median_latency_ms {val} <= {gates.max_latency_ms}",
            )
        )

    if gates.max_artifact_bytes is not None:
        val = overall.get("artifact_bytes")
        ok = val is not None and int(val) <= gates.max_artifact_bytes
        checks.append(
            GateCheckResult(
                "max_artifact_bytes",
                ok,
                val,
                gates.max_artifact_bytes,
                f"artifact_bytes {val} <= {gates.max_artifact_bytes}",
            )
        )

    passed = all(c.passed for c in checks)
    return PromotionGateReport(passed=passed, checks=tuple(checks))
