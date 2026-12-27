"""Per-slice evaluation breakdown, regression flagging, and ranking objectives."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_classifier.loop.evaluate import gray_zone_rate
from hybrid_classifier.models import Item, Prediction
from hybrid_classifier.runtime.scorer import compute_eval_metrics


@dataclass(frozen=True)
class SliceEvaluation:
    """evaluation metrics for one metadata slice, with optional baseline comparison."""

    slice_value: str
    count: int
    positives: int
    precision: float
    recall: float
    micro_f1: float
    macro_f1: float
    gray_zone_rate: float
    baseline_micro_f1: float | None = None
    delta_micro_f1: float | None = None
    regressed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_value": self.slice_value,
            "count": self.count,
            "positives": self.positives,
            "precision": self.precision,
            "recall": self.recall,
            "micro_f1": self.micro_f1,
            "macro_f1": self.macro_f1,
            "gray_zone_rate": self.gray_zone_rate,
            "baseline_micro_f1": self.baseline_micro_f1,
            "delta_micro_f1": self.delta_micro_f1,
            "regressed": self.regressed,
        }


@dataclass(frozen=True)
class SliceBreakdown:
    """Per-slice metrics table next to the pooled score, flagging regressions."""

    slice_by: str
    profile: str
    pooled_micro_f1: float
    regression_margin: float
    slices: tuple[SliceEvaluation, ...]
    regressed_slices: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_by": self.slice_by,
            "profile": self.profile,
            "pooled_micro_f1": self.pooled_micro_f1,
            "regression_margin": self.regression_margin,
            "regressed_count": len(self.regressed_slices),
            "regressed_slices": list(self.regressed_slices),
            "slices": [s.to_dict() for s in self.slices],
        }


def extract_meta_field(metadata: Mapping[str, Any], field_path: str) -> str:
    """Read a metadata field (supporting dotted paths like meta.source)."""
    cur: Any = metadata
    for part in field_path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return "<missing>"
    if cur is None or str(cur) == "":
        return "<missing>"
    return str(cur)


def _flatten_meta_fields(metadata: Mapping[str, Any], prefix: str = "") -> set[str]:
    names: set[str] = set()
    for key, value in metadata.items():
        name = f"{prefix}{key}"
        names.add(name)
        if isinstance(value, Mapping):
            names |= _flatten_meta_fields(value, prefix=f"{name}.")
    return names


def check_slice_field(items: Sequence[Item], slice_by: str) -> None:
    """reject a --slice-by field that no row carries, listing the fields rows do carry.

    rows missing the field are allowed (they form the "<missing>" slice) as long as
    at least one row has it.
    """
    if any(extract_meta_field(item.metadata, slice_by) != "<missing>" for item in items):
        return
    available: set[str] = set()
    for item in items:
        if isinstance(item.metadata, Mapping):
            available |= _flatten_meta_fields(item.metadata)
    raise ValueError(
        f"unknown slice field {slice_by!r}: no row has it in metadata; "
        f"available metadata fields: {sorted(available)}"
    )


def load_slice_baseline(
    path: str | Path,
    *,
    profile: str | None = None,
) -> dict[str, float]:
    """Load baseline per-slice micro_f1 values from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"baseline file {path} must contain a JSON object")

    if "slice_breakdown" in raw and isinstance(raw["slice_breakdown"], Mapping):
        sb = raw["slice_breakdown"]
        target = None
        if profile is not None and profile in sb and isinstance(sb[profile], Mapping):
            target = sb[profile]
        elif "slices" in sb:
            target = sb
        elif sb:
            first = next(iter(sb.values()))
            if isinstance(first, Mapping):
                target = first
        if isinstance(target, Mapping) and isinstance(target.get("slices"), list):
            out: dict[str, float] = {}
            for row in target["slices"]:
                if isinstance(row, Mapping) and "slice_value" in row and "micro_f1" in row:
                    out[str(row["slice_value"])] = float(row["micro_f1"])
            return out

    if profile is not None and profile in raw and isinstance(raw[profile], Mapping):
        sub = raw[profile]
        if all(isinstance(v, (int, float)) for v in sub.values()):
            return {str(k): float(v) for k, v in sub.items()}

    out = {}
    for k, v in raw.items():
        if isinstance(v, (int, float)):
            out[str(k)] = float(v)
    return out


def compute_slice_breakdown(
    *,
    classifier: str,
    profile: str,
    labels: Sequence[str],
    items: Sequence[Item],
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
    slice_by: str,
    baseline_by_slice: Mapping[str, float] | None = None,
    regression_margin: float = 0.0,
) -> SliceBreakdown:
    """compute per-slice metrics next to pooled metrics and flag any regressions."""
    if not (len(items) == len(predictions) == len(gold_labels)):
        raise ValueError("items, predictions, and gold_labels must have equal length")

    pooled = compute_eval_metrics(
        classifier=classifier,
        profile=profile,
        labels=labels,
        predictions=predictions,
        gold_labels=gold_labels,
    )
    pooled_f1 = round(float(pooled.micro_f1), 4)
    margin = max(0.0, float(regression_margin))

    buckets: dict[str, list[int]] = {}
    for idx, item in enumerate(items):
        key = extract_meta_field(item.metadata, slice_by)
        buckets.setdefault(key, []).append(idx)

    slice_rows: list[SliceEvaluation] = []
    regressed_names: list[str] = []

    for s_val in sorted(buckets):
        idxs = buckets[s_val]
        sub_preds = [predictions[i] for i in idxs]
        sub_gold = [list(gold_labels[i]) for i in idxs]
        m = compute_eval_metrics(
            classifier=classifier,
            profile=profile,
            labels=labels,
            predictions=sub_preds,
            gold_labels=sub_gold,
        )
        gzr = gray_zone_rate(sub_preds, profile)
        pos_count = sum(1 for g in sub_gold if len(g) > 0)

        base_f1: float | None = None
        delta: float | None = None
        regressed = False
        if baseline_by_slice is not None and s_val in baseline_by_slice:
            base_f1 = round(float(baseline_by_slice[s_val]), 4)
            delta = round(float(m.micro_f1) - base_f1, 4)
            if delta < -margin - 1e-12:
                regressed = True
                regressed_names.append(s_val)

        slice_rows.append(
            SliceEvaluation(
                slice_value=s_val,
                count=len(idxs),
                positives=pos_count,
                precision=round(float(m.precision), 4),
                recall=round(float(m.recall), 4),
                micro_f1=round(float(m.micro_f1), 4),
                macro_f1=round(float(m.macro_f1), 4),
                gray_zone_rate=round(float(gzr), 4),
                baseline_micro_f1=base_f1,
                delta_micro_f1=delta,
                regressed=regressed,
            )
        )

    return SliceBreakdown(
        slice_by=slice_by,
        profile=profile,
        pooled_micro_f1=pooled_f1,
        regression_margin=margin,
        slices=tuple(slice_rows),
        regressed_slices=tuple(regressed_names),
    )


def format_slice_breakdown_markdown(breakdown: SliceBreakdown) -> str:
    """Render a deterministic Markdown table for one profile slice breakdown."""
    has_base = any(s.baseline_micro_f1 is not None for s in breakdown.slices)
    lines = [
        f"### Slice breakdown: {breakdown.profile} by {breakdown.slice_by} "
        f"(pooled micro_f1={breakdown.pooled_micro_f1:.4f})",
        "",
    ]
    if has_base:
        lines.append(
            "| slice | n | pos | precision | recall | micro_f1 | macro_f1 | gray | baseline | delta | status |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        )
        for s in breakdown.slices:
            b_str = f"{s.baseline_micro_f1:.4f}" if s.baseline_micro_f1 is not None else "-"
            d_str = f"{s.delta_micro_f1:+.4f}" if s.delta_micro_f1 is not None else "-"
            status = "REGRESSION" if s.regressed else "ok"
            lines.append(
                f"| {s.slice_value} | {s.count} | {s.positives} | "
                f"{s.precision:.4f} | {s.recall:.4f} | {s.micro_f1:.4f} | "
                f"{s.macro_f1:.4f} | {s.gray_zone_rate:.4f} | {b_str} | {d_str} | {status} |"
            )
    else:
        lines.append(
            "| slice | n | pos | precision | recall | micro_f1 | macro_f1 | gray |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for s in breakdown.slices:
            lines.append(
                f"| {s.slice_value} | {s.count} | {s.positives} | "
                f"{s.precision:.4f} | {s.recall:.4f} | {s.micro_f1:.4f} | "
                f"{s.macro_f1:.4f} | {s.gray_zone_rate:.4f} |"
            )
    if breakdown.regressed_slices:
        lines.append("")
        lines.append(
            "Regressions flagged: " + ", ".join(breakdown.regressed_slices)
        )
    return "\n".join(lines)


def format_eval_markdown(
    payload: Mapping[str, Any],
    slice_breakdowns: Mapping[str, SliceBreakdown],
) -> str:
    """Render pooled eval metrics alongside per-slice tables in compact Markdown."""
    lines = [
        "## evaluation summary",
        "",
        "| profile | precision | recall | micro_f1 | macro_f1 | zero_f1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pname, metrics in payload.items():
        if pname in ("slice_breakdown", "error_analysis") or not isinstance(metrics, Mapping):
            continue
        lines.append(
            f"| {pname} | {float(metrics.get('precision', 0.0)):.4f} | "
            f"{float(metrics.get('recall', 0.0)):.4f} | "
            f"{float(metrics.get('micro_f1', 0.0)):.4f} | "
            f"{float(metrics.get('macro_f1', 0.0)):.4f} | "
            f"{int(metrics.get('zero_f1_count', 0))} |"
        )
    for pname in sorted(slice_breakdowns):
        lines.append("")
        lines.append(format_slice_breakdown_markdown(slice_breakdowns[pname]))
    return "\n".join(lines)


def compute_roc_auc(
    score_rows: Sequence[Mapping[str, float]],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
) -> float:
    """compute micro-averaged ROC-AUC across (item, label) pairs without external deps."""
    pairs: list[tuple[float, int]] = []
    for row_scores, g_list in zip(score_rows, gold_labels):
        g_set = set(g_list)
        for lbl in labels:
            pairs.append((float(row_scores.get(lbl, 0.0)), 1 if lbl in g_set else 0))

    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    pairs.sort(key=lambda t: t[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(max(0.0, min(1.0, u_stat / (n_pos * n_neg))), 6)


def compute_full_recall_precision(
    score_rows: Sequence[Mapping[str, float]],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
) -> float:
    """compute maximum precision achievable at 100% recall across (item, label) pairs."""
    pos_scores: list[float] = []
    all_scores: list[float] = []
    for row_scores, g_list in zip(score_rows, gold_labels):
        g_set = set(g_list)
        for lbl in labels:
            sc = float(row_scores.get(lbl, 0.0))
            all_scores.append(sc)
            if lbl in g_set:
                pos_scores.append(sc)

    if not pos_scores:
        return 0.0
    min_pos = min(pos_scores)
    predicted_pos = sum(1 for sc in all_scores if sc >= min_pos)
    if predicted_pos <= 0:
        return 0.0
    return round(len(pos_scores) / predicted_pos, 6)
