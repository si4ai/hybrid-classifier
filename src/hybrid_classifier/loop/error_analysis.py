"""top-miss error-analysis dumps and privacy-safe per-example error signatures."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Literal, Mapping, Sequence

from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.models import Item, OperatingProfile, Prediction


@dataclass(frozen=True)
class MissRecord:
    """one false positive or false negative item-label error ranked by severity."""

    item_id: str
    kind: Literal["false_positive", "false_negative"]
    label: str
    true_labels: tuple[str, ...]
    predicted_labels: tuple[str, ...]
    score: float
    threshold: float
    confidence_margin: float
    snippet: str | None = None

    def to_dict(self, *, include_snippet: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "item_id": self.item_id,
            "kind": self.kind,
            "label": self.label,
            "true_labels": list(self.true_labels),
            "predicted_labels": list(self.predicted_labels),
            "score": round(float(self.score), 6),
            "threshold": round(float(self.threshold), 6),
            "confidence_margin": round(float(self.confidence_margin), 6),
        }
        if include_snippet and self.snippet is not None:
            out["snippet"] = self.snippet
        return out


@dataclass(frozen=True)
class ErrorAnalysisReport:
    """top-k worst false positives and false negatives for one evaluated split."""

    profile: str
    split: str
    total_items: int
    total_false_positives: int
    total_false_negatives: int
    top_k: int
    include_text: bool
    worst_false_positives: tuple[MissRecord, ...]
    worst_false_negatives: tuple[MissRecord, ...]
    per_label_errors: dict[str, dict[str, int]]

    def to_dict(self, *, include_snippet: bool | None = None) -> dict[str, Any]:
        show_snippet = self.include_text if include_snippet is None else bool(include_snippet)
        return {
            "profile": self.profile,
            "split": self.split,
            "total_items": self.total_items,
            "total_false_positives": self.total_false_positives,
            "total_false_negatives": self.total_false_negatives,
            "top_k": self.top_k,
            "include_text": show_snippet,
            "worst_false_positives": [
                m.to_dict(include_snippet=show_snippet) for m in self.worst_false_positives
            ],
            "worst_false_negatives": [
                m.to_dict(include_snippet=show_snippet) for m in self.worst_false_negatives
            ],
            "per_label_errors": {
                k: dict(v) for k, v in sorted(self.per_label_errors.items())
            },
        }


def _truncate_snippet(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 3)].rstrip() + "..."


def _extract_item(entry: LabeledRow | Item) -> Item:
    return entry.item if isinstance(entry, LabeledRow) else entry


def collect_top_misses(
    rows_or_items: Sequence[LabeledRow | Item],
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
    *,
    profile_name: str,
    operating_profile: OperatingProfile | None = None,
    split: str = "eval",
    top_k: int = 10,
    include_text: bool = False,
    max_snippet_chars: int = 120,
) -> ErrorAnalysisReport:
    """collect the top-k worst false positives and false negatives for debugging."""

    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    fps: list[MissRecord] = []
    fns: list[MissRecord] = []
    per_label: dict[str, dict[str, int]] = {}

    for entry, pred, gold in zip(rows_or_items, predictions, gold_labels):
        item = _extract_item(entry)
        pdec = pred.for_profile(profile_name)
        accepted = set(pdec.accepted_labels)
        gold_set = set(gold)
        all_lbls = sorted(set(pred.scores.keys()) | accepted | gold_set)
        snippet = (
            _truncate_snippet(item.text, max_snippet_chars)
            if include_text and item.text
            else None
        )
        for lbl in all_lbls:
            score = float(pred.scores.get(lbl, 0.0))
            band = operating_profile.band_for(lbl) if operating_profile is not None else None
            if lbl in accepted and lbl not in gold_set:
                thresh = float(band.low) if band is not None else 0.5
                counts = per_label.setdefault(lbl, {"fp": 0, "fn": 0})
                counts["fp"] += 1
                fps.append(
                    MissRecord(
                        item_id=item.id,
                        kind="false_positive",
                        label=lbl,
                        true_labels=tuple(sorted(gold_set)),
                        predicted_labels=tuple(sorted(accepted)),
                        score=score,
                        threshold=thresh,
                        confidence_margin=score - thresh,
                        snippet=snippet,
                    )
                )
            elif lbl not in accepted and lbl in gold_set:
                thresh = float(band.high) if band is not None else 0.5
                counts = per_label.setdefault(lbl, {"fp": 0, "fn": 0})
                counts["fn"] += 1
                fns.append(
                    MissRecord(
                        item_id=item.id,
                        kind="false_negative",
                        label=lbl,
                        true_labels=tuple(sorted(gold_set)),
                        predicted_labels=tuple(sorted(accepted)),
                        score=score,
                        threshold=thresh,
                        confidence_margin=thresh - score,
                        snippet=snippet,
                    )
                )

    fps.sort(key=lambda m: (-m.confidence_margin, -m.score, m.item_id, m.label))
    fns.sort(key=lambda m: (-m.confidence_margin, m.score, m.item_id, m.label))

    return ErrorAnalysisReport(
        profile=profile_name,
        split=split,
        total_items=len(predictions),
        total_false_positives=len(fps),
        total_false_negatives=len(fns),
        top_k=top_k,
        include_text=bool(include_text),
        worst_false_positives=tuple(fps[:top_k]),
        worst_false_negatives=tuple(fns[:top_k]),
        per_label_errors=per_label,
    )


def strip_error_analysis_text(report: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """return a copy of an error_analysis dict guaranteed to contain no raw text snippets."""

    if report is None:
        return None
    out = dict(report)
    out["include_text"] = False
    for key in ("worst_false_positives", "worst_false_negatives"):
        rows = report.get(key, ())
        out[key] = [{k: v for k, v in dict(r).items() if k != "snippet"} for r in rows]
    return out


def build_error_signature(
    rows_or_items: Sequence[LabeledRow | Item],
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
    *,
    profile_name: str,
    labels: Sequence[str],
    split: str = "eval",
) -> dict[str, Any]:
    """build a compact, payload-free error signature for complementarity analysis.

    never stores raw text or metadata: only opaque item ids, split hash, missed item ids,
    and per-label F1 scores so hc collate can compute pairwise error complementarity.
    """

    item_ids: list[str] = []
    missed_ids: list[str] = []
    per_label_counts: dict[str, list[int]] = {lbl: [0, 0, 0] for lbl in labels}  # tp, fp, fn
    per_label_missed: dict[str, list[str]] = {lbl: [] for lbl in labels}

    for entry, pred, gold in zip(rows_or_items, predictions, gold_labels):
        item = _extract_item(entry)
        item_ids.append(item.id)
        pdec = pred.for_profile(profile_name)
        pred_set = set(pdec.accepted_labels)
        gold_set = set(gold)
        if pred_set != gold_set:
            missed_ids.append(item.id)
        for lbl in labels:
            in_pred = lbl in pred_set
            in_gold = lbl in gold_set
            if in_pred and in_gold:
                per_label_counts[lbl][0] += 1
            elif in_pred and not in_gold:
                per_label_counts[lbl][1] += 1
                per_label_missed[lbl].append(item.id)
            elif not in_pred and in_gold:
                per_label_counts[lbl][2] += 1
                per_label_missed[lbl].append(item.id)

    per_label_f1: dict[str, float] = {}
    for lbl, (tp, fp, fn) in per_label_counts.items():
        denom = 2 * tp + fp + fn
        per_label_f1[lbl] = round((2.0 * tp / denom) if denom > 0 else 0.0, 6)

    split_hash = hashlib.sha256(
        json.dumps(sorted(item_ids), separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]

    return {
        "split": split,
        "split_hash": split_hash,
        "n_items": len(item_ids),
        "missed_count": len(missed_ids),
        "missed_ids": sorted(missed_ids),
        "per_label_f1": per_label_f1,
        "per_label_missed_counts": {k: len(v) for k, v in sorted(per_label_missed.items())},
    }
