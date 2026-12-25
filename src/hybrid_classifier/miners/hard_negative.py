"""HardNegativeMiner: mines high-confidence errors and near-boundary items from scored batches.

precision-versus-recall tradeoff:
- high_confidence_fp_threshold (default 0.70): a negative label scored >= this threshold
  is mined as a hard negative (confident false positive). lowering this threshold increases
  mining recall (captures milder false positives at the cost of larger retraining batches,
  preferring false positives in mining); raising it increases mining precision (focuses
  budget strictly on egregious errors, preferring false negatives in mining).
- high_confidence_fn_threshold (default 0.30): a gold positive label scored <= this
  threshold is mined as a hard positive (confident false negative). raising this threshold
  increases recall; lowering it increases precision.
- boundary_margin (default 0.15 around boundary_center 0.50): when include_near_boundary
  is True, items with any score in [center - margin, center + margin] are mined as
  near-boundary uncertainty samples. widening the margin increases recall; narrowing or
  disabling it increases precision.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from hybrid_classifier.miners.protocol import MinedItem
from hybrid_classifier.models import Item


@dataclass(frozen=True)
class ScoredSample:
    """one scored example with optional gold labels for error/boundary mining."""

    item: Item
    scores: Mapping[str, float]
    gold_labels: tuple[str, ...] = ()
    group: str = ""
    has_gold: bool = True


_RECORD_KEYS = frozenset(
    {"id", "item_id", "text", "labels", "gold_labels", "group", "metadata", "scores"}
)


def load_scored_jsonl(path: str | Path) -> list[ScoredSample]:
    """load scored batch records from a JSONL file."""
    samples: list[ScoredSample] = []
    for idx, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        meta = dict(row.get("metadata", {}))
        for key, val in row.items():
            # estimator targets and other record fields ride in metadata.
            if key not in _RECORD_KEYS and key not in meta:
                meta[key] = val
        if "text" in row:
            text = str(row["text"])
        elif "left" in row and "right" in row:
            text = f"{row['left']} || {row['right']}"
            meta.setdefault("left", str(row["left"]))
            meta.setdefault("right", str(row["right"]))
        else:
            raise ValueError(f"scored record {idx} is missing 'text'")
        item = Item(
            id=str(row.get("id") or row.get("item_id") or f"scored-{idx}"),
            text=text,
            metadata=meta,
        )
        scores = {str(k): float(v) for k, v in dict(row.get("scores", {})).items()}
        has_gold = "labels" in row or "gold_labels" in row
        raw_gold = row.get("gold_labels", row.get("labels", ()))
        group = str(row.get("group") or meta.get("group") or "")
        samples.append(
            ScoredSample(
                item=item,
                scores=scores,
                gold_labels=tuple(str(x) for x in raw_gold),
                group=group,
                has_gold=has_gold,
            )
        )
    return samples


class HardNegativeMiner:
    """mines high-confidence errors and near-boundary items under a strict budget."""

    name = "hard_negative"

    def __init__(
        self,
        *,
        samples: Sequence[ScoredSample] | None = None,
        path: str | Path | None = None,
        high_confidence_fp_threshold: float = 0.70,
        high_confidence_fn_threshold: float = 0.30,
        boundary_center: float = 0.50,
        boundary_margin: float = 0.15,
        include_near_boundary: bool = True,
        dedupe_by_content: bool = True,
    ) -> None:
        if not (0.0 <= high_confidence_fn_threshold <= high_confidence_fp_threshold <= 1.0):
            raise ValueError(
                "thresholds must satisfy 0 <= high_confidence_fn_threshold "
                "<= high_confidence_fp_threshold <= 1"
            )
        if not (0.0 <= boundary_center <= 1.0) or boundary_margin < 0.0:
            raise ValueError("boundary_center must be in [0, 1] and boundary_margin >= 0")
        self._samples = list(samples) if samples is not None else None
        self.path = Path(path) if path is not None else None
        self.high_confidence_fp_threshold = float(high_confidence_fp_threshold)
        self.high_confidence_fn_threshold = float(high_confidence_fn_threshold)
        self.boundary_center = float(boundary_center)
        self.boundary_margin = float(boundary_margin)
        self.include_near_boundary = bool(include_near_boundary)
        self.dedupe_by_content = bool(dedupe_by_content)

    def _load_samples(self) -> list[ScoredSample]:
        if self._samples is not None:
            return list(self._samples)
        if self.path is not None and self.path.is_file():
            return load_scored_jsonl(self.path)
        return []

    def _evaluate_sample(self, sample: ScoredSample) -> MinedItem | None:
        if not sample.scores:
            return None
        gold = set(sample.gold_labels)
        best_priority = -1.0
        best_reason = ""
        details: dict[str, Any] = {}

        if sample.has_gold:
            for lbl, prob in sample.scores.items():
                if lbl not in gold and prob >= self.high_confidence_fp_threshold:
                    # confident false positive (hard negative): rank by confidence above 0.5.
                    sev = 2.0 + float(prob)
                    if sev > best_priority:
                        best_priority = sev
                        best_reason = "hard_negative_fp"
                        details = {"label": lbl, "score": round(float(prob), 4)}
                elif lbl in gold and prob <= self.high_confidence_fn_threshold:
                    # confident false negative (hard positive): rank by (1 - prob).
                    sev = 2.0 + (1.0 - float(prob))
                    if sev > best_priority:
                        best_priority = sev
                        best_reason = "hard_positive_fn"
                        details = {"label": lbl, "score": round(float(prob), 4)}

        if best_priority < 0.0 and self.include_near_boundary:
            for lbl, prob in sample.scores.items():
                dist = abs(float(prob) - self.boundary_center)
                if dist <= self.boundary_margin:
                    # closer to the decision boundary gets higher priority in [0, 1].
                    sev = 1.0 - (dist / max(self.boundary_margin, 1e-9))
                    if sev > best_priority:
                        best_priority = sev
                        best_reason = "near_boundary"
                        details = {"label": lbl, "score": round(float(prob), 4)}

        if best_priority < 0.0:
            return None

        return MinedItem(
            item=sample.item,
            labels=tuple(sample.gold_labels),
            group=sample.group,
            source=self.name,
            reason=best_reason,
            priority=round(best_priority, 4),
            has_label=sample.has_gold,
            metadata=details,
        )

    def mine_items(self, limit: int = 200) -> list[MinedItem]:
        if limit <= 0:
            return []
        candidates: list[MinedItem] = []
        seen_ids: set[str] = set()
        seen_shas: set[str] = set()

        for sample in self._load_samples():
            mined = self._evaluate_sample(sample)
            if mined is None:
                continue
            if mined.item.id in seen_ids:
                continue
            if self.dedupe_by_content and mined.item.content_sha in seen_shas:
                continue
            seen_ids.add(mined.item.id)
            seen_shas.add(mined.item.content_sha)
            candidates.append(mined)

        candidates.sort(key=lambda m: (-m.priority, m.item.id))
        return candidates[:limit]

    def mine(self, limit: int = 200) -> Iterable[Item]:
        return [m.item for m in self.mine_items(limit)]
