"""EscalationLogMiner: mines gray-zone items and judge verdicts from JSONL logs.

precision-versus-recall tradeoff:
- require_verdict=True (default for automated retraining): precision-biased. only items
  that carry an explicit judge verdict (accepted_labels or rejected_labels) are emitted
  so unverified gray-zone guesses do not corrupt the training split. prefers false
  negatives (skipping an unjudged gray item) over false positives (noisy labels).
- require_verdict=False (for human/judge labeling queues): recall-biased. emits every
  gray-zone or escalated record so active-learning queues capture borderline failure
  modes. prefers false positives (extra review items) over false negatives (missed drift).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from hybrid_classifier.miners.protocol import MinedItem
from hybrid_classifier.models import Item


_RECORD_KEYS = frozenset(
    {"id", "item_id", "text", "labels", "group", "metadata", "verdict", "accepted_labels", "judge_labels"}
)


def _expand_jsonl_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    raw_list: list[Path] = (
        [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    )
    out: list[Path] = []
    for p in raw_list:
        if p.is_dir():
            out.extend(sorted(x for x in p.rglob("*.jsonl") if x.is_file()))
        elif p.is_file():
            out.append(p)
    return out


class EscalationLogMiner:
    """reads JSONL escalation/telemetry logs to mine gray-zone items and judge verdicts."""

    name = "escalation_log"

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        classifier: str | None = None,
        only_escalated: bool = True,
        require_verdict: bool = True,
        dedupe_by_content: bool = True,
    ) -> None:
        self.paths = (
            (Path(paths),) if isinstance(paths, (str, Path)) else tuple(Path(p) for p in paths)
        )
        self.classifier = classifier
        self.only_escalated = bool(only_escalated)
        self.require_verdict = bool(require_verdict)
        self.dedupe_by_content = bool(dedupe_by_content)

    def _parse_record(self, row: dict[str, Any], line_no: int, path: Path) -> MinedItem | None:
        if self.classifier is not None:
            rec_clf = row.get("classifier")
            if rec_clf is not None and str(rec_clf) != self.classifier:
                return None

        verdict = row.get("verdict") if isinstance(row.get("verdict"), dict) else None
        escalated = bool(
            row.get("escalated")
            or row.get("judge_called")
            or row.get("escalation_status") == "judged"
            or verdict is not None
        )
        gray_labels = tuple(str(x) for x in row.get("gray_labels", ()))
        if self.only_escalated and not (escalated or gray_labels):
            return None

        has_verdict = False
        labels: tuple[str, ...] = ()
        if verdict is not None and (
            "accepted_labels" in verdict or "rejected_labels" in verdict
        ):
            has_verdict = True
            labels = tuple(str(x) for x in verdict.get("accepted_labels", ()))
        elif "accepted_labels" in row or "judge_labels" in row:
            has_verdict = True
            raw_lbls = row.get("accepted_labels", row.get("judge_labels", ()))
            labels = tuple(str(x) for x in raw_lbls)
        elif "labels" in row and not self.require_verdict:
            labels = tuple(str(x) for x in row.get("labels", ()))

        if self.require_verdict and not has_verdict:
            return None

        meta = dict(row.get("metadata", {}))
        for key, val in row.items():
            # estimator targets and other record fields ride in metadata.
            if key not in _RECORD_KEYS and key not in meta:
                meta[key] = val
        if "text" in row and row["text"] is not None:
            text = str(row["text"])
        elif "left" in row and "right" in row:
            text = f"{row['left']} || {row['right']}"
            meta.setdefault("left", str(row["left"]))
            meta.setdefault("right", str(row["right"]))
        else:
            return None

        item_id = str(row.get("item_id") or row.get("id") or f"esc-{path.stem}-{line_no}")
        group = str(row.get("group") or meta.get("group") or "")
        priority = 1.0 if has_verdict else 0.5
        if gray_labels:
            priority += min(0.5, 0.1 * len(gray_labels))
        reason = "judge_verdict" if has_verdict else "gray_zone"
        return MinedItem(
            item=Item(id=item_id, text=text, metadata=meta),
            labels=labels,
            group=group,
            source=f"{self.name}:{path.name}",
            reason=reason,
            priority=round(priority, 4),
            has_label=has_verdict,
            metadata={"gray_labels": list(gray_labels), "escalated": escalated},
        )

    def mine_items(self, limit: int = 200) -> list[MinedItem]:
        if limit <= 0:
            return []
        files = _expand_jsonl_paths(self.paths)
        candidates: list[MinedItem] = []
        seen_ids: set[str] = set()
        seen_shas: set[str] = set()

        for path in files:
            for idx, raw_line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                mined = self._parse_record(row, idx, path)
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


def escalation_log_records(
    predictions: Sequence[Any],
    items: Sequence[Item],
) -> list[dict[str, Any]]:
    """build escalation-log rows for predictions that entered the gray zone.

    each row uses the JSONL shape EscalationLogMiner reads: item_id, id, text, group,
    metadata, classifier, scores, gray_labels, escalated, judge_called,
    escalation_status, and, when the judge settled the item, verdict with
    accepted_labels and rejected_labels. items are matched to predictions by item id,
    falling back to position.
    """
    by_id: dict[str, Item] = {}
    for item in items:
        by_id.setdefault(item.id, item)
    rows: list[dict[str, Any]] = []
    for idx, pred in enumerate(predictions):
        escalations = tuple(getattr(pred, "escalations", ()) or ())
        if not escalations:
            continue
        esc = escalations[0]
        item = by_id.get(pred.item_id)
        if item is None and idx < len(items):
            item = items[idx]
        if item is None:
            continue
        meta = dict(item.metadata)
        row: dict[str, Any] = {
            "classifier": pred.classifier,
            "id": pred.item_id,
            "item_id": pred.item_id,
            "text": item.text,
            "group": str(meta.get("group", "") or ""),
            "metadata": meta,
            "scores": {k: round(float(v), 6) for k, v in dict(esc.scores).items()},
            "gray_labels": list(esc.gray_labels),
            "profiles": list(esc.profiles),
            "escalated": True,
            "judge_called": bool(esc.judge_called),
            "escalation_status": str(esc.escalation_status),
        }
        verdict = esc.verdict
        if verdict is not None:
            row["verdict"] = {
                "accepted_labels": list(verdict.accepted_labels),
                "rejected_labels": list(verdict.rejected_labels),
                "judge_id": verdict.judge_id,
                "confidence": float(verdict.confidence),
            }
        rows.append(row)
    return rows


def write_escalation_log(
    path: str | Path,
    predictions: Sequence[Any],
    items: Sequence[Item],
) -> int:
    """append gray-zone escalation rows to a JSONL log; returns the number written."""
    rows = escalation_log_records(predictions, items)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)
