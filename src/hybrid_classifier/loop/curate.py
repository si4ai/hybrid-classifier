"""Stage 1: curate and mine labeled rows into strictly disjoint train and held-out splits.

Leakage guard: no item id, content hash, or group (for example a repository) may appear in
both the train split and the held-out split. Every later stage reads splits only through
CuratedSplit, which re-checks disjointness on construction, so a held-out row can never be
trained or calibrated on.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from hybrid_classifier.models import Item


class SplitLeakError(ValueError):
    """Raised when held-out data overlaps training data."""


@dataclass(frozen=True)
class LabeledRow:
    """One labeled example; group ties related rows (for example one repository) together."""

    item: Item
    labels: tuple[str, ...]
    group: str = ""

    @property
    def group_key(self) -> str:
        return self.group or self.item.content_sha


@dataclass(frozen=True)
class CuratedSplit:
    """Disjoint train and held-out rows for one classifier."""

    classifier: str
    train: tuple[LabeledRow, ...]
    heldout: tuple[LabeledRow, ...]
    dropped_duplicates: int = 0
    split_method: str = "explicit"

    def __post_init__(self) -> None:
        assert_disjoint(self.train, self.heldout)
        if not self.train:
            raise ValueError("train split is empty")
        if not self.heldout:
            raise ValueError("held-out split is empty")

    @property
    def manifest_hash(self) -> str:
        payload = {
            "train": sorted(r.item.content_sha for r in self.train),
            "heldout": sorted(r.item.content_sha for r in self.heldout),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def rows_from_records(records: Iterable[dict[str, Any]]) -> list[LabeledRow]:
    """Convert JSONL-style records ({id, text, labels, group?}) to labeled rows."""

    rows: list[LabeledRow] = []
    for idx, rec in enumerate(records, start=1):
        if "text" not in rec:
            raise ValueError(f"record {idx} is missing 'text'")
        meta = dict(rec.get("metadata", {}))
        for key, val in rec.items():
            # Estimator targets (and other numeric top-level fields) ride in metadata.
            if key not in {"id", "text", "labels", "group", "metadata"} and key not in meta:
                meta[key] = val
        group = str(rec.get("group", meta.get("group", "")) or "")
        rows.append(
            LabeledRow(
                item=Item(id=str(rec.get("id", f"row-{idx}")), text=str(rec["text"]), metadata=meta),
                labels=tuple(str(x) for x in rec.get("labels", [])),
                group=group,
            )
        )
    return rows


def load_rows_jsonl(path: str | Path) -> list[LabeledRow]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return rows_from_records(records)


def find_leaks(
    train: Sequence[LabeledRow], heldout: Sequence[LabeledRow]
) -> dict[str, list[str]]:
    """Return overlapping ids, content hashes, and groups between the two splits."""

    train_ids = {r.item.id for r in train}
    train_shas = {r.item.content_sha for r in train}
    train_groups = {r.group for r in train if r.group}
    return {
        "ids": sorted(train_ids & {r.item.id for r in heldout}),
        "content_shas": sorted(train_shas & {r.item.content_sha for r in heldout}),
        "groups": sorted(train_groups & {r.group for r in heldout if r.group}),
    }


def assert_disjoint(train: Sequence[LabeledRow], heldout: Sequence[LabeledRow]) -> None:
    leaks = find_leaks(train, heldout)
    bad = {k: v for k, v in leaks.items() if v}
    if bad:
        raise SplitLeakError(f"held-out leak into train split: {bad}")


def dedupe(rows: Sequence[LabeledRow]) -> tuple[list[LabeledRow], int]:
    """Drop repeated ids or identical content, keeping the first occurrence."""

    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    out: list[LabeledRow] = []
    for row in rows:
        if row.item.id in seen_ids or row.item.content_sha in seen_shas:
            continue
        seen_ids.add(row.item.id)
        seen_shas.add(row.item.content_sha)
        out.append(row)
    return out, len(rows) - len(out)


def _stable_bucket(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


class CurateStage:
    """Builds a disjoint CuratedSplit from mined/labeled rows.

    With an explicit held-out set, rows are only checked (and held-out groups are removed
    from train is NOT done silently: any overlap is an error so leaks are visible).
    Without one, rows are split deterministically by group hash so a group never straddles
    the split.
    """

    name = "curate"

    def __init__(self, *, heldout_fraction: float = 0.25, seed: int = 0) -> None:
        if not (0.0 < heldout_fraction < 1.0):
            raise ValueError("heldout_fraction must be between 0 and 1")
        self.heldout_fraction = heldout_fraction
        self.seed = seed

    def run(
        self,
        classifier: str,
        rows: Sequence[LabeledRow],
        heldout_rows: Sequence[LabeledRow] | None = None,
    ) -> CuratedSplit:
        pool, dropped = dedupe(rows)
        if heldout_rows is not None:
            heldout, heldout_dropped = dedupe(heldout_rows)
            # Content duplicated across the provided files is a leak, not a duplicate to drop.
            assert_disjoint(pool, heldout)
            return CuratedSplit(
                classifier=classifier,
                train=tuple(pool),
                heldout=tuple(heldout),
                dropped_duplicates=dropped + heldout_dropped,
                split_method="explicit_heldout",
            )

        train: list[LabeledRow] = []
        heldout = []
        for row in pool:
            if _stable_bucket(row.group_key, self.seed) < self.heldout_fraction:
                heldout.append(row)
            else:
                train.append(row)
        if pool and (not train or not heldout):
            # Tiny inputs: fall back to a deterministic row split so both sides are non-empty.
            ordered = sorted(pool, key=lambda r: _stable_bucket(r.item.content_sha, self.seed))
            cut = max(1, int(round(len(ordered) * self.heldout_fraction)))
            cut = min(cut, len(ordered) - 1) if len(ordered) > 1 else 0
            heldout = ordered[:cut]
            heldout_ids = {id(r) for r in heldout}
            train = [r for r in ordered if id(r) not in heldout_ids]
            # Group safety: move any train row sharing a held-out group into held-out.
            held_groups = {r.group for r in heldout if r.group}
            moved = [r for r in train if r.group and r.group in held_groups]
            if moved:
                train = [r for r in train if r not in moved]
                heldout = heldout + moved
        return CuratedSplit(
            classifier=classifier,
            train=tuple(train),
            heldout=tuple(heldout),
            dropped_duplicates=dropped,
            split_method="group_hash",
        )
