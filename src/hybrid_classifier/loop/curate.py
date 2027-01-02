"""Stage 1: curate and mine labeled rows into strictly disjoint train and held-out splits.

Leakage guard: no item id, content hash, or group (for example a repository) may appear in
both the train split and the held-out split. Every later stage reads splits only through
CuratedSplit, which re-checks disjointness on construction, so a held-out row can never be
trained or calibrated on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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


def adapt_rows(adapter: Any, rows: Sequence[LabeledRow]) -> list[LabeledRow]:
    """return rows whose items carry the configured FeatureAdapter text.

    hc train and hc predict adapt items before encoding; the loop and search
    must encode the same adapted text or configured signals (rco_graph,
    mill_event, dict_signals) are silently dropped and training skews from
    serving. labels and group are preserved, and the group key is computed
    from the original item so splitting is unchanged. Call after curation.
    """

    rows = list(rows)
    if adapter is None or not rows:
        return rows
    adapted = adapter.adapt_items([r.item for r in rows])
    out: list[LabeledRow] = []
    for row, item in zip(rows, adapted):
        if item is row.item or item.text == row.item.text:
            out.append(row)
            continue
        out.append(replace(row, item=item, group=row.group_key))
    return out


@dataclass(frozen=True)
class CuratedSplit:
    """disjoint train, optional validation, and untouched held-out rows for one classifier."""

    classifier: str
    train: tuple[LabeledRow, ...]
    heldout: tuple[LabeledRow, ...]
    dropped_duplicates: int = 0
    split_method: str = "explicit"
    val: tuple[LabeledRow, ...] = ()
    val_split_method: str = "none"

    def __post_init__(self) -> None:
        assert_disjoint(self.train, self.heldout)
        if self.val:
            assert_disjoint(self.train, self.val, left_name="train", right_name="val")
            assert_disjoint(self.val, self.heldout, left_name="val", right_name="held-out")
        if not self.train:
            raise ValueError("train split is empty")
        if not self.heldout:
            raise ValueError("held-out split is empty")

    @property
    def has_val(self) -> bool:
        return bool(self.val)

    @property
    def manifest_hash(self) -> str:
        payload: dict[str, list[str]] = {
            "train": sorted(r.item.content_sha for r in self.train),
            "heldout": sorted(r.item.content_sha for r in self.heldout),
        }
        if self.val:
            payload["val"] = sorted(r.item.content_sha for r in self.val)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def rows_from_records(records: Iterable[dict[str, Any]]) -> list[LabeledRow]:
    """Convert JSONL-style records ({id, text, labels, group?}) to labeled rows."""

    rows: list[LabeledRow] = []
    for idx, rec in enumerate(records, start=1):
        meta = dict(rec.get("metadata", {}))
        if "text" in rec:
            text_val = str(rec["text"])
        elif "left" in rec and "right" in rec:
            text_val = f"{rec['left']} || {rec['right']}"
        elif "text_a" in rec and "text_b" in rec:
            text_val = f"{rec['text_a']} || {rec['text_b']}"
        else:
            raise ValueError(f"record {idx} is missing 'text'")
        if isinstance(rec.get("signals"), dict):
            for sk, sv in rec["signals"].items():
                if sk not in meta:
                    meta[sk] = sv
        for key, val in rec.items():
            # estimator targets and pair sides ride in metadata.
            if key not in {"id", "text", "labels", "group", "metadata", "signals"} and key not in meta:
                meta[key] = val
        group = str(rec.get("group", meta.get("group", "")) or "")
        rows.append(
            LabeledRow(
                item=Item(id=str(rec.get("id", f"row-{idx}")), text=text_val, metadata=meta),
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


def content_fingerprint(row: LabeledRow) -> str:
    """Return the content key used for deduplication and held-out leak checks.

    Rows with text are keyed by their text content hash, unchanged from before.
    Rows whose text is empty or whitespace (for example signal-only datasets with
    include_text = false) would otherwise all share sha256("") and collapse into one
    duplicate or report a false held-out leak. Those rows are keyed by their id (the
    id overlap check already rejects a repeated id), then by group, then by their
    canonicalized metadata when both id and group are absent.
    """

    if row.item.text.strip():
        return "text:" + row.item.content_sha
    if row.item.id:
        return "id:" + row.item.id
    if row.group:
        return "group:" + row.group
    canon = json.dumps(row.item.metadata, sort_keys=True, separators=(",", ":"), default=str)
    return "meta:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()


def find_leaks(
    train: Sequence[LabeledRow], heldout: Sequence[LabeledRow]
) -> dict[str, list[str]]:
    """Return overlapping ids, content hashes, and groups between the two splits."""

    train_ids = {r.item.id for r in train}
    train_shas = {content_fingerprint(r) for r in train}
    train_groups = {r.group for r in train if r.group}
    return {
        "ids": sorted(train_ids & {r.item.id for r in heldout}),
        "content_shas": sorted(train_shas & {content_fingerprint(r) for r in heldout}),
        "groups": sorted(train_groups & {r.group for r in heldout if r.group}),
    }


def assert_disjoint(
    train: Sequence[LabeledRow],
    heldout: Sequence[LabeledRow],
    *,
    left_name: str = "train",
    right_name: str = "held-out",
) -> None:
    leaks = find_leaks(train, heldout)
    bad = {k: v for k, v in leaks.items() if v}
    if bad:
        raise SplitLeakError(f"{right_name} leak into {left_name} split: {bad}")


def dedupe(rows: Sequence[LabeledRow]) -> tuple[list[LabeledRow], int]:
    """Drop repeated ids or identical content, keeping the first occurrence."""

    seen_ids: set[str] = set()
    seen_shas: set[str] = set()
    out: list[LabeledRow] = []
    for row in rows:
        key = content_fingerprint(row)
        if row.item.id in seen_ids or key in seen_shas:
            continue
        seen_ids.add(row.item.id)
        seen_shas.add(key)
        out.append(row)
    return out, len(rows) - len(out)


def _stable_bucket(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") / float(1 << 64)


def _stratified_group_split(
    rows: Sequence[LabeledRow],
    fraction: float,
    seed: int,
) -> tuple[list[LabeledRow], list[LabeledRow], str]:
    """carve a deterministic group-aware stratified validation slice from train rows."""

    if fraction <= 0.0 or len(rows) < 2:
        return list(rows), [], "skipped_tiny"

    groups: dict[str, list[LabeledRow]] = {}
    for row in rows:
        groups.setdefault(row.group_key, []).append(row)
    if len(groups) < 2:
        return list(rows), [], "skipped_tiny"

    by_stratum: dict[tuple[str, ...], list[str]] = {}
    for gkey, grows in groups.items():
        labels_present = tuple(sorted({lbl for r in grows for lbl in r.labels}))
        by_stratum.setdefault(labels_present, []).append(gkey)

    val_seed = seed ^ 0x9E3779B9
    val_groups: set[str] = set()
    for stratum in sorted(by_stratum):
        gkeys = sorted(by_stratum[stratum], key=lambda k: (_stable_bucket(k, val_seed), k))
        if len(gkeys) < 2:
            continue
        take = int(round(len(gkeys) * fraction))
        if take <= 0 and len(gkeys) * fraction >= 0.5:
            take = 1
        take = min(take, len(gkeys) - 1)
        val_groups.update(gkeys[:take])

    if not val_groups:
        all_keys = sorted(groups.keys(), key=lambda k: (_stable_bucket(k, val_seed), k))
        take = max(1, min(len(all_keys) - 1, int(round(len(all_keys) * fraction))))
        val_groups.update(all_keys[:take])

    train_out: list[LabeledRow] = []
    val_out: list[LabeledRow] = []
    for row in rows:
        if row.group_key in val_groups:
            val_out.append(row)
        else:
            train_out.append(row)

    if not train_out or not val_out:
        return list(rows), [], "skipped_tiny"
    return train_out, val_out, "stratified_group"


class CurateStage:
    """builds a disjoint CuratedSplit from mined/labeled rows.

    with an explicit held-out set, rows are only checked (any overlap is an error so
    leaks are visible). without one, rows are split deterministically by group hash so
    a group never straddles the split. when val_rows or val_fraction > 0 is supplied,
    a third disjoint validation split is produced while keeping held-out untouched.
    """

    name = "curate"

    def __init__(
        self,
        *,
        heldout_fraction: float = 0.25,
        val_fraction: float = 0.0,
        seed: int = 0,
    ) -> None:
        if not (0.0 < heldout_fraction < 1.0):
            raise ValueError("heldout_fraction must be between 0 and 1")
        if not (0.0 <= val_fraction < 1.0):
            raise ValueError("val_fraction must be in [0, 1)")
        self.heldout_fraction = heldout_fraction
        self.val_fraction = val_fraction
        self.seed = seed

    def run(
        self,
        classifier: str,
        rows: Sequence[LabeledRow],
        heldout_rows: Sequence[LabeledRow] | None = None,
        val_rows: Sequence[LabeledRow] | None = None,
    ) -> CuratedSplit:
        pool, dropped = dedupe(rows)
        if heldout_rows is not None:
            heldout, heldout_dropped = dedupe(heldout_rows)
            # content duplicated across the provided files is a leak, not a duplicate to drop.
            assert_disjoint(pool, heldout)
            train = list(pool)
            total_dropped = dropped + heldout_dropped
            split_method = "explicit_heldout"
        else:
            train = []
            heldout = []
            for row in pool:
                if _stable_bucket(row.group_key, self.seed) < self.heldout_fraction:
                    heldout.append(row)
                else:
                    train.append(row)
            if pool and (not train or not heldout):
                # tiny inputs: fall back to a deterministic row split so both sides are non-empty.
                ordered = sorted(pool, key=lambda r: _stable_bucket(r.item.content_sha, self.seed))
                cut = max(1, int(round(len(ordered) * self.heldout_fraction)))
                cut = min(cut, len(ordered) - 1) if len(ordered) > 1 else 0
                heldout = ordered[:cut]
                heldout_ids = {id(r) for r in heldout}
                train = [r for r in ordered if id(r) not in heldout_ids]
                # group safety: move any train row sharing a held-out group into held-out.
                held_groups = {r.group for r in heldout if r.group}
                moved = [r for r in train if r.group and r.group in held_groups]
                if moved:
                    train = [r for r in train if r not in moved]
                    heldout = heldout + moved
            total_dropped = dropped
            split_method = "group_hash"

        val: list[LabeledRow] = []
        val_split_method = "none"
        if val_rows is not None:
            val, val_dropped = dedupe(val_rows)
            assert_disjoint(train, val, left_name="train", right_name="val")
            assert_disjoint(val, heldout, left_name="val", right_name="held-out")
            total_dropped += val_dropped
            val_split_method = "explicit_val"
        elif self.val_fraction > 0.0:
            train, val, val_split_method = _stratified_group_split(
                train,
                self.val_fraction,
                self.seed,
            )

        return CuratedSplit(
            classifier=classifier,
            train=tuple(train),
            heldout=tuple(heldout),
            dropped_duplicates=total_dropped,
            split_method=split_method,
            val=tuple(val),
            val_split_method=val_split_method,
        )


def curate_judged_rows(
    items: Sequence[LabeledRow | Item],
    predictions: Sequence[Any],
    *,
    all_labels: Sequence[str] | None = None,
    require_full_verdict: bool = False,
    fallback_profile: str = "recall",
) -> list[LabeledRow]:
    """Turn Judge-escalated predictions into curated LabeledRow training examples.

    Precision-vs-recall curation tradeoff:
    - Full-label curation (the default in mine_gray_items) sends every classifier
      label to the Judge whenever an item has any gray label, so the stored row
      records the Judge's complete multi-label verdict without backfilling non-gray
      labels from the local model. Backfilling from an early low-recall local model
      injects false negatives into the training set and causes later loop cycles to
      regress and reject. Paying extra candidate-label tokens on escalated items
      prefers recall completeness during training curation over saving prompt tokens.
    - When a verdict only covers a subset of labels (partial verdict, e.g. legacy
      gray-only escalation), require_full_verdict=True skips the row rather than
      backfilling; require_full_verdict=False merges the verdict over gray labels
      with the local fallback_profile decisions.
    """

    by_id: dict[str, tuple[Item, str]] = {}
    for entry in items:
        if isinstance(entry, LabeledRow):
            by_id[entry.item.id] = (entry.item, entry.group)
        else:
            grp = str(entry.metadata.get("group", "") or "")
            by_id[entry.id] = (entry, grp)

    expected_set = set(all_labels) if all_labels is not None else None
    curated: list[LabeledRow] = []

    for pred in predictions:
        for esc in pred.escalations:
            if esc.escalation_status != "judged" or esc.verdict is None:
                continue
            if pred.item_id not in by_id:
                continue
            item, group = by_id[pred.item_id]
            verdict = esc.verdict
            judged_union = set(verdict.accepted_labels) | set(verdict.rejected_labels)
            is_full = (
                expected_set is not None and expected_set.issubset(judged_union)
            ) or (
                expected_set is None
                and len(judged_union) >= len(pred.scores)
                and len(pred.scores) > 0
            )
            if is_full:
                labels = tuple(sorted(set(verdict.accepted_labels)))
            elif require_full_verdict:
                continue
            else:
                gray = set(esc.gray_labels)
                p_dec = pred.by_profile.get(fallback_profile)
                local_acc = set(p_dec.accepted_labels) if p_dec is not None else set()
                merged = (local_acc - gray) | (set(verdict.accepted_labels) & gray)
                labels = tuple(sorted(merged))
            curated.append(LabeledRow(item=item, labels=labels, group=group))
    return curated


def mine_gray_items(
    catalog: Any,
    classifier: str,
    pool: Sequence[LabeledRow | Item],
    *,
    profiles: Sequence[str] | None = None,
    cycle_id: str | None = None,
    budget_window: str | None = None,
) -> tuple[list[LabeledRow], list[Any]]:
    """Score a pool, escalate gray items with full-label verdicts, and return curated rows.

    Budget window policy:
    - If budget_window is passed explicitly, that window is used.
    - Else if the classifier's judge.budget_window is "cycle" (or "default" when
      cycle_id is supplied), each cycle gets its own per-cycle ledger window
      (f"cycle:{cycle_id}", or the stable "cycle:default" window when no
      cycle_id is supplied) so one cycle does not starve
      later cycles.
    - If judge.budget_window is "loop" (or another explicit static name), all
      cycles share that single ledger window as configured.
    """

    handle = catalog.load(classifier)
    spec = handle.config
    items = [entry.item if isinstance(entry, LabeledRow) else entry for entry in pool]
    req_profiles = (
        tuple(profiles)
        if profiles is not None
        else (tuple(spec.active_profiles) or (spec.default_profile,))
    )

    effective_window = budget_window
    if effective_window is None:
        if spec.judge.budget_window == "cycle":
            effective_window = f"cycle:{cycle_id}" if cycle_id else None
        elif spec.judge.budget_window == "default" and cycle_id is not None:
            effective_window = f"cycle:{cycle_id}"

    preds = catalog.predict(
        classifier,
        items,
        profiles=req_profiles,
        allow_judge=True,
        judge_all_labels=True,
        budget_window=effective_window,
    )
    curated = curate_judged_rows(
        pool,
        preds,
        all_labels=spec.labels,
        require_full_verdict=False,
        fallback_profile=spec.default_profile,
    )
    return curated, preds


def merge_mined_rows(
    base_rows: Sequence[LabeledRow],
    mined_items: Sequence[Any],
    *,
    heldout_rows: Sequence[LabeledRow] | None = None,
) -> tuple[list[LabeledRow], int, int]:
    """merge labeled MinedItems into base_rows without leaking into heldout_rows.

    when heldout_rows is given, any mined item whose id, content_sha, or group overlaps
    the held-out split is excluded so stage 1 never leaks held-out data into training.
    returns (merged_rows, added_count, skipped_heldout_count).
    """
    heldout_ids: set[str] = set()
    heldout_shas: set[str] = set()
    heldout_groups: set[str] = set()
    if heldout_rows is not None:
        for row in heldout_rows:
            heldout_ids.add(row.item.id)
            heldout_shas.add(content_fingerprint(row))
            if row.group:
                heldout_groups.add(row.group)

    merged = list(base_rows)
    seen_ids = {r.item.id for r in merged}
    seen_shas = {content_fingerprint(r) for r in merged}
    added = 0
    skipped_heldout = 0

    for mined in mined_items:
        if not getattr(mined, "has_label", True):
            continue
        row: LabeledRow = mined.to_labeled_row() if hasattr(mined, "to_labeled_row") else mined
        if heldout_rows is not None:
            if (
                row.item.id in heldout_ids
                or content_fingerprint(row) in heldout_shas
                or (row.group and row.group in heldout_groups)
            ):
                skipped_heldout += 1
                continue
        key = content_fingerprint(row)
        if row.item.id in seen_ids or key in seen_shas:
            continue
        seen_ids.add(row.item.id)
        seen_shas.add(key)
        merged.append(row)
        added += 1

    return merged, added, skipped_heldout
