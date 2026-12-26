"""three-track per-classifier state, immutable dataset snapshots, and atomic pointer store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal, Mapping, Sequence

from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.telemetry.bundles import atomic_write_text

TrackCState = Literal["idle", "running", "paused_for_debug", "needs_more_data"]
VALID_TRACK_C_STATES: tuple[TrackCState, ...] = (
    "idle",
    "running",
    "paused_for_debug",
    "needs_more_data",
)


class StaleBundleError(ValueError):
    """raised when a candidate bundle does not match the active dataset snapshot."""


class PointerConflictError(RuntimeError):
    """raised when a compare-and-swap pointer mutation sees a stale generation."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_split_hash(rows: Sequence[LabeledRow | Mapping[str, Any]]) -> str:
    """compute a canonical sha256 hash over a split's items and labels."""

    normalized: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, LabeledRow):
            normalized.append(
                {
                    "id": row.item.id,
                    "text": row.item.text,
                    "labels": sorted(str(lbl) for lbl in row.labels),
                }
            )
        else:
            labels_raw = row.get("labels", ())
            normalized.append(
                {
                    "id": str(row.get("id", "")),
                    "text": str(row.get("text", "")),
                    "labels": sorted(str(lbl) for lbl in labels_raw),
                }
            )
    normalized.sort(key=lambda item: (item["id"], item["text"], tuple(item["labels"])))
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DatasetSnapshot:
    """immutable dataset_vN manifest shared between track B and track C."""

    dataset_version: int
    train_hash: str
    val_hash: str
    eval_hash: str
    row_counts: dict[str, int]
    class_counts: dict[str, int] = field(default_factory=dict)
    hard_negative_count: int = 0
    feature_signature: str = ""
    created_at: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if self.dataset_version < 1:
            raise ValueError("dataset_version must be >= 1")
        if not self.train_hash or not self.eval_hash:
            raise ValueError("train_hash and eval_hash must be non-empty")
        for split_name, count in self.row_counts.items():
            if count < 0:
                raise ValueError(f"row count for split {split_name!r} must be >= 0")

    @property
    def total_rows(self) -> int:
        return sum(int(v) for v in self.row_counts.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_version": self.dataset_version,
            "train_hash": self.train_hash,
            "val_hash": self.val_hash,
            "eval_hash": self.eval_hash,
            "row_counts": {k: int(v) for k, v in sorted(self.row_counts.items())},
            "class_counts": {k: int(v) for k, v in sorted(self.class_counts.items())},
            "hard_negative_count": int(self.hard_negative_count),
            "feature_signature": self.feature_signature,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DatasetSnapshot":
        return cls(
            dataset_version=int(raw["dataset_version"]),
            train_hash=str(raw["train_hash"]),
            val_hash=str(raw.get("val_hash", "")),
            eval_hash=str(raw["eval_hash"]),
            row_counts={str(k): int(v) for k, v in dict(raw.get("row_counts", {})).items()},
            class_counts={str(k): int(v) for k, v in dict(raw.get("class_counts", {})).items()},
            hard_negative_count=int(raw.get("hard_negative_count", 0)),
            feature_signature=str(raw.get("feature_signature", "")),
            created_at=str(raw.get("created_at", _utc_now())),
        )


def build_dataset_snapshot(
    dataset_version: int,
    *,
    train_rows: Sequence[LabeledRow | Mapping[str, Any]],
    eval_rows: Sequence[LabeledRow | Mapping[str, Any]],
    val_rows: Sequence[LabeledRow | Mapping[str, Any]] = (),
    hard_negative_count: int = 0,
    feature_signature: str = "",
) -> DatasetSnapshot:
    """build an immutable dataset_vN manifest from disjoint split rows."""

    from hybrid_classifier.augmentation.hard_negatives import assert_no_synthetic_in_eval

    if val_rows:
        assert_no_synthetic_in_eval(val_rows, split_name="val")
    assert_no_synthetic_in_eval(eval_rows, split_name="eval")
    class_counts: dict[str, int] = {}
    for row in (*train_rows, *val_rows, *eval_rows):
        labels = row.labels if isinstance(row, LabeledRow) else row.get("labels", ())
        for lbl in labels:
            key = str(lbl)
            class_counts[key] = class_counts.get(key, 0) + 1
    return DatasetSnapshot(
        dataset_version=dataset_version,
        train_hash=compute_split_hash(train_rows),
        val_hash=compute_split_hash(val_rows) if val_rows else "",
        eval_hash=compute_split_hash(eval_rows),
        row_counts={
            "train": len(train_rows),
            "val": len(val_rows),
            "eval": len(eval_rows),
        },
        class_counts=class_counts,
        hard_negative_count=hard_negative_count,
        feature_signature=feature_signature,
    )


@dataclass(frozen=True)
class PointerState:
    """atomic per-classifier serving, shadow, candidate, and track C state."""

    classifier: str
    v_live: str | None = None
    v_shadow: str | None = None
    v_candidate: str | None = None
    track_c_state: TrackCState = "idle"
    track_c_reason: str = ""
    active_dataset_version: int = 0
    active_eval_hash: str = ""
    pointer_generation: int = 0
    previous_live: str | None = None
    updated_at: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        if not self.classifier:
            raise ValueError("classifier must be non-empty")
        if self.track_c_state not in VALID_TRACK_C_STATES:
            raise ValueError(
                f"invalid track_c_state {self.track_c_state!r}; expected one of {VALID_TRACK_C_STATES}"
            )
        if self.pointer_generation < 0:
            raise ValueError("pointer_generation must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "classifier": self.classifier,
            "v_live": self.v_live,
            "v_shadow": self.v_shadow,
            "v_candidate": self.v_candidate,
            "track_c_state": self.track_c_state,
            "track_c_reason": self.track_c_reason,
            "active_dataset_version": int(self.active_dataset_version),
            "active_eval_hash": self.active_eval_hash,
            "pointer_generation": int(self.pointer_generation),
            "previous_live": self.previous_live,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PointerState":
        state = str(raw.get("track_c_state", "idle"))
        if state not in VALID_TRACK_C_STATES:
            raise ValueError(f"invalid track_c_state {state!r}")
        return cls(
            classifier=str(raw["classifier"]),
            v_live=None if raw.get("v_live") is None else str(raw["v_live"]),
            v_shadow=None if raw.get("v_shadow") is None else str(raw["v_shadow"]),
            v_candidate=None if raw.get("v_candidate") is None else str(raw["v_candidate"]),
            track_c_state=state,  # type: ignore[arg-type]
            track_c_reason=str(raw.get("track_c_reason", "")),
            active_dataset_version=int(raw.get("active_dataset_version", 0)),
            active_eval_hash=str(raw.get("active_eval_hash", "")),
            pointer_generation=int(raw.get("pointer_generation", 0)),
            previous_live=None if raw.get("previous_live") is None else str(raw["previous_live"]),
            updated_at=str(raw.get("updated_at", _utc_now())),
        )


@dataclass(frozen=True)
class ServingPointers:
    """lock-free immutable snapshot observed by track A (serve and shadow)."""

    classifier: str
    v_live: str | None
    v_shadow: str | None
    pointer_generation: int



_WIN_IO_LOCKS_GUARD = threading.Lock()
_WIN_IO_LOCKS: dict[Path, threading.RLock] = {}


def _win_io_lock(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _WIN_IO_LOCKS_GUARD:
        lock = _WIN_IO_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _WIN_IO_LOCKS[resolved] = lock
        return lock


class AtomicPointerStore:
    """atomic JSON pointer store and immutable dataset_vN manifest store for one classifier.

    writers serialize through ClassifierLock and commit via temp-file + fsync + os.replace;
    track A readers observe a single atomic JSON snapshot without blocking on writers or
    being affected by track C debug pauses.
    """

    def __init__(self, state_dir: str | Path, classifier: str) -> None:
        if not classifier:
            raise ValueError("classifier must be non-empty")
        self.state_dir = Path(state_dir)
        self.classifier = classifier
        self.root = self.state_dir / classifier
        self.pointers_path = self.root / "pointers.json"
        self.snapshots_dir = self.root / "snapshots"
        self._lock = ClassifierLock(self.state_dir, classifier)

    def _snapshot_path(self, dataset_version: int) -> Path:
        return self.snapshots_dir / f"dataset_v{int(dataset_version)}.json"

    def _read_unlocked(self) -> PointerState:
        if os.name != "nt":
            if not self.pointers_path.exists():
                return PointerState(classifier=self.classifier)
            raw = json.loads(self.pointers_path.read_text(encoding="utf-8"))
            return PointerState.from_dict(raw)
        with _win_io_lock(self.pointers_path):
            if not self.pointers_path.exists():
                return PointerState(classifier=self.classifier)
            attempts = 40
            for attempt in range(attempts):
                try:
                    raw = json.loads(self.pointers_path.read_text(encoding="utf-8"))
                    return PointerState.from_dict(raw)
                except PermissionError:
                    if attempt + 1 >= attempts:
                        raise
                    time.sleep(min(0.05, 0.002 * (1.25 ** attempt)))
            raise RuntimeError("unreachable")

    def _write_unlocked(self, state: PointerState) -> PointerState:
        payload = json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n"
        if os.name != "nt":
            atomic_write_text(self.pointers_path, payload)
            return state
        with _win_io_lock(self.pointers_path):
            atomic_write_text(self.pointers_path, payload)
        return state

    def _check_cas(self, current: PointerState, expected_generation: int | None) -> None:
        if expected_generation is not None and current.pointer_generation != expected_generation:
            raise PointerConflictError(
                f"pointer generation mismatch for {self.classifier!r}: "
                f"expected {expected_generation}, found {current.pointer_generation}"
            )

    def read(self) -> PointerState:
        """lock-free atomic read of the full pointer state."""

        return self._read_unlocked()

    def read_serving_pointers(self) -> ServingPointers:
        """track A lock-free read of live and shadow pointers (never blocked by track C pause)."""

        state = self._read_unlocked()
        return ServingPointers(
            classifier=state.classifier,
            v_live=state.v_live,
            v_shadow=state.v_shadow,
            pointer_generation=state.pointer_generation,
        )

    def publish_snapshot(self, snapshot: DatasetSnapshot) -> PointerState:
        """track B: write an immutable dataset_v(N+1) manifest and advance active version.

        existing dataset_vN files are never mutated; track B stays active even when
        track C is paused_for_debug.
        """

        with self._lock.acquire():
            current = self._read_unlocked()
            expected_version = current.active_dataset_version + 1
            if snapshot.dataset_version != expected_version:
                raise ValueError(
                    f"expected next immutable dataset_version={expected_version}, "
                    f"got {snapshot.dataset_version}"
                )
            snap_path = self._snapshot_path(snapshot.dataset_version)
            if snap_path.exists():
                raise FileExistsError(
                    f"dataset snapshot v{snapshot.dataset_version} already exists and is immutable"
                )
            payload = json.dumps(snapshot.to_dict(), indent=2, sort_keys=True) + "\n"
            atomic_write_text(snap_path, payload)
            updated = PointerState(
                classifier=self.classifier,
                v_live=current.v_live,
                v_shadow=current.v_shadow,
                v_candidate=current.v_candidate,
                track_c_state=current.track_c_state,
                track_c_reason=current.track_c_reason,
                active_dataset_version=snapshot.dataset_version,
                active_eval_hash=snapshot.eval_hash,
                pointer_generation=current.pointer_generation + 1,
                previous_live=current.previous_live,
            )
            return self._write_unlocked(updated)

    def load_snapshot(self, dataset_version: int) -> DatasetSnapshot:
        """load an immutable dataset_vN manifest by version."""

        path = self._snapshot_path(dataset_version)
        if not path.exists():
            raise FileNotFoundError(f"dataset snapshot v{dataset_version} not found at {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        return DatasetSnapshot.from_dict(raw)

    def is_bundle_fresh(
        self,
        *,
        dataset_version: int,
        eval_hash: str,
        state: PointerState | None = None,
    ) -> tuple[bool, str]:
        """check whether a candidate bundle matches the active (dataset_version, eval_hash)."""

        cur = self._read_unlocked() if state is None else state
        if cur.active_dataset_version <= 0:
            return False, "no active dataset snapshot published"
        if dataset_version != cur.active_dataset_version:
            return (
                False,
                f"stale dataset_version {dataset_version}; active is {cur.active_dataset_version}",
            )
        if eval_hash != cur.active_eval_hash:
            return (
                False,
                f"eval_hash mismatch ({eval_hash[:12]} != {cur.active_eval_hash[:12]})",
            )
        return True, "fresh"

    def validate_bundle_freshness(
        self,
        *,
        dataset_version: int,
        eval_hash: str,
        state: PointerState | None = None,
    ) -> None:
        """raise StaleBundleError if a bundle does not match the active snapshot."""

        ok, reason = self.is_bundle_fresh(
            dataset_version=dataset_version,
            eval_hash=eval_hash,
            state=state,
        )
        if not ok:
            raise StaleBundleError(f"rejected stale bundle for {self.classifier!r}: {reason}")

    def stage_candidate(
        self,
        version: str,
        *,
        dataset_version: int,
        eval_hash: str,
        expected_generation: int | None = None,
    ) -> PointerState:
        """track C: stage a fresh candidate after verifying snapshot freshness and CAS."""

        if not version:
            raise ValueError("candidate version must be non-empty")
        with self._lock.acquire():
            current = self._read_unlocked()
            self._check_cas(current, expected_generation)
            if current.track_c_state == "paused_for_debug":
                raise RuntimeError(f"track C is paused_for_debug for {self.classifier!r}")
            self.validate_bundle_freshness(
                dataset_version=dataset_version,
                eval_hash=eval_hash,
                state=current,
            )
            updated = PointerState(
                classifier=self.classifier,
                v_live=current.v_live,
                v_shadow=current.v_shadow,
                v_candidate=version,
                track_c_state=current.track_c_state,
                track_c_reason=current.track_c_reason,
                active_dataset_version=current.active_dataset_version,
                active_eval_hash=current.active_eval_hash,
                pointer_generation=current.pointer_generation + 1,
                previous_live=current.previous_live,
            )
            return self._write_unlocked(updated)

    def promote_to_shadow(
        self,
        version: str,
        *,
        dataset_version: int,
        eval_hash: str,
        expected_generation: int,
    ) -> PointerState:
        """track C -> track A: atomically promote a fresh candidate to v_shadow with CAS."""

        if not version:
            raise ValueError("shadow version must be non-empty")
        with self._lock.acquire():
            current = self._read_unlocked()
            self._check_cas(current, expected_generation)
            if current.track_c_state == "paused_for_debug":
                raise RuntimeError(f"track C is paused_for_debug for {self.classifier!r}")
            self.validate_bundle_freshness(
                dataset_version=dataset_version,
                eval_hash=eval_hash,
                state=current,
            )
            updated = PointerState(
                classifier=self.classifier,
                v_live=current.v_live,
                v_shadow=version,
                v_candidate=None if current.v_candidate == version else current.v_candidate,
                track_c_state="idle",
                track_c_reason="promoted_to_shadow",
                active_dataset_version=current.active_dataset_version,
                active_eval_hash=current.active_eval_hash,
                pointer_generation=current.pointer_generation + 1,
                previous_live=current.previous_live,
            )
            return self._write_unlocked(updated)

    def promote_shadow_to_live(
        self,
        *,
        expected_generation: int,
        expected_shadow: str | None = None,
    ) -> PointerState:
        """atomically swap v_shadow into v_live using compare-and-swap generation."""

        with self._lock.acquire():
            current = self._read_unlocked()
            self._check_cas(current, expected_generation)
            if not current.v_shadow:
                raise ValueError(f"no v_shadow model present for {self.classifier!r}")
            if expected_shadow is not None and current.v_shadow != expected_shadow:
                raise PointerConflictError(
                    f"shadow version mismatch: expected {expected_shadow!r}, found {current.v_shadow!r}"
                )
            updated = PointerState(
                classifier=self.classifier,
                v_live=current.v_shadow,
                v_shadow=None,
                v_candidate=current.v_candidate,
                track_c_state=current.track_c_state,
                track_c_reason="promoted_shadow_to_live",
                active_dataset_version=current.active_dataset_version,
                active_eval_hash=current.active_eval_hash,
                pointer_generation=current.pointer_generation + 1,
                previous_live=current.v_live,
            )
            return self._write_unlocked(updated)

    def rollback_live(
        self,
        *,
        expected_generation: int,
        target_version: str | None = None,
        clear_shadow: bool = True,
    ) -> PointerState:
        """atomically roll back v_live with CAS so a stale concurrent promotion cannot overwrite it."""

        with self._lock.acquire():
            current = self._read_unlocked()
            self._check_cas(current, expected_generation)
            restore = target_version if target_version is not None else current.previous_live
            if not restore:
                raise ValueError(f"no rollback target available for {self.classifier!r}")
            updated = PointerState(
                classifier=self.classifier,
                v_live=restore,
                v_shadow=None if clear_shadow else current.v_shadow,
                v_candidate=current.v_candidate,
                track_c_state=current.track_c_state,
                track_c_reason="rolled_back_live",
                active_dataset_version=current.active_dataset_version,
                active_eval_hash=current.active_eval_hash,
                pointer_generation=current.pointer_generation + 1,
                previous_live=current.v_live,
            )
            return self._write_unlocked(updated)

    def set_track_c_state(
        self,
        state: TrackCState,
        *,
        reason: str = "",
        expected_generation: int | None = None,
    ) -> PointerState:
        """update track C state without disrupting track A serving or track B collection."""

        if state not in VALID_TRACK_C_STATES:
            raise ValueError(f"invalid track_c_state {state!r}")
        with self._lock.acquire():
            current = self._read_unlocked()
            self._check_cas(current, expected_generation)
            updated = PointerState(
                classifier=self.classifier,
                v_live=current.v_live,
                v_shadow=current.v_shadow,
                v_candidate=current.v_candidate,
                track_c_state=state,
                track_c_reason=reason,
                active_dataset_version=current.active_dataset_version,
                active_eval_hash=current.active_eval_hash,
                pointer_generation=current.pointer_generation + 1,
                previous_live=current.previous_live,
            )
            return self._write_unlocked(updated)

    def resume_track_c(self, *, reason: str = "manual_resume") -> PointerState:
        """resume track C from paused_for_debug or needs_more_data back to idle."""

        return self.set_track_c_state("idle", reason=reason)
