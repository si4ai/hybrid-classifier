"""Deterministic wave verifier and atomic ledger updater for classifier training loops."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Iterator, Mapping, Sequence

from hybrid_classifier.runtime.locks import _LOCK_EX, _LOCK_UN, _flock
from hybrid_classifier.telemetry.bundles import collate_inputs

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.Lock] = {}


class HashMismatchError(ValueError):
    """raised when a locked split or baseline hash does not match the on-disk target."""

    def __init__(
        self,
        *,
        kind: str,
        path: str,
        expected: str,
        actual: str,
    ) -> None:
        self.kind = kind
        self.path = path
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"{kind} hash mismatch for {path}: expected {expected}, got {actual}"
        )

    def to_error_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "code": "hash_mismatch",
            "hash_kind": self.kind,
            "path": self.path,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass(frozen=True)
class HashCheckResult:
    """outcome of verifying one locked file or directory hash."""

    kind: str
    path: str
    expected: str
    actual: str
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "path": self.path,
            "expected": self.expected,
            "actual": self.actual,
            "ok": self.ok,
        }


def compute_path_sha256(target: str | Path) -> str:
    """compute a deterministic SHA-256 hex digest for a file or directory tree."""
    path = Path(target)
    if not path.exists():
        return "MISSING"
    if path.is_file():
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()
    if path.is_dir():
        h = hashlib.sha256()
        files = sorted(
            p for p in path.rglob('*') if p.is_file() and not p.name.endswith('.lock')
        )
        for fpath in files:
            rel = fpath.relative_to(path).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            with fpath.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b''):
                    h.update(chunk)
            h.update(b"\0")
        return h.hexdigest()
    return "UNSUPPORTED"


def _hash_matches(expected: str, actual: str) -> bool:
    exp = expected.strip().lower()
    act = actual.strip().lower()
    if not exp or act in ("missing", "unsupported"):
        return False
    if len(exp) == 64:
        return act == exp
    if len(exp) >= 8:
        return act.startswith(exp)
    return False


def verify_locked_hashes(
    *,
    split_hashes: Mapping[str, str] | None = None,
    baseline_hashes: Mapping[str, str] | None = None,
) -> list[HashCheckResult]:
    """Verify all split and baseline hashes; raise HashMismatchError on first mismatch."""
    results: list[HashCheckResult] = []
    for kind, mapping in (("split", split_hashes or {}), ("baseline", baseline_hashes or {})):
        for raw_path, expected in sorted(mapping.items()):
            actual = compute_path_sha256(raw_path)
            ok = _hash_matches(str(expected), actual)
            res = HashCheckResult(
                kind=kind,
                path=str(raw_path),
                expected=str(expected),
                actual=actual,
                ok=ok,
            )
            if not ok:
                raise HashMismatchError(
                    kind=kind,
                    path=str(raw_path),
                    expected=str(expected),
                    actual=actual,
                )
            results.append(res)
    return results


def _get_process_lock(lock_path: Path) -> threading.Lock:
    key = str(lock_path.resolve())
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


@contextmanager
def ledger_file_lock(ledger_path: str | Path) -> Iterator[None]:
    """Serialize ledger updates across both threads and OS processes."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f".{path.name}.lock"
    t_lock = _get_process_lock(lock_path)
    with t_lock:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            _flock(fd, _LOCK_EX)
            try:
                yield
            finally:
                _flock(fd, _LOCK_UN)
        finally:
            os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _merge_cycle_idempotent(
    existing_cycles: list[dict[str, Any]],
    new_cycle: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """insert or replace one cycle record by its cycle key so reruns never duplicate."""
    cycle_id = str(new_cycle.get("cycle", "")).strip()
    if not cycle_id:
        return list(existing_cycles) + [dict(new_cycle)]
    out: list[dict[str, Any]] = []
    replaced = False
    for item in existing_cycles:
        if isinstance(item, Mapping) and str(item.get("cycle", "")).strip() == cycle_id:
            if not replaced:
                out.append(dict(new_cycle))
                replaced = True
            # drop any duplicate occurrences of the same cycle id
        else:
            out.append(dict(item) if isinstance(item, Mapping) else item)
    if not replaced:
        out.append(dict(new_cycle))
    return out


def render_ledger_markdown(ledger: Mapping[str, Any]) -> str:
    """Render a deterministic Markdown overview from ledger.json."""
    lines = [
        "# classifier loop ledger",
        "",
        f"- schema: {ledger.get('schema', 'hc-loops-ledger/1')}",
        f"- updated_at: {ledger.get('updated_at', ledger.get('updated_at_pt', ''))}",
        "",
        "| loop | status | best_metric | cycles | latest_cycle |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    loops = ledger.get("loops", {})
    if isinstance(loops, Mapping):
        for key in sorted(loops):
            entry = loops[key]
            if not isinstance(entry, Mapping):
                continue
            status = str(entry.get("status", "unknown"))
            best = entry.get("best")
            best_str = "-"
            if isinstance(best, Mapping):
                for mkey in (
                    "test_micro_f1",
                    "heldout_micro_f1",
                    "micro_f1",
                    "score",
                ):
                    if mkey in best and isinstance(best[mkey], (int, float)):
                        best_str = f"{float(best[mkey]):.4f}"
                        break
            elif isinstance(best, (int, float)):
                best_str = f"{float(best):.4f}"
            cycles = entry.get("cycles")
            n_cycles = len(cycles) if isinstance(cycles, list) else 0
            latest = "-"
            if isinstance(cycles, list) and cycles:
                last = cycles[-1]
                if isinstance(last, Mapping):
                    latest = str(last.get("cycle", "-"))
            lines.append(
                f"| {key} | {status} | {best_str} | {n_cycles} | {latest} |"
            )
    notes = ledger.get("notes")
    if isinstance(notes, list) and notes:
        lines.append("")
        lines.append("## recent notes")
        lines.append("")
        for note in notes[-10:]:
            lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def update_ledger_atomic(
    *,
    ledger_path: str | Path,
    loop_key: str,
    loop_update: Mapping[str, Any] | None = None,
    collate_summary: Mapping[str, Any] | None = None,
    ledger_md_path: str | Path | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """atomically update exactly one loop key in ledger.json and regenerate ledger.md."""
    key = str(loop_key).strip()
    if not key:
        raise ValueError("loop_key must be non-empty")

    json_path = Path(ledger_path)
    md_path = Path(ledger_md_path) if ledger_md_path is not None else json_path.with_suffix('.md')
    now_iso = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    with ledger_file_lock(json_path):
        if json_path.exists():
            ledger = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(ledger, dict):
                raise ValueError(f"ledger file {json_path} must contain a JSON object")
        else:
            ledger = {
                "schema": "hc-loops-ledger/1",
                "notes": [],
                "loops": {},
            }

        loops = ledger.setdefault("loops", {})
        if not isinstance(loops, dict):
            raise ValueError("ledger.loops must be a JSON object")

        entry = dict(loops.get(key) or {"loop": key, "cycles": []})
        entry.setdefault("loop", key)
        entry.setdefault("cycles", [])

        if loop_update:
            for k, v in loop_update.items():
                if k == "cycle" and isinstance(v, Mapping):
                    entry["cycles"] = _merge_cycle_idempotent(list(entry.get("cycles", [])), v)
                elif k == "cycles" and isinstance(v, list):
                    merged_cycles = list(entry.get("cycles", []))
                    for item in v:
                        if isinstance(item, Mapping):
                            merged_cycles = _merge_cycle_idempotent(merged_cycles, item)
                    entry["cycles"] = merged_cycles
                else:
                    entry[k] = v

        if collate_summary is not None:
            entry["last_collate"] = dict(collate_summary)
            ledger["collate"] = dict(collate_summary)

        entry["updated_at"] = now_iso
        loops[key] = entry
        ledger["updated_at"] = now_iso

        if note:
            notes = ledger.setdefault("notes", [])
            if isinstance(notes, list) and (not notes or notes[-1] != note):
                notes.append(note)

        _atomic_write_text(json_path, json.dumps(ledger, indent=2, sort_keys=False) + "\n")
        _atomic_write_text(md_path, render_ledger_markdown(ledger))

        return {
            "loop": key,
            "ledger_json": str(json_path),
            "ledger_md": str(md_path),
            "loop_count": len(loops),
            "cycle_count": len(entry.get("cycles", [])),
            "status": entry.get("status", "unknown"),
            "updated_at": now_iso,
        }


def run_wave_verify(
    *,
    loop_key: str,
    ledger_path: str | Path,
    ledger_md_path: str | Path | None = None,
    split_hashes: Mapping[str, str] | None = None,
    baseline_hashes: Mapping[str, str] | None = None,
    collate_paths: Sequence[str] = (),
    loop_update: Mapping[str, Any] | None = None,
    note: str | None = None,
    strict_protocol: bool = True,
) -> dict[str, Any]:
    """Verify locked hashes, collate telemetry bundles, and atomically update the ledger."""
    checked = verify_locked_hashes(
        split_hashes=split_hashes,
        baseline_hashes=baseline_hashes,
    )

    collate_summary: dict[str, Any] | None = None
    if collate_paths:
        merged = collate_inputs(list(collate_paths))
        raw_v = merged.get("protocol_violations")
        violations = sum(int(x) for x in raw_v.values()) if isinstance(raw_v, Mapping) else int(raw_v or 0)
        if strict_protocol and violations > 0:
            raise ValueError(
                f"hc collate reported {violations} protocol violation(s); refusing to update ledger"
            )
        collate_summary = {
            "bundle_count": int(merged.get("bundle_count", 0)),
            "record_count": int(merged.get("record_count", 0)),
            "protocol_violations": violations,
            "environments": list(merged.get("environments", [])),
        }
        if isinstance(merged.get("search"), Mapping):
            bc = merged["search"].get("best_challenger")
            if isinstance(bc, Mapping):
                collate_summary["best_challenger_promote"] = bool(bc.get("promote", False))

    ledger_res = update_ledger_atomic(
        ledger_path=ledger_path,
        loop_key=loop_key,
        loop_update=loop_update,
        collate_summary=collate_summary,
        ledger_md_path=ledger_md_path,
        note=note,
    )

    return {
        "ok": True,
        "loop": loop_key,
        "splits_verified": sum(1 for c in checked if c.kind == "split"),
        "baselines_verified": sum(1 for c in checked if c.kind == "baseline"),
        "collate": collate_summary,
        "ledger_json": ledger_res["ledger_json"],
        "ledger_md": ledger_res["ledger_md"],
        "loop_count": ledger_res["loop_count"],
        "cycle_count": ledger_res["cycle_count"],
        "status": ledger_res["status"],
    }
