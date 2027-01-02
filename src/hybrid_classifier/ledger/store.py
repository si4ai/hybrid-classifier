"""Atomic hc-loops-ledger/1 store, locked test-split hashing, and Markdown renderer."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterator, Mapping, Sequence
import uuid

LEDGER_SCHEMA = "hc-loops-ledger/1"
ROLLOUT_STATES = ("shadow_pending", "shadow", "active", "paused_for_debug")


class LedgerError(ValueError):
    """error for ledger schema, locking, or hash integrity violations."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def file_lock(lock_path: Path, *, timeout_s: float = 30.0, poll_s: float = 0.05) -> Iterator[None]:
    """exclusive lockfile created with mode 0o600."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise LedgerError(f"timed out waiting for lock {lock_path}")
            time.sleep(poll_s)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_write_json(path: Path, payload: Mapping[str, Any], *, keep_backup: bool = True) -> None:
    """Write JSON atomically via 0o600 temp file in same directory + backup + os.replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        if keep_backup and path.is_file():
            bak = path.with_suffix(path.suffix + ".bak")
            shutil.copy2(path, bak)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_text_0600(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via 0o600 temp file + os.replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_ledger(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {
            "schema": LEDGER_SCHEMA,
            "updated_at_utc": utc_now_iso(),
            "loops": {},
        }
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise LedgerError(f"ledger must be a JSON object: {p}")
    data.setdefault("schema", LEDGER_SCHEMA)
    if "loops" not in data or not isinstance(data["loops"], dict):
        data["loops"] = {}
    return data


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def build_six_field_stat_block(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the 6-field operational stat block from a classifier ledger entry."""

    sb = entry.get("stat_block") if isinstance(entry.get("stat_block"), Mapping) else {}
    champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    ds = entry.get("dataset") if isinstance(entry.get("dataset"), Mapping) else {}

    primary_metric = str(
        sb.get("primary_metric")
        or champ.get("primary_metric")
        or entry.get("primary_metric")
        or "f1"
    )
    heldout_score = _finite_float(
        sb.get("heldout_score")
        if sb.get("heldout_score") is not None
        else champ.get("heldout_score")
    )
    delta_vs_baseline = _finite_float(
        sb.get("delta_vs_baseline")
        if sb.get("delta_vs_baseline") is not None
        else champ.get("delta_vs_baseline")
    )
    n_test = sb.get("n_test") or champ.get("n_test") or ds.get("n_test")
    latency_ms_p50 = _finite_float(
        sb.get("latency_ms_p50")
        if sb.get("latency_ms_p50") is not None
        else champ.get("latency_ms_p50")
    )
    artifact_bytes = sb.get("artifact_bytes") or champ.get("artifact_bytes")
    return {
        "primary_metric": primary_metric,
        "heldout_score": heldout_score,
        "delta_vs_baseline": delta_vs_baseline,
        "n_test": int(n_test) if isinstance(n_test, int) and not isinstance(n_test, bool) else None,
        "latency_ms_p50": latency_ms_p50,
        "artifact_bytes": (
            int(artifact_bytes)
            if isinstance(artifact_bytes, int) and not isinstance(artifact_bytes, bool)
            else None
        ),
    }


def render_ledger_markdown(ledger: Mapping[str, Any]) -> str:
    """Render deterministic Markdown summary for hc-loops-ledger/1."""

    loops = ledger.get("loops") if isinstance(ledger.get("loops"), Mapping) else {}
    lines = [
        "# classifier ledger",
        "",
        f"- schema: `{ledger.get('schema', LEDGER_SCHEMA)}`",
        f"- updated_utc: `{ledger.get('updated_at_utc', '')}`",
        f"- classifiers: {len(loops)}",
        "",
        "| classifier | state | champion | cpu_fallback | metric | heldout | delta | n_test | p50_ms | blocker |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in sorted(loops.keys()):
        entry = loops[name]
        if not isinstance(entry, Mapping):
            continue
        state = str(entry.get("rollout_state") or entry.get("status") or "shadow_pending")
        champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
        cpu_fb = entry.get("cpu_fallback") if isinstance(entry.get("cpu_fallback"), Mapping) else {}
        champ_id = str(champ.get("cycle_id") or entry.get("champion_cycle") or "-")
        cpu_id = str(cpu_fb.get("cycle_id") or "-")
        sb = build_six_field_stat_block(entry)
        hs = f"{sb['heldout_score']:.4f}" if sb["heldout_score"] is not None else "-"
        dl = f"{sb['delta_vs_baseline']:+.4f}" if sb["delta_vs_baseline"] is not None else "-"
        nt = str(sb["n_test"]) if sb["n_test"] is not None else "-"
        lat = f"{sb['latency_ms_p50']:.2f}" if sb["latency_ms_p50"] is not None else "-"
        blocker = str(
            entry.get("blocker_reason")
            or entry.get("not_in_shadow_reason")
            or "-"
        ).replace("|", "/")
        lines.append(
            f"| `{name}` | {state} | {champ_id} | {cpu_id} | {sb['primary_metric']} | {hs} | {dl} | {nt} | {lat} | {blocker} |"
        )
    lines.append("")
    return "\n".join(lines)


def _load_wave_payloads(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    waves: list[dict[str, Any]] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.glob("*.json")):
                obj = json.loads(child.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    waves.append(obj)
                elif isinstance(obj, list):
                    waves.extend(item for item in obj if isinstance(item, dict))
        elif p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                waves.append(obj)
            elif isinstance(obj, list):
                waves.extend(item for item in obj if isinstance(item, dict))
        else:
            raise LedgerError(f"wave file or directory not found: {p}")
    return waves


def record_wave(
    ledger_path: str | Path,
    classifier: str,
    *,
    wave: Mapping[str, Any] | None = None,
    collate_paths: Sequence[str | Path] = (),
    test_data_path: str | Path | None = None,
    expected_test_sha256: str | None = None,
    markdown_out: str | Path | None = None,
    write_markdown: bool = True,
) -> dict[str, Any]:
    """Verify locked test-split hash, collate wave outputs, atomically update ledger + Markdown."""

    lpath = Path(ledger_path)
    lock_path = lpath.parent / f".{lpath.name}.lock"

    waves: list[dict[str, Any]] = []
    if wave is not None:
        waves.append(dict(wave))
    if collate_paths:
        waves.extend(_load_wave_payloads(collate_paths))
    if not waves:
        raise LedgerError("record requires at least one wave payload (--wave-json or --collate)")

    observed_test_sha = sha256_file(test_data_path) if test_data_path is not None else None

    with file_lock(lock_path):
        ledger = load_ledger(lpath)
        loops = ledger["loops"]
        entry: dict[str, Any] = dict(loops.get(classifier, {}))
        entry.setdefault("classifier", classifier)
        dataset: dict[str, Any] = dict(entry.get("dataset", {})) if isinstance(entry.get("dataset"), Mapping) else {}

        locked_sha = expected_test_sha256 or dataset.get("test_sha256")
        # Check test-split hash integrity across file and all incoming waves
        if observed_test_sha is not None:
            if locked_sha and observed_test_sha != locked_sha:
                raise LedgerError(
                    f"locked test-split SHA-256 mismatch for {classifier!r}: "
                    f"expected {locked_sha}, observed {observed_test_sha}"
                )
            locked_sha = observed_test_sha

        for w in waves:
            w_sha = w.get("test_sha256") or w.get("eval_set_digest")
            if isinstance(w_sha, str) and w_sha.startswith("sha256:"):
                w_sha = w_sha[len("sha256:"):]
            if isinstance(w_sha, str) and w_sha:
                if locked_sha and w_sha != locked_sha:
                    raise LedgerError(
                        f"wave test-split SHA-256 mismatch for {classifier!r}: "
                        f"locked {locked_sha}, wave has {w_sha}"
                    )
                locked_sha = w_sha

        if locked_sha:
            dataset["test_sha256"] = locked_sha

        # Merge waves into cycles history (deduplicated by cycle_id/wave_id + host)
        existing_cycles = list(entry.get("cycles", [])) if isinstance(entry.get("cycles"), list) else []
        seen_keys = {
            (str(c.get("cycle_id") or c.get("wave_id") or ""), str(c.get("host") or ""))
            for c in existing_cycles
            if isinstance(c, Mapping)
        }
        for w in waves:
            key = (str(w.get("cycle_id") or w.get("wave_id") or ""), str(w.get("host") or ""))
            if key[0] and key in seen_keys:
                continue
            existing_cycles.append(dict(w))
            if key[0]:
                seen_keys.add(key)

        # Pick best candidate wave from this batch
        def _wave_score(item: Mapping[str, Any]) -> tuple[int, float]:
            gates_ok = bool(item.get("gates_passed", True))
            delta = _finite_float(item.get("delta_vs_baseline"))
            score = _finite_float(item.get("heldout_score"))
            passing = 1 if (gates_ok and (delta is None or delta > 0.0)) else 0
            return (passing, score if score is not None else -1e9)

        best = max(waves, key=_wave_score)
        best_delta = _finite_float(best.get("delta_vs_baseline"))
        best_score = _finite_float(best.get("heldout_score"))
        gates_passed = bool(best.get("gates_passed", True))
        gate_failures = list(best.get("gate_failures", [])) if isinstance(best.get("gate_failures"), list) else []

        paused = False
        pause_reasons: list[str] = []
        if not gates_passed:
            paused = True
            pause_reasons.extend(str(x) for x in gate_failures) if gate_failures else pause_reasons.append("declarative_gate_failed")
        if best_delta is not None and best_delta <= 0.0:
            paused = True
            pause_reasons.append(f"heldout_delta_non_positive:{best_delta:+.4f}")

        if best.get("n_test") is not None:
            dataset["n_test"] = int(best["n_test"])

        promoted = False
        prev_state = str(entry.get("rollout_state") or entry.get("status") or "shadow_pending")
        if paused:
            new_state = "paused_for_debug"
            entry["blocker_reason"] = "; ".join(pause_reasons)
        else:
            promoted = True
            new_state = prev_state if prev_state in ("shadow", "active") else "shadow_pending"
            entry["blocker_reason"] = ""
            champ_record = {
                "cycle_id": str(best.get("cycle_id") or best.get("wave_id") or f"wave_{len(existing_cycles)}"),
                "artifact_dir": best.get("artifact_dir"),
                "bundle_dir": best.get("bundle_dir"),
                "primary_metric": str(best.get("primary_metric") or entry.get("primary_metric") or "f1"),
                "heldout_score": best_score,
                "delta_vs_baseline": best_delta,
                "n_test": best.get("n_test") or dataset.get("n_test"),
                "latency_ms_p50": _finite_float(best.get("latency_ms_p50")),
                "artifact_bytes": best.get("artifact_bytes"),
                "hardware_target": str(best.get("hardware_target") or "cpu-fp32"),
                "test_sha256": locked_sha,
                "metrics": dict(best.get("metrics", {})) if isinstance(best.get("metrics"), Mapping) else {},
                "recorded_at_utc": utc_now_iso(),
            }
            entry["champion"] = champ_record
            entry["champion_cycle"] = champ_record["cycle_id"]
            if champ_record.get("artifact_dir"):
                entry["champion_artifact"] = champ_record["artifact_dir"]
            if str(champ_record["hardware_target"]).lower().startswith("cpu"):
                entry["cpu_fallback"] = dict(champ_record)
            entry["promoted"] = True
            entry["stat_block"] = build_six_field_stat_block(entry)

        entry["dataset"] = dataset
        entry["cycles"] = existing_cycles
        entry["status"] = new_state
        entry["rollout_state"] = new_state
        entry["last_wave_utc"] = utc_now_iso()
        if "stat_block" not in entry:
            entry["stat_block"] = build_six_field_stat_block(entry)

        loops[classifier] = entry
        ledger["updated_at_utc"] = utc_now_iso()
        atomic_write_json(lpath, ledger, keep_backup=True)

        md_path: Path | None = None
        if write_markdown:
            md_path = Path(markdown_out) if markdown_out is not None else lpath.with_suffix(".md")
            atomic_write_text_0600(md_path, render_ledger_markdown(ledger))

    return {
        "classifier": classifier,
        "ledger": str(lpath),
        "markdown": str(md_path) if md_path is not None else None,
        "waves_merged": len(waves),
        "promoted": promoted,
        "rollout_state": new_state,
        "blocker_reason": entry.get("blocker_reason", ""),
        "test_sha256": locked_sha,
        "stat_block": entry["stat_block"],
    }


def ledger_status(
    ledger_path: str | Path,
    *,
    classifier: str | None = None,
) -> dict[str, Any]:
    """Return champions, CPU fallback, rollout_state, blockers, 6-field stat block, and host headroom."""

    from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor

    lpath = Path(ledger_path)
    if not lpath.is_file():
        raise LedgerError(f"ledger file not found: {lpath}")
    ledger = load_ledger(lpath)
    loops = ledger.get("loops", {})
    if classifier is not None:
        if classifier not in loops:
            raise LedgerError(f"classifier {classifier!r} not found in ledger {lpath}")
        selected = {classifier: loops[classifier]}
    else:
        selected = loops

    rows: list[dict[str, Any]] = []
    for name in sorted(selected.keys()):
        entry = selected[name]
        if not isinstance(entry, Mapping):
            continue
        champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
        cpu_fb = entry.get("cpu_fallback") if isinstance(entry.get("cpu_fallback"), Mapping) else {}
        rows.append(
            {
                "classifier": name,
                "rollout_state": str(entry.get("rollout_state") or entry.get("status") or "shadow_pending"),
                "promoted": bool(entry.get("promoted", False)),
                "champion": {
                    "cycle_id": champ.get("cycle_id") or entry.get("champion_cycle"),
                    "artifact_dir": champ.get("artifact_dir") or entry.get("champion_artifact"),
                    "hardware_target": champ.get("hardware_target"),
                },
                "cpu_fallback": {
                    "cycle_id": cpu_fb.get("cycle_id"),
                    "artifact_dir": cpu_fb.get("artifact_dir"),
                } if cpu_fb else None,
                "blocker_reason": entry.get("blocker_reason") or entry.get("not_in_shadow_reason") or "",
                "stat_block": build_six_field_stat_block(entry),
            }
        )

    monitor = SystemResourceMonitor()
    snap = monitor.snapshot("ledger_status")
    disk = shutil.disk_usage(str(lpath.parent if lpath.parent.exists() else Path.cwd()))
    ram_total = float(getattr(snap, "ram_total_mb", 0.0) or 0.0)
    ram_used = float(getattr(snap, "ram_used_mb", 0.0) or 0.0)
    ram_avail = getattr(snap, "ram_available_mb", None)
    if ram_avail is None:
        ram_avail = max(0.0, ram_total - ram_used)
    vram_total = getattr(snap, "gpu_vram_total_mb", getattr(snap, "vram_total_mb", None))
    vram_used = getattr(snap, "gpu_vram_used_mb", getattr(snap, "vram_used_mb", None))
    gpu_util = getattr(snap, "gpu_util_percent", getattr(snap, "gpu_utilization", None))
    headroom = {
        "cpu_percent": round(float(getattr(snap, "cpu_percent", 0.0) or 0.0), 2),
        "ram_available_mb": round(float(ram_avail), 1),
        "ram_total_mb": round(ram_total, 1),
        "disk_free_mb": round(disk.free / (1024.0 * 1024.0), 1),
        "gpu_available": bool(gpu_util is not None or (vram_total or 0) > 0),
        "gpu_utilization": gpu_util,
        "vram_free_mb": (
            round(float(vram_total) - float(vram_used or 0.0), 1)
            if vram_total is not None
            else None
        ),
    }

    return {
        "schema": ledger.get("schema", LEDGER_SCHEMA),
        "ledger": str(lpath),
        "updated_at_utc": ledger.get("updated_at_utc"),
        "count": len(rows),
        "classifiers": rows,
        "host_headroom": headroom,
    }
