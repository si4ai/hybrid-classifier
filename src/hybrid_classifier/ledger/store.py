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
LEDGER_TABLE_START = "<!-- hc-ledger-summary:start -->"
LEDGER_TABLE_END = "<!-- hc-ledger-summary:end -->"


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


def resolve_champion_artifact_path(
    entry: Mapping[str, Any],
    *,
    target: str = "any",
) -> str | None:
    """Resolve the best available champion artifact path across canonical and legacy ledger fields."""
    candidates: list[Any] = []
    if target == "cpu":
        cpu_fb = entry.get("cpu_fallback") if isinstance(entry.get("cpu_fallback"), Mapping) else {}
        candidates.extend([cpu_fb.get("artifact_dir"), cpu_fb.get("artifact_path")])
    champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    best = entry.get("best") if isinstance(entry.get("best"), Mapping) else {}
    candidates.extend([
        champ.get("artifact_dir"),
        champ.get("artifact_path"),
        entry.get("champion_artifact"),
        entry.get("artifact_dir"),
        best.get("artifact_dir"),
        best.get("artifact_path"),
        best.get("candidate_path"),
    ])
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def resolve_champion_cycle_id(entry: Mapping[str, Any]) -> str | None:
    """Resolve champion cycle id across canonical and legacy ledger fields."""
    champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    best = entry.get("best") if isinstance(entry.get("best"), Mapping) else {}
    for raw in (
        champ.get("cycle_id"),
        entry.get("champion_cycle"),
        best.get("cycle_id"),
        best.get("cycle"),
    ):
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _extract_existing_champion_scores(
    entry: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    """Return (overall_champion_score, cpu_fallback_score) across canonical and legacy ledger fields."""

    champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    best = entry.get("best") if isinstance(entry.get("best"), Mapping) else {}
    sb = entry.get("stat_block") if isinstance(entry.get("stat_block"), Mapping) else {}
    cpu_fb = entry.get("cpu_fallback") if isinstance(entry.get("cpu_fallback"), Mapping) else {}

    def _first_score(mapping: Mapping[str, Any], keys: Sequence[str]) -> float | None:
        for k in keys:
            val = _finite_float(mapping.get(k))
            if val is not None:
                return val
        return None

    overall_candidates: list[float] = []
    for src, keys in (
        (champ, ("heldout_score", "test_micro_f1", "micro_f1", "f1")),
        (sb, ("heldout_score",)),
        (best, ("heldout_score", "test_micro_f1", "test_f1", "micro_f1", "f1")),
        (
            entry,
            (
                "champion_test_micro_f1",
                "champion_score",
                "test_micro_f1",
                "cpu_fallback_test_micro_f1",
                "cpu_fallback_test_f1",
                "cpu_fallback_score",
            ),
        ),
    ):
        s = _first_score(src, keys)
        if s is not None:
            overall_candidates.append(s)

    cpu_candidates: list[float] = []
    for src, keys in (
        (cpu_fb, ("heldout_score", "test_micro_f1", "micro_f1", "f1")),
        (
            entry,
            (
                "cpu_fallback_test_micro_f1",
                "cpu_fallback_test_f1",
                "cpu_fallback_score",
            ),
        ),
    ):
        s = _first_score(src, keys)
        if s is not None:
            cpu_candidates.append(s)

    cycles = entry.get("cycles")
    champ_cycle = resolve_champion_cycle_id(entry)
    if isinstance(cycles, list):
        for cyc in reversed(cycles):
            if not isinstance(cyc, Mapping):
                continue
            cid = str(cyc.get("cycle_id") or cyc.get("wave_id") or cyc.get("cycle") or "")
            status = str(cyc.get("status") or "")
            s = _first_score(cyc, ("heldout_score", "test_micro_f1", "micro_f1", "f1"))
            if s is None:
                continue
            if (champ_cycle and cid == champ_cycle) or status == "promoted":
                overall_candidates.append(s)
            if status == "promoted_cpu_fallback" or cyc.get("promoted_cpu_fallback"):
                cpu_candidates.append(s)
                overall_candidates.append(s)

    # Also treat a CPU overall champion score as a floor for CPU fallback replacement.
    champ_hw = str(champ.get("hardware_target") or "").lower()
    champ_score = _first_score(champ, ("heldout_score", "test_micro_f1", "micro_f1", "f1"))
    if champ_score is not None and champ_hw.startswith("cpu"):
        cpu_candidates.append(champ_score)

    overall_score = max(overall_candidates) if overall_candidates else None
    cpu_score = max(cpu_candidates) if cpu_candidates else None
    return overall_score, cpu_score


def build_six_field_stat_block(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the 6-field operational stat block from a classifier ledger entry."""

    sb = entry.get("stat_block") if isinstance(entry.get("stat_block"), Mapping) else {}
    champ = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    best = entry.get("best") if isinstance(entry.get("best"), Mapping) else {}
    ds = entry.get("dataset") if isinstance(entry.get("dataset"), Mapping) else {}

    primary_metric = str(
        champ.get("primary_metric")
        or sb.get("primary_metric")
        or entry.get("primary_metric")
        or ("micro_f1" if best.get("test_micro_f1") is not None else "f1")
    )
    raw_score = champ.get("heldout_score")
    if raw_score is None:
        raw_score = sb.get("heldout_score")
    if raw_score is None:
        raw_score = best.get("heldout_score") if best.get("heldout_score") is not None else best.get("test_micro_f1")
    heldout_score = _finite_float(raw_score)
    delta_vs_baseline = _finite_float(
        champ.get("delta_vs_baseline")
        if champ.get("delta_vs_baseline") is not None
        else sb.get("delta_vs_baseline")
    )
    n_test = champ.get("n_test") or sb.get("n_test") or ds.get("n_test") or best.get("n_test")
    latency_ms_p50 = _finite_float(
        champ.get("latency_ms_p50")
        if champ.get("latency_ms_p50") is not None
        else sb.get("latency_ms_p50")
    )
    artifact_bytes = champ.get("artifact_bytes") or sb.get("artifact_bytes")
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
        champ_id = str(resolve_champion_cycle_id(entry) or "-")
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


def merge_ledger_markdown(existing_text: str | None, rendered_table: str) -> str:
    """Update a managed summary block in ledger.md without clobbering user narrative prose."""
    managed = f"{LEDGER_TABLE_START}\n{rendered_table.rstrip()}\n{LEDGER_TABLE_END}\n"
    if not existing_text or not existing_text.strip():
        return managed
    start_idx = existing_text.find(LEDGER_TABLE_START)
    end_idx = existing_text.find(LEDGER_TABLE_END)
    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        after_end = end_idx + len(LEDGER_TABLE_END)
        if after_end < len(existing_text) and existing_text[after_end] == "\n":
            after_end += 1
        return existing_text[:start_idx] + managed + existing_text[after_end:]
    # Backward compatibility: if existing file is purely an older auto-generated table, replace it cleanly.
    stripped_lines = [ln.strip() for ln in existing_text.splitlines() if ln.strip()]
    is_pure_generated = (
        len(stripped_lines) >= 4
        and stripped_lines[0] == "# classifier ledger"
        and stripped_lines[1].startswith("- schema:")
        and all(
            ln.startswith(("# classifier ledger", "- schema:", "- updated_utc:", "- classifiers:", "|"))
            for ln in stripped_lines
        )
    )
    if is_pure_generated:
        return managed
    # Narrative document: preserve all existing prose and append the managed summary block.
    sep = "\n" if existing_text.endswith("\n\n") else ("\n\n" if existing_text.endswith("\n") else "\n\n")
    return existing_text + sep + managed


def _normalize_wave_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """normalize raw hc train reports or wave dicts into canonical wave fields."""
    w = dict(raw)
    test_eval = w.get("test_eval") if isinstance(w.get("test_eval"), Mapping) else {}
    overall = test_eval.get("overall") if isinstance(test_eval.get("overall"), Mapping) else {}
    deltas = test_eval.get("deltas") if isinstance(test_eval.get("deltas"), Mapping) else {}
    gates = test_eval.get("gates") if isinstance(test_eval.get("gates"), Mapping) else {}
    preflight = w.get("preflight") if isinstance(w.get("preflight"), Mapping) else {}

    if not w.get("cycle_id") and w.get("version"):
        w["cycle_id"] = str(w["version"])
    if not isinstance(w.get("metrics"), Mapping) and overall:
        w["metrics"] = dict(overall)
    if w.get("heldout_score") is None and overall:
        pm = str(w.get("primary_metric") or "micro_f1")
        score = overall.get(pm) if isinstance(overall.get(pm), (int, float)) else overall.get("micro_f1")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            w["heldout_score"] = float(score)
    if w.get("delta_vs_baseline") is None and isinstance(deltas.get("overall_f1_delta"), (int, float)):
        w["delta_vs_baseline"] = float(deltas["overall_f1_delta"])
    if w.get("n_test") is None and isinstance(overall.get("n_samples"), int):
        w["n_test"] = int(overall["n_samples"])
    if w.get("latency_ms_p50") is None and isinstance(overall.get("latency_ms_p50"), (int, float)):
        w["latency_ms_p50"] = float(overall["latency_ms_p50"])
    if not w.get("test_sha256") and isinstance(preflight.get("test_sha256"), str):
        w["test_sha256"] = preflight["test_sha256"]
    if not w.get("gate_failures") and isinstance(gates.get("checks"), list):
        fails = []
        for chk in gates["checks"]:
            if isinstance(chk, Mapping) and chk.get("passed") is False:
                name = str(chk.get("name") or "gate")
                detail = str(chk.get("detail") or "").strip()
                fails.append(f"{name}: {detail}" if detail else name)
        if fails:
            w["gate_failures"] = fails
    return w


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
        waves.append(_normalize_wave_payload(wave))
    if collate_paths:
        waves.extend(_normalize_wave_payload(item) for item in _load_wave_payloads(collate_paths))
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
        overall_champion_preserved = False
        cpu_fallback_updated = False
        prev_state = str(entry.get("rollout_state") or entry.get("status") or "shadow_pending")
        if paused:
            new_state = "paused_for_debug"
            entry["blocker_reason"] = "; ".join(pause_reasons)
        else:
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
            existing_overall_score, existing_cpu_score = _extract_existing_champion_scores(entry)

            is_cpu = str(champ_record["hardware_target"]).lower().startswith("cpu")
            fallback_only = bool(best.get("fallback_only") or best.get("role") == "cpu_fallback")
            beats_overall = (
                not fallback_only
                and (
                    existing_overall_score is None
                    or best_score is None
                    or best_score > existing_overall_score + 1e-12
                )
            )
            beats_cpu_fallback = is_cpu and (
                existing_cpu_score is None
                or best_score is None
                or best_score > existing_cpu_score + 1e-12
            )

            if beats_overall:
                entry["champion"] = champ_record
                entry["champion_cycle"] = champ_record["cycle_id"]
                if champ_record.get("artifact_dir"):
                    entry["champion_artifact"] = champ_record["artifact_dir"]
                if beats_cpu_fallback:
                    entry["cpu_fallback"] = dict(champ_record)
                    cpu_fallback_updated = True
                entry["promoted"] = True
                entry["stat_block"] = build_six_field_stat_block(entry)
                promoted = True
            else:
                overall_champion_preserved = True
                if beats_cpu_fallback:
                    entry["cpu_fallback"] = dict(champ_record)
                    cpu_fallback_updated = True
                    promoted = True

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
            existing_md: str | None = None
            if md_path.is_file():
                existing_md = md_path.read_text(encoding="utf-8")
                shutil.copy2(md_path, md_path.with_suffix(md_path.suffix + ".bak"))
            merged_md = merge_ledger_markdown(existing_md, render_ledger_markdown(ledger))
            atomic_write_text_0600(md_path, merged_md)

    return {
        "classifier": classifier,
        "ledger": str(lpath),
        "markdown": str(md_path) if md_path is not None else None,
        "waves_merged": len(waves),
        "promoted": promoted,
        "overall_champion_preserved": overall_champion_preserved,
        "cpu_fallback_updated": cpu_fallback_updated,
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
                    "cycle_id": resolve_champion_cycle_id(entry),
                    "artifact_dir": resolve_champion_artifact_path(entry),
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
