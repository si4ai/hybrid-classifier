"""zero-token wave driver for hc ledger run."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence
import urllib.request

from hybrid_classifier.bundles.export import (
    export_standalone_bundle,
    resolve_artifact_from_ledger,
)
from hybrid_classifier.ledger.store import (
    LedgerError,
    file_lock,
    load_ledger,
    record_wave,
    utc_now_iso,
)
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor

EVENT_TYPES = ("promotion", "paused_for_debug", "resource_throttle", "queue_complete")
EXIT_OK = 0
EXIT_PAUSED = 1
EXIT_USAGE = 2
EXIT_THROTTLED = 3


Command = str | Sequence[str | os.PathLike[str]]


def parse_command(command: Command) -> list[str]:
    """Parse a portable command; preserve backslashes and pass argv items through unchanged."""
    if not isinstance(command, str):
        if isinstance(command, (bytes, bytearray)) or not isinstance(command, Sequence):
            raise LedgerError("command must be a string or a sequence of arguments")
        result: list[str] = []
        for arg in command:
            if isinstance(arg, os.PathLike):
                arg = os.fspath(arg)
            if not isinstance(arg, str):
                raise LedgerError("command arguments must be strings or paths")
            result.append(arg)
        return result

    argv: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    started = False
    for ch in command:
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                buf.append(ch)
        elif ch in ("'", '"'):
            quote = ch
            started = True
        elif ch in " \t\r\n":
            if started:
                argv.append("".join(buf))
                buf.clear()
                started = False
        else:
            buf.append(ch)
            started = True
    if quote is not None:
        raise ValueError("No closing quotation")
    if started:
        argv.append("".join(buf))
    return argv


def dispatch_event_hook(
    hook: Command | None,
    event_type: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """dispatch a generic --on-event command or HTTP webhook for allowed lifecycle events."""

    if event_type not in EVENT_TYPES:
        raise LedgerError(f"unsupported ledger event type: {event_type!r}")
    envelope = {
        "event": event_type,
        "timestamp_utc": utc_now_iso(),
        "payload": dict(payload),
    }
    if not hook:
        return {"event": event_type, "dispatched": False}

    body = json.dumps(envelope, sort_keys=True).encode("utf-8")
    if isinstance(hook, str) and (hook.startswith("http://") or hook.startswith("https://")):
        req = urllib.request.Request(
            hook,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return {
                    "event": event_type,
                    "dispatched": True,
                    "kind": "webhook",
                    "status": int(resp.status),
                }
        except Exception as exc:
            return {
                "event": event_type,
                "dispatched": False,
                "kind": "webhook",
                "error": str(exc),
            }

    argv = parse_command(hook)
    if not argv:
        return {"event": event_type, "dispatched": False, "error": "empty hook command"}
    try:
        proc = subprocess.run(
            argv,
            input=body.decode("utf-8"),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "event": event_type,
            "dispatched": proc.returncode == 0,
            "kind": "command",
            "returncode": int(proc.returncode),
        }
    except Exception as exc:
        return {
            "event": event_type,
            "dispatched": False,
            "kind": "command",
            "error": str(exc),
        }


def check_resource_headroom(
    ledger_dir: Path,
    *,
    min_free_ram_mb: float = 256.0,
    max_cpu_pct: float = 95.0,
    min_free_disk_mb: float = 256.0,
    monitor: SystemResourceMonitor | None = None,
) -> tuple[bool, dict[str, Any], list[str]]:
    """Return (ok, snapshot_dict, throttle_reasons)."""

    mon = monitor or SystemResourceMonitor()
    snap = mon.snapshot("ledger_run")
    disk = shutil.disk_usage(str(ledger_dir if ledger_dir.exists() else Path.cwd()))
    disk_free_mb = disk.free / (1024.0 * 1024.0)
    ram_total = float(getattr(snap, "ram_total_mb", 0.0) or 0.0)
    ram_used = float(getattr(snap, "ram_used_mb", 0.0) or 0.0)
    ram_avail = getattr(snap, "ram_available_mb", None)
    if ram_avail is None:
        ram_avail = max(0.0, ram_total - ram_used)
    info = {
        "cpu_percent": round(float(getattr(snap, "cpu_percent", 0.0) or 0.0), 2),
        "ram_available_mb": round(float(ram_avail), 1),
        "disk_free_mb": round(disk_free_mb, 1),
    }
    reasons: list[str] = []
    if info["ram_available_mb"] < min_free_ram_mb:
        reasons.append(f"ram_available_mb:{info['ram_available_mb']}<{min_free_ram_mb}")
    if info["cpu_percent"] > max_cpu_pct:
        reasons.append(f"cpu_percent:{info['cpu_percent']}>{max_cpu_pct}")
    if info["disk_free_mb"] < min_free_disk_mb:
        reasons.append(f"disk_free_mb:{info['disk_free_mb']}<{min_free_disk_mb}")
    return (len(reasons) == 0), info, reasons


def _select_queue(ledger: Mapping[str, Any], *, classifier: str | None = None) -> list[tuple[str, dict[str, Any]]]:
    loops = ledger.get("loops") if isinstance(ledger.get("loops"), Mapping) else {}
    queue: list[tuple[str, dict[str, Any]]] = []
    names = [classifier] if classifier else sorted(loops.keys())
    for name in names:
        if name not in loops or not isinstance(loops[name], Mapping):
            continue
        entry = dict(loops[name])
        state = str(entry.get("rollout_state") or entry.get("status") or "shadow_pending")
        if state == "paused_for_debug":
            continue
        run_cfg = entry.get("run") if isinstance(entry.get("run"), Mapping) else {}
        has_spec = bool(run_cfg.get("config") or entry.get("config") or entry.get("train_command"))
        if not has_spec:
            continue
        if state == "active" and not bool(entry.get("queue_pending", False)):
            continue
        queue.append((name, entry))
    return queue


def _resolve_run_path(raw: Any, ledger_dir: Path) -> str:
    p = Path(str(raw))
    if not p.is_absolute():
        p = (ledger_dir / p).resolve()
    return str(p)


def _extract_cli_error_summary(stderr: str, stdout: str) -> str:
    """Return the actionable error line from a failed hc train subprocess, skipping runpy warnings."""
    for stream in (stderr, stdout):
        lines = [
            ln.strip()
            for ln in stream.splitlines()
            if ln.strip() and "RuntimeWarning:" not in ln and "<frozen runpy>" not in ln
        ]
        if not lines:
            continue
        joined = "\n".join(lines)
        try:
            obj = json.loads(joined)
            if isinstance(obj, Mapping) and obj.get("error"):
                return str(obj["error"])[:200]
        except json.JSONDecodeError:
            pass
        return lines[-1][:200]
    return (stderr or stdout).strip()[:200]


def _default_wave_executor(
    classifier: str,
    entry: Mapping[str, Any],
    ledger_dir: Path,
) -> dict[str, Any]:
    """Invoke hc train for one ledger queue entry and return a normalized wave dict."""

    run_cfg = entry.get("run") if isinstance(entry.get("run"), Mapping) else {}
    cfg_raw = run_cfg.get("config") or entry.get("config")
    if not cfg_raw:
        raise LedgerError(f"queue entry {classifier!r} has no config path")
    cfg_path = _resolve_run_path(cfg_raw, ledger_dir)

    extra_raw = run_cfg.get("extra_args")
    extra_argv: list[str] = []
    if isinstance(extra_raw, (list, tuple)):
        extra_argv = [str(a) for a in extra_raw]
    elif isinstance(extra_raw, str):
        extra_argv = parse_command(extra_raw)
    extra_flags = {tok.split("=", 1)[0] for tok in extra_argv if tok.startswith("--")}

    cmd = [
        sys.executable,
        "-m",
        "hybrid_classifier",
        "train",
        "--config",
        cfg_path,
        "--classifier",
        classifier,
        "--json",
    ]

    path_flag_mappings: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("--input", ("input", "train_data", "data")),
        ("--val", ("val", "val_data")),
        ("--test", ("test", "test_data")),
        ("--distill-from", ("distill_from",)),
        ("--baseline", ("baseline",)),
        ("--hashes-file", ("hashes_file",)),
        ("--test-once-marker", ("test_once_marker",)),
    )
    for flag, keys in path_flag_mappings:
        if flag in extra_flags:
            continue
        for key in keys:
            val = run_cfg.get(key)
            if val is not None and str(val).strip():
                cmd.extend([flag, _resolve_run_path(val, ledger_dir)])
                break

    scalar_flag_mappings: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("--group-by", ("group_by",)),
        ("--seed", ("seed",)),
        ("--folds", ("folds",)),
        ("--test-sha256", ("test_sha256",)),
        ("--search-budget", ("search_budget", "budget")),
    )
    for flag, keys in scalar_flag_mappings:
        if flag in extra_flags:
            continue
        for key in keys:
            val = run_cfg.get(key)
            if val is not None:
                cmd.extend([flag, str(val)])
                break

    for flag, key in (
        ("--calibrate-bands", "calibrate_bands"),
        ("--check-label-leakage", "check_label_leakage"),
        ("--search", "search"),
        ("--augment", "augment"),
    ):
        if flag not in extra_flags and bool(run_cfg.get(key)):
            cmd.append(flag)

    cmd.extend(extra_argv)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    parsed: dict[str, Any] = {}
    if proc.stdout.strip():
        try:
            obj = json.loads(proc.stdout)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = {}

    if proc.returncode != 0 and not parsed:
        detail = _extract_cli_error_summary(proc.stderr, proc.stdout)
        return {
            "cycle_id": f"auto_{utc_now_iso()}",
            "gates_passed": False,
            "gate_failures": [f"train_exit_{proc.returncode}:{detail}"],
            "delta_vs_baseline": 0.0,
        }

    # Normalize unified hc train output into wave schema
    test_eval = parsed.get("test_eval") if isinstance(parsed.get("test_eval"), Mapping) else {}
    overall = test_eval.get("overall") if isinstance(test_eval.get("overall"), Mapping) else {}
    deltas_block = test_eval.get("deltas") if isinstance(test_eval.get("deltas"), Mapping) else {}
    gates_block = test_eval.get("gates") if isinstance(test_eval.get("gates"), Mapping) else {}
    gate_res = parsed.get("gate_result") if isinstance(parsed.get("gate_result"), Mapping) else {}
    preflight = parsed.get("preflight") if isinstance(parsed.get("preflight"), Mapping) else {}

    if "gates_passed" in parsed:
        gates_passed = bool(parsed["gates_passed"]) and (proc.returncode == 0)
    else:
        gates_passed = bool(
            parsed.get("promoted", proc.returncode == 0)
            and gate_res.get("passed", proc.returncode == 0)
        )
    failures: list[str] = []
    if isinstance(parsed.get("gate_failures"), list):
        failures.extend(str(x) for x in parsed["gate_failures"])
    if isinstance(gate_res.get("failures"), list):
        failures.extend(str(x) for x in gate_res["failures"])
    if not failures and isinstance(gates_block.get("checks"), list):
        for chk in gates_block["checks"]:
            if isinstance(chk, Mapping) and chk.get("passed") is False:
                cname = str(chk.get("name") or "gate")
                cdetail = str(chk.get("detail") or "").strip()
                failures.append(f"{cname}: {cdetail}" if cdetail else cname)
    if proc.returncode != 0 and not failures:
        failures.append(f"train_exit_{proc.returncode}")

    metrics = parsed.get("test_metrics") or parsed.get("metrics") or overall or {}
    if not isinstance(metrics, Mapping):
        metrics = {}
    primary_metric = str(run_cfg.get("primary_metric") or entry.get("primary_metric") or parsed.get("primary_metric") or "micro_f1")
    score = parsed.get("heldout_score")
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        score = metrics.get(primary_metric)
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        score = metrics.get("micro_f1") or metrics.get("f1")

    prev_sb = entry.get("stat_block") if isinstance(entry.get("stat_block"), Mapping) else {}
    prev_score = prev_sb.get("heldout_score")
    raw_delta = parsed.get("delta_vs_baseline")
    if raw_delta is None and isinstance(deltas_block.get("overall_f1_delta"), (int, float)):
        raw_delta = deltas_block["overall_f1_delta"]

    delta: float | None
    if isinstance(raw_delta, (int, float)) and not isinstance(raw_delta, bool):
        delta = round(float(raw_delta), 6)
    elif isinstance(score, (int, float)) and not isinstance(score, bool) and isinstance(prev_score, (int, float)) and not isinstance(prev_score, bool):
        delta = round(float(score) - float(prev_score), 6)
    elif isinstance(score, (int, float)) and not isinstance(score, bool):
        delta = round(float(score), 6)
    else:
        delta = 0.0 if not gates_passed else None

    return {
        "cycle_id": str(parsed.get("version") or parsed.get("cycle_id") or f"wave_{utc_now_iso()}"),
        "artifact_dir": parsed.get("artifact_dir") or parsed.get("version_dir"),
        "primary_metric": primary_metric,
        "heldout_score": float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
        "delta_vs_baseline": delta,
        "n_test": parsed.get("n_test") or overall.get("n_samples") or metrics.get("n_samples"),
        "latency_ms_p50": (
            parsed.get("latency_ms_p50")
            or overall.get("latency_ms_p50")
            or metrics.get("median_latency_ms")
            or metrics.get("p50_ms")
        ),
        "artifact_bytes": parsed.get("artifact_bytes"),
        "hardware_target": str(run_cfg.get("hardware_target") or "cpu-fp32"),
        "test_sha256": parsed.get("test_sha256") or preflight.get("test_sha256"),
        "metrics": dict(metrics),
        "gates_passed": gates_passed,
        "gate_failures": failures,
    }


def run_ledger_waves(
    ledger_path: str | Path,
    *,
    classifier: str | None = None,
    continuous: bool = False,
    max_waves: int = 1,
    auto_export: bool = False,
    export_dir: str | Path | None = None,
    export_format: str = "linear",
    export_license: str | None = None,
    on_event: Command | None = None,
    min_free_ram_mb: float = 256.0,
    max_cpu_pct: float = 95.0,
    min_free_disk_mb: float = 256.0,
    wave_executor: Callable[[str, Mapping[str, Any], Path], dict[str, Any]] | None = None,
    monitor: SystemResourceMonitor | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run autonomous waves across eligible ledger entries with resource checks and event hooks."""

    lpath = Path(ledger_path)
    if not lpath.is_file():
        raise LedgerError(f"ledger file not found: {lpath}")
    run_lock = lpath.parent / f".{lpath.name}.run.lock"
    executor = wave_executor or _default_wave_executor
    events_emitted: list[dict[str, Any]] = []
    waves_run: list[dict[str, Any]] = []

    with file_lock(run_lock):
        ledger = load_ledger(lpath)
        queue = _select_queue(ledger, classifier=classifier)
        limit = len(queue) if continuous else max(1, int(max_waves))
        any_paused = False

        if not queue:
            ev = dispatch_event_hook(
                on_event,
                "queue_complete",
                {"ledger": str(lpath), "waves_completed": 0, "reason": "no_eligible_entries"},
            )
            events_emitted.append(ev)
            return EXIT_OK, {
                "ledger": str(lpath),
                "status": "queue_complete",
                "waves_run": [],
                "events": events_emitted,
            }

        for name, entry in queue[:limit]:
            ok_res, snap, throttle_reasons = check_resource_headroom(
                lpath.parent,
                min_free_ram_mb=min_free_ram_mb,
                max_cpu_pct=max_cpu_pct,
                min_free_disk_mb=min_free_disk_mb,
                monitor=monitor,
            )
            if not ok_res:
                ev = dispatch_event_hook(
                    on_event,
                    "resource_throttle",
                    {
                        "ledger": str(lpath),
                        "classifier": name,
                        "reasons": throttle_reasons,
                        "headroom": snap,
                    },
                )
                events_emitted.append(ev)
                return EXIT_THROTTLED, {
                    "ledger": str(lpath),
                    "status": "resource_throttle",
                    "classifier": name,
                    "throttle_reasons": throttle_reasons,
                    "headroom": snap,
                    "waves_run": waves_run,
                    "events": events_emitted,
                }

            wave_data = executor(name, entry, lpath.parent)
            run_cfg = entry.get("run") if isinstance(entry.get("run"), Mapping) else {}
            test_data_raw = run_cfg.get("test_data")
            test_data_path: Path | None = None
            if test_data_raw:
                tp = Path(str(test_data_raw))
                test_data_path = tp if tp.is_absolute() else (lpath.parent / tp).resolve()

            rec = record_wave(
                lpath,
                name,
                wave=wave_data,
                test_data_path=test_data_path,
            )

            export_info: dict[str, Any] | None = None
            if auto_export and rec["promoted"] and wave_data.get("artifact_dir"):
                version_dir, ledger_stat_block, ledger_cycle_id = resolve_artifact_from_ledger(
                    lpath,
                    name,
                    target="cpu",
                )
                exp_root = Path(export_dir) if export_dir is not None else (lpath.parent / "bundles")
                out_dir = exp_root / name
                resolved_exp_license = (
                    export_license
                    or (str(entry["license"]).strip() if isinstance(entry.get("license"), str) and entry["license"].strip() else None)
                    or (str(run_cfg["license"]).strip() if isinstance(run_cfg.get("license"), str) and run_cfg["license"].strip() else None)
                )
                exp_res = export_standalone_bundle(
                    version_dir,
                    out_dir,
                    target="cpu",
                    license_id=resolved_exp_license,
                    export_format=export_format,
                    stat_block=ledger_stat_block,
                    cycle_id=ledger_cycle_id,
                    verify=True,
                )
                export_info = exp_res.to_dict()

            step_summary = {
                "classifier": name,
                "record": rec,
                "export": export_info,
            }
            waves_run.append(step_summary)

            if rec["promoted"]:
                events_emitted.append(
                    dispatch_event_hook(
                        on_event,
                        "promotion",
                        {
                            "ledger": str(lpath),
                            "classifier": name,
                            "stat_block": rec["stat_block"],
                            "export": export_info,
                        },
                    )
                )
            elif rec["rollout_state"] == "paused_for_debug":
                any_paused = True
                events_emitted.append(
                    dispatch_event_hook(
                        on_event,
                        "paused_for_debug",
                        {
                            "ledger": str(lpath),
                            "classifier": name,
                            "blocker_reason": rec["blocker_reason"],
                        },
                    )
                )

        if len(waves_run) >= len(queue):
            events_emitted.append(
                dispatch_event_hook(
                    on_event,
                    "queue_complete",
                    {"ledger": str(lpath), "waves_completed": len(waves_run)},
                )
            )

    exit_code = EXIT_PAUSED if any_paused else EXIT_OK
    return exit_code, {
        "ledger": str(lpath),
        "status": "paused_for_debug" if any_paused else "completed",
        "waves_run": waves_run,
        "events": events_emitted,
    }
