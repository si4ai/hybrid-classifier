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

from hybrid_classifier.bundles.export import export_standalone_bundle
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
    cfg_path = Path(str(cfg_raw))
    if not cfg_path.is_absolute():
        cfg_path = (ledger_dir / cfg_path).resolve()

    cmd = [
        sys.executable,
        "-m",
        "hybrid_classifier.cli.main",
        "train",
        "--config",
        str(cfg_path),
        "--classifier",
        classifier,
        "--json",
    ]
    for flag, key in (
        ("--data", "data"),
        ("--train-data", "train_data"),
        ("--val-data", "val_data"),
        ("--test-data", "test_data"),
        ("--group-by", "group_by"),
        ("--seed", "seed"),
        ("--budget", "budget"),
    ):
        val = run_cfg.get(key)
        if val is not None:
            cmd.extend([flag, str(val)])
    extra = run_cfg.get("extra_args")
    if isinstance(extra, (list, tuple)):
        cmd.extend(str(a) for a in extra)
    elif isinstance(extra, str):
        cmd.extend(parse_command(extra))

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
        return {
            "cycle_id": f"auto_{utc_now_iso()}",
            "gates_passed": False,
            "gate_failures": [f"train_exit_{proc.returncode}:{proc.stderr.strip()[:200]}"],
            "delta_vs_baseline": 0.0,
        }

    # Normalize unified hc train output into wave schema
    gate_res = parsed.get("gate_result") if isinstance(parsed.get("gate_result"), Mapping) else {}
    gates_passed = bool(
        parsed.get("promoted", proc.returncode == 0)
        and gate_res.get("passed", proc.returncode == 0)
    )
    failures: list[str] = []
    if isinstance(gate_res.get("failures"), list):
        failures.extend(str(x) for x in gate_res["failures"])
    if proc.returncode != 0 and not failures:
        failures.append(f"train_exit_{proc.returncode}")

    metrics = parsed.get("test_metrics") or parsed.get("metrics") or {}
    if not isinstance(metrics, Mapping):
        metrics = {}
    primary_metric = str(run_cfg.get("primary_metric") or entry.get("primary_metric") or "micro_f1")
    score = metrics.get(primary_metric)
    if not isinstance(score, (int, float)):
        score = metrics.get("micro_f1") or metrics.get("f1") or parsed.get("heldout_score")

    prev_sb = entry.get("stat_block") if isinstance(entry.get("stat_block"), Mapping) else {}
    prev_score = prev_sb.get("heldout_score")
    if parsed.get("delta_vs_baseline") is not None:
        delta = float(parsed["delta_vs_baseline"])
    elif isinstance(score, (int, float)) and isinstance(prev_score, (int, float)):
        delta = float(score) - float(prev_score)
    elif isinstance(score, (int, float)):
        delta = float(score)
    else:
        delta = 0.0 if not gates_passed else 0.001

    return {
        "cycle_id": str(parsed.get("version") or parsed.get("cycle_id") or f"wave_{utc_now_iso()}"),
        "artifact_dir": parsed.get("artifact_dir") or parsed.get("version_dir"),
        "primary_metric": primary_metric,
        "heldout_score": float(score) if isinstance(score, (int, float)) else None,
        "delta_vs_baseline": round(delta, 6),
        "n_test": parsed.get("n_test") or metrics.get("n_samples"),
        "latency_ms_p50": metrics.get("p50_ms") or parsed.get("latency_ms_p50"),
        "artifact_bytes": parsed.get("artifact_bytes"),
        "hardware_target": str(run_cfg.get("hardware_target") or "cpu-fp32"),
        "test_sha256": parsed.get("test_sha256"),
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
                art_dir = Path(str(wave_data["artifact_dir"]))
                if not art_dir.is_absolute():
                    art_dir = (lpath.parent / art_dir).resolve()
                exp_root = Path(export_dir) if export_dir is not None else (lpath.parent / "bundles")
                out_dir = exp_root / name
                exp_res = export_standalone_bundle(
                    art_dir,
                    out_dir,
                    target="cpu",
                    export_format=export_format,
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
