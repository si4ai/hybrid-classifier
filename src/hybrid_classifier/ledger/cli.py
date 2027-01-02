"""CLI registration for unified hc ledger (status, record, run, eval-suite, shadow)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hybrid_classifier.cli import output as cli_output
from hybrid_classifier.cli import usage as cli_usage
from hybrid_classifier.cli.usage import emit_error
from hybrid_classifier.ledger.eval_suite import EvalSuiteError, run_eval_suite
from hybrid_classifier.ledger.runner import run_ledger_waves
from hybrid_classifier.ledger.shadow import evaluate_shadow_telemetry
from hybrid_classifier.ledger.store import LedgerError, atomic_write_json, ledger_status, record_wave


def _cmd_status(args: argparse.Namespace) -> int:
    try:
        payload = ledger_status(args.ledger, classifier=args.classifier)
    except (LedgerError, OSError, ValueError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    cli_output.emit(payload, args)
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    try:
        wave_obj = None
        if args.wave_json:
            wave_obj = json.loads(Path(args.wave_json).read_text(encoding="utf-8"))
        payload = record_wave(
            args.ledger,
            args.classifier,
            wave=wave_obj,
            collate_paths=args.collate or (),
            test_data_path=args.test_data,
            expected_test_sha256=args.expected_test_sha256,
            markdown_out=args.markdown_out,
            write_markdown=not args.no_markdown,
        )
    except (LedgerError, OSError, ValueError, json.JSONDecodeError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    cli_output.emit(payload, args)
    return 0 if payload["rollout_state"] != "paused_for_debug" else 1


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        code, payload = run_ledger_waves(
            args.ledger,
            classifier=args.classifier,
            continuous=bool(args.continuous),
            max_waves=int(args.max_waves),
            auto_export=bool(args.auto_export),
            export_dir=args.export_dir,
            export_format=args.export_format,
            export_license=getattr(args, "export_license", None),
            on_event=args.on_event,
            min_free_ram_mb=float(args.min_free_ram_mb),
            max_cpu_pct=float(args.max_cpu_pct),
            min_free_disk_mb=float(args.min_free_disk_mb),
        )
    except (LedgerError, OSError, ValueError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    cli_output.emit(payload, args)
    return code


def _cmd_eval_suite(args: argparse.Namespace) -> int:
    try:
        payload = run_eval_suite(args.suite, hc_bin=args.hc_bin)
        if args.output:
            atomic_write_json(Path(args.output), payload, keep_backup=False)
    except (EvalSuiteError, OSError, ValueError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    cli_output.emit(payload, args)
    return 0 if payload["ok"] else 1


def _cmd_shadow(args: argparse.Namespace) -> int:
    try:
        payload = evaluate_shadow_telemetry(
            args.input,
            classifier=args.classifier,
            positive_label=args.positive_label,
            min_samples=int(args.min_samples),
            min_labeled=int(args.min_labeled),
            min_per_class=int(args.min_per_class),
            min_precision=args.min_precision,
            min_recall=args.min_recall,
            min_f1=args.min_f1,
            max_fpr=args.max_fpr,
            max_gray_rate=args.max_gray_rate,
            max_p95_latency_ms=args.max_p95_latency_ms,
            ledger_path=args.ledger,
            update_ledger=bool(args.update_ledger),
        )
    except (LedgerError, OSError, ValueError, json.JSONDecodeError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    cli_output.emit(payload, args)
    return 0 if payload["promote_ready"] else 1


def register_ledger_subcommand(sub: Any) -> None:
    """register hc ledger (status, record, run, eval-suite, shadow) on the root CLI."""

    p_led = sub.add_parser(
        "ledger",
        help="manage classifier ledgers, wave runs, eval suites, and shadow promotion gates.",
    )
    led_sub = p_led.add_subparsers(
        dest="ledger_action",
        required=True,
        metavar="{status,record,run,eval-suite,shadow}",
    )

    p_st = led_sub.add_parser(
        "status",
        help="show champions, CPU fallback, rollout state, blockers, 6-field stat block, and host headroom.",
    )
    p_st.add_argument("--ledger", required=True, help="path to hc-loops-ledger/1 JSON file.")
    p_st.add_argument("--classifier", default=None, help="filter to one classifier name.")
    p_st.set_defaults(func=_cmd_status)

    p_rec = led_sub.add_parser(
        "record",
        help="verify test-split SHA-256, collate multi-host wave outputs, and atomically update ledger + Markdown.",
    )
    p_rec.add_argument("--ledger", required=True, help="path to hc-loops-ledger/1 JSON file.")
    p_rec.add_argument("--classifier", required=True, help="classifier name to update.")
    p_rec.add_argument("--wave-json", default=None, help="single wave result JSON file.")
    p_rec.add_argument("--collate", action="append", default=[], help="wave JSON file or directory to merge (repeatable).")
    p_rec.add_argument("--test-data", default=None, help="locked test-split file to hash and verify against ledger.")
    p_rec.add_argument("--expected-test-sha256", default=None, help="expected test-split SHA-256 hex digest.")
    p_rec.add_argument("--markdown-out", default=None, help="output path for rendered ledger Markdown (default <ledger>.md).")
    p_rec.add_argument("--no-markdown", action="store_true", help="skip rendering Markdown companion file.")
    p_rec.set_defaults(func=_cmd_record)

    p_run = led_sub.add_parser(
        "run",
        help="zero-token wave driver with resource checks, optional auto-export, and generic --on-event hooks.",
    )
    p_run.add_argument("--ledger", required=True, help="path to hc-loops-ledger/1 JSON file.")
    p_run.add_argument("--classifier", default=None, help="run waves for one classifier only.")
    p_run.add_argument("--continuous", action="store_true", help="process all eligible queue entries.")
    p_run.add_argument("--max-waves", type=int, default=1, help="max waves to execute when not --continuous (default 1).")
    p_run.add_argument("--auto-export", action="store_true", help="export verified standalone bundle on promotion.")
    p_run.add_argument("--export-dir", default=None, help="output root directory for --auto-export bundles.")
    p_run.add_argument("--export-format", choices=["linear", "onnx"], default="linear", help="bundle format for --auto-export (default linear).")
    p_run.add_argument("--export-license", choices=["Apache-2.0", "MIT"], default=None, help="SPDX license identifier for --auto-export bundles (Apache-2.0 or MIT).")
    p_run.add_argument("--on-event", default=None, help="generic command or HTTP(S) webhook invoked on promotion, paused_for_debug, resource_throttle, or queue_complete. Commands run without a shell; single or double quotes group arguments, and backslashes are literal.")
    p_run.add_argument("--min-free-ram-mb", type=float, default=256.0, help="min free RAM MB before throttling (default 256).")
    p_run.add_argument("--max-cpu-pct", type=float, default=95.0, help="max CPU percent before throttling (default 95).")
    p_run.add_argument("--min-free-disk-mb", type=float, default=256.0, help="min free disk MB before throttling (default 256).")
    p_run.set_defaults(func=_cmd_run)

    p_es = led_sub.add_parser(
        "eval-suite",
        help="run a deterministic TOML-declared pack suite and compare candidate metrics against baselines.",
    )
    p_es.add_argument("--suite", required=True, help="path to TOML eval-suite manifest.")
    p_es.add_argument("--hc-bin", default=None, help="optional candidate hc executable path (default: in-process).")
    p_es.add_argument("--output", default=None, help="optional path to write JSON suite report.")
    p_es.set_defaults(func=_cmd_eval_suite)

    p_sh = led_sub.add_parser(
        "shadow",
        help="read shadow-telemetry JSONL and evaluate configurable promotion gates.",
    )
    p_sh.add_argument("--input", required=True, help="path to shadow telemetry JSONL file.")
    p_sh.add_argument("--classifier", default=None, help="optional classifier name filter (and ledger key).")
    p_sh.add_argument("--positive-label", default=None, help="positive class label for binary precision/recall/FPR gates.")
    p_sh.add_argument("--min-samples", type=int, default=1, help="min total shadow rows required (default 1).")
    p_sh.add_argument("--min-labeled", type=int, default=1, help="min labeled shadow rows required before promotion (default 1; fails closed on unlabeled logs).")
    p_sh.add_argument("--min-per-class", type=int, default=0, help="min labeled rows per gold class (default 0).")
    p_sh.add_argument("--min-precision", type=float, default=None, help="min precision gate.")
    p_sh.add_argument("--min-recall", type=float, default=None, help="min recall gate.")
    p_sh.add_argument("--min-f1", type=float, default=None, help="min F1 gate.")
    p_sh.add_argument("--max-fpr", type=float, default=None, help="max false-positive rate gate.")
    p_sh.add_argument("--max-gray-rate", type=float, default=None, help="max gray-zone routing rate gate.")
    p_sh.add_argument("--max-p95-latency-ms", type=float, default=None, help="max p95 latency in ms gate.")
    p_sh.add_argument("--ledger", default=None, help="optional ledger JSON path for --update-ledger.")
    p_sh.add_argument("--update-ledger", action="store_true", help="write shadow_report and rollout_state back to --ledger.")
    p_sh.set_defaults(func=_cmd_shadow)
