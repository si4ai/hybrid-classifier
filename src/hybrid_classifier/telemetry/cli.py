"""CLI subcommands for deterministic telemetry evaluation (hc telemetry eval)."""

from __future__ import annotations

import argparse
import json
import sys

from hybrid_classifier.cli import output as cli_output
from hybrid_classifier.telemetry.evaluator import (
    BaselineEnvelope,
    TelemetryThresholds,
    evaluate_telemetry_file,
)
from hybrid_classifier.telemetry.schema import TelemetryValidationError
from hybrid_classifier.telemetry.shadow_triage import ShadowTelemetryTriager

TELEMETRY_EVAL_DESCRIPTION = (
    "Evaluate scored request telemetry JSONL using 100% deterministic hard alerts "
    "(routing_drift, error_spike, latency_spike, schema_mismatch, corrupt_input, empty_input). "
    "Deterministic hard gates never use ML and fail closed on empty or corrupt input. "
    "Optional --shadow-bundle runs an additive fail-open shadow classifier that logs "
    "shadow_triage alongside deterministic results and never overrides hard alerts or exit codes. "
    "Exit codes: 0 ok (no hard alerts), 1 hard alert fired, 2 usage or input error."
)


def _cmd_telemetry_eval(args: argparse.Namespace) -> int:
    try:
        baseline = (
            BaselineEnvelope.from_routing_spec(
                args.baseline_routing,
                expected_schema_version=args.expected_schema_version,
            )
            if args.baseline_routing
            else None
        )
        thresholds = TelemetryThresholds(
            max_routing_drift=args.max_routing_drift,
            max_error_rate=args.max_error_rate,
            max_p95_ms=args.max_p95_ms,
            max_corrupt_lines=args.max_corrupt_lines,
            expected_schema_version=args.expected_schema_version,
        )
        shadow_triager = (
            ShadowTelemetryTriager(
                bundle_path=args.shadow_bundle,
                keyring_path=args.shadow_keyring,
                allow_unsigned=bool(args.shadow_allow_unsigned),
            )
            if args.shadow_bundle
            else None
        )
        evaluation = evaluate_telemetry_file(
            args.input,
            baseline=baseline,
            thresholds=thresholds,
            shadow_triager=shadow_triager,
        )
    except (TelemetryValidationError, OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2

    cli_output.emit(evaluation.to_dict(), args)
    return 0 if evaluation.ok else 1


def register_telemetry_subcommands(sub: argparse._SubParsersAction) -> None:
    """register hc telemetry eval on the root hc subparsers."""

    p_tel = sub.add_parser(
        "telemetry",
        help="Deterministic telemetry evaluation and additive shadow triage commands.",
    )
    tel_sub = p_tel.add_subparsers(dest="telemetry_command", required=True)

    p_eval = tel_sub.add_parser(
        "eval",
        help="Evaluate telemetry JSONL with deterministic hard gates and optional shadow triage.",
        description=TELEMETRY_EVAL_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_eval.add_argument("--input", required=True, help="path to telemetry JSONL file.")
    p_eval.add_argument(
        "--baseline-routing",
        default=None,
        help="baseline routing rates as accept,gray,reject (for example 0.7,0.2,0.1).",
    )
    p_eval.add_argument(
        "--max-routing-drift",
        type=float,
        default=0.15,
        help="maximum allowed absolute routing rate drift per band (default 0.15).",
    )
    p_eval.add_argument(
        "--max-error-rate",
        type=float,
        default=0.05,
        help="maximum allowed request error rate (default 0.05).",
    )
    p_eval.add_argument(
        "--max-p95-ms",
        type=float,
        default=None,
        help="maximum allowed p95 latency in milliseconds (optional).",
    )
    p_eval.add_argument(
        "--expected-schema-version",
        default=None,
        help="expected telemetry schema_version string (optional).",
    )
    p_eval.add_argument(
        "--max-corrupt-lines",
        type=int,
        default=0,
        help="maximum allowed corrupt JSONL lines before failing closed (default 0).",
    )
    p_eval.add_argument(
        "--shadow-bundle",
        default=None,
        help="optional standalone bundle directory for additive fail-open shadow triage.",
    )
    p_eval.add_argument(
        "--shadow-keyring",
        default=None,
        help="pinned trust keyring JSON for verifying --shadow-bundle.",
    )
    p_eval.add_argument(
        "--shadow-allow-unsigned",
        action="store_true",
        help="allow an unsigned --shadow-bundle (for local testing only).",
    )
    p_eval.set_defaults(func=_cmd_telemetry_eval)
