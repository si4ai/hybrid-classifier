"""CLI wiring for loop derivative, readiness gate, and multi-profile scoring commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from hybrid_classifier.actions.protocol import LoopLifecycleEvent, LoopLifecycleEventType
from hybrid_classifier.actions.webhook import (
    add_webhook_cli_args,
    build_webhook_adapter_from_args,
)
from hybrid_classifier.loop.derivatives import (
    PROFILE_ORDER,
    compute_cycle_progress,
    evaluate_cycle_gate,
    evaluate_profiles_single_pass,
    load_cycle_history,
)


def _load_profile_score_rows(
    path: str | Path,
) -> tuple[list[float] | list[Mapping[str, float]], list[bool | int] | list[list[str]]]:
    """load calibrated score + gold rows from a JSON list or JSONL file."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"profile scores file not found: {file_path}")
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return [], []
    records: list[Mapping[str, Any]]
    try:
        parsed = json.loads(raw)
    except ValueError:
        records = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"invalid JSON in {file_path} at line {idx}: {exc}"
                ) from exc
            if not isinstance(obj, Mapping):
                raise ValueError(f"expected JSON object in {file_path} at line {idx}")
            records.append(obj)
    else:
        if isinstance(parsed, list):
            if not all(isinstance(item, Mapping) for item in parsed):
                raise ValueError(f"every entry in {file_path} must be a JSON object")
            records = list(parsed)
        elif isinstance(parsed, Mapping) and isinstance(parsed.get("rows"), list):
            if not all(isinstance(item, Mapping) for item in parsed["rows"]):
                raise ValueError(f"every entry in {file_path} 'rows' must be a JSON object")
            records = list(parsed["rows"])
        else:
            raise ValueError(
                f"expected JSON list, JSON object with 'rows', or JSONL in {file_path}"
            )

    if not records:
        return [], []

    first = records[0]
    if "scores" in first and isinstance(first["scores"], Mapping):
        score_maps: list[Mapping[str, float]] = []
        gold_lists: list[list[str]] = []
        for idx, rec in enumerate(records, start=1):
            scores = rec.get("scores")
            gold = rec.get("gold", rec.get("labels"))
            if not isinstance(scores, Mapping):
                raise ValueError(f"row {idx} in {file_path} must have a mapping 'scores' field")
            if not isinstance(gold, list):
                raise ValueError(f"row {idx} in {file_path} must have a list 'gold' (or 'labels') field")
            score_maps.append({str(k): float(v) for k, v in scores.items()})
            gold_lists.append([str(lbl) for lbl in gold])
        return score_maps, gold_lists

    scalar_scores: list[float] = []
    scalar_gold: list[int] = []
    for idx, rec in enumerate(records, start=1):
        if "score" not in rec or "gold" not in rec:
            raise ValueError(
                f"row {idx} in {file_path} must contain either ('score', 'gold') "
                "or ('scores', 'gold')"
            )
        scalar_scores.append(float(rec["score"]))
        scalar_gold.append(1 if bool(rec["gold"]) else 0)
    return scalar_scores, scalar_gold


def _cmd_loop_derivatives(args: argparse.Namespace) -> int:
    from hybrid_classifier.cli import usage as cli_usage
    from hybrid_classifier.cli.usage import emit_error

    try:
        history = load_cycle_history(args.input)
        series = compute_cycle_progress(
            history,
            eps_hours=float(args.eps_hours),
            allow_split_drift=bool(args.allow_split_drift),
            sort_by_cycle=not bool(args.no_sort),
        )
    except (ValueError, FileNotFoundError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2

    payload = {
        "count": len(series),
        "series": [item.to_dict() for item in series],
        "latest": series[-1].to_dict() if series else None,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_loop_gate(args: argparse.Namespace) -> int:
    from hybrid_classifier.cli import usage as cli_usage
    from hybrid_classifier.cli.usage import emit_error

    try:
        adapter = build_webhook_adapter_from_args(args)
        history = load_cycle_history(args.input)
        decision = evaluate_cycle_gate(
            history,
            target_metric=float(args.target_metric),
            min_delta=float(args.min_delta),
            min_class_support=int(args.min_class_support),
            max_flat_cycles=int(args.max_flat_cycles),
            max_gray_zone_rate=(
                float(args.max_gray_zone_rate)
                if args.max_gray_zone_rate is not None
                else None
            ),
            shadow_verified=bool(args.shadow_verified),
            diverse_exploration_exhausted=not bool(args.exploration_active),
            eps_hours=float(args.eps_hours),
            allow_split_drift=bool(args.allow_split_drift),
            sort_by_cycle=not bool(args.no_sort),
        )
    except (ValueError, FileNotFoundError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2

    payload: dict[str, Any] = decision.to_dict()
    if adapter is not None:
        event_type: LoopLifecycleEventType
        if decision.action == "paused_for_debug":
            event_type = "paused_for_debug"
        elif decision.action in ("promote_shadow", "promote_live"):
            event_type = "candidate_ready"
        else:
            event_type = "wave_finished"
        event = LoopLifecycleEvent(
            event_type=event_type,
            classifier=str(args.classifier or "unknown"),
            cycle=decision.progress.cycle,
            test_micro_f1=decision.progress.metric_value,
            delta=decision.progress.delta_metric,
            split_hash=decision.progress.eval_hash,
            artifact_path=str(args.artifact_path or ""),
            reasons=decision.reasons,
            metrics=decision.progress.to_dict(),
        )
        receipt = adapter.dispatch(event)
        payload["webhook_receipt"] = receipt.to_dict()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_loop_profiles(args: argparse.Namespace) -> int:
    from hybrid_classifier.cli import usage as cli_usage
    from hybrid_classifier.cli.usage import emit_error

    try:
        scores, gold = _load_profile_score_rows(args.input)
        labels = (
            tuple(lbl.strip() for lbl in str(args.labels).split(",") if lbl.strip())
            if args.labels
            else None
        )
        summary = evaluate_profiles_single_pass(
            scores,
            gold,
            labels=labels,
            config_profile=str(args.config_profile),
            cli_profile=args.profile,
        )
    except (ValueError, FileNotFoundError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2

    print(json.dumps(summary.to_dict(), indent=2, sort_keys=True))
    return 0


def register_derivatives_subcommands(loop_subparsers: Any) -> None:
    """register hc loop derivatives, gate, and profiles subcommands."""

    p_deriv = loop_subparsers.add_parser(
        "derivatives",
        help="compute 1st/2nd cycle derivatives, rate per hour, train-eval gap, and gray-zone trends.",
    )
    p_deriv.add_argument(
        "--input",
        required=True,
        help="JSON list, JSON object with 'history'/'cycles', or JSONL of cycle metric points.",
    )
    p_deriv.add_argument(
        "--eps-hours",
        type=float,
        default=1e-6,
        help="minimum compute-hour floor for rate_per_hour division (default 1e-6).",
    )
    p_deriv.add_argument(
        "--allow-split-drift",
        action="store_true",
        help="allow comparing cycles with differing eval_hash or dataset_version.",
    )
    p_deriv.add_argument(
        "--no-sort",
        action="store_true",
        help="reject out-of-order cycle numbers instead of sorting by ascending cycle.",
    )
    p_deriv.set_defaults(func=_cmd_loop_derivatives)

    p_gate = loop_subparsers.add_parser(
        "gate",
        help="evaluate readiness and stop-and-debug gate over cycle history.",
    )
    p_gate.add_argument(
        "--input",
        required=True,
        help="JSON list, JSON object with 'history'/'cycles', or JSONL of cycle metric points.",
    )
    p_gate.add_argument(
        "--target-metric",
        type=float,
        required=True,
        help="target metric threshold for promotion readiness.",
    )
    p_gate.add_argument(
        "--min-delta",
        type=float,
        default=0.0,
        help="minimum positive delta considered progress (default 0.0).",
    )
    p_gate.add_argument(
        "--min-class-support",
        type=int,
        default=5,
        help="minimum class support floor before flagging needs_more_data (default 5).",
    )
    p_gate.add_argument(
        "--max-flat-cycles",
        type=int,
        default=1,
        help="consecutive flat cycles (delta <= min_delta) before paused_for_debug (default 1).",
    )
    p_gate.add_argument(
        "--max-gray-zone-rate",
        type=float,
        default=None,
        help="optional gray-zone rate ceiling in [0.0, 1.0]; exceeding pauses for debug.",
    )
    p_gate.add_argument(
        "--shadow-verified",
        action="store_true",
        help="mark shadow deployment as verified so clearing target emits promote_live.",
    )
    p_gate.add_argument(
        "--exploration-active",
        action="store_true",
        help="indicate diverse exploration is not yet exhausted (suppresses flat-cycle pause).",
    )
    p_gate.add_argument(
        "--eps-hours",
        type=float,
        default=1e-6,
        help="minimum compute-hour floor for rate_per_hour division (default 1e-6).",
    )
    p_gate.add_argument(
        "--allow-split-drift",
        action="store_true",
        help="allow comparing cycles with differing eval_hash or dataset_version.",
    )
    p_gate.add_argument(
        "--no-sort",
        action="store_true",
        help="reject out-of-order cycle numbers instead of sorting by ascending cycle.",
    )
    p_gate.add_argument(
        "--classifier",
        default="unknown",
        help="classifier name included in optional webhook lifecycle payload.",
    )
    p_gate.add_argument(
        "--artifact-path",
        default="",
        help="optional candidate artifact path included in webhook lifecycle payload.",
    )
    add_webhook_cli_args(p_gate)
    p_gate.set_defaults(func=_cmd_loop_gate)

    p_prof = loop_subparsers.add_parser(
        "profiles",
        help="evaluate recall, balanced, and precision profiles simultaneously in one pass.",
    )
    p_prof.add_argument(
        "--input",
        required=True,
        help="JSON list, JSON object with 'rows', or JSONL of calibrated score + gold rows.",
    )
    p_prof.add_argument(
        "--config-profile",
        default="balanced",
        choices=list(PROFILE_ORDER),
        help="base profile from config (default balanced).",
    )
    p_prof.add_argument(
        "--profile",
        default=None,
        choices=list(PROFILE_ORDER),
        help="optional CLI profile override (wins over --config-profile).",
    )
    p_prof.add_argument(
        "--labels",
        default=None,
        help="optional comma-separated label list for multi-label score maps.",
    )
    p_prof.set_defaults(func=_cmd_loop_profiles)
