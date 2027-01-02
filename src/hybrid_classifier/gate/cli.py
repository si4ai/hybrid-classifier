"""CLI subcommands for hc gate (calibrate, verify)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from hybrid_classifier.gate.calibrate import calibrate_oof, load_oof_table
from hybrid_classifier.gate.spec import GateSpec, load_gate_spec
from hybrid_classifier.gate.verify import OneShotSentinelError, verify_gate


def _is_json(args: argparse.Namespace) -> bool:
    if getattr(args, "resolved_output_format", None) == "json":
        return True
    if getattr(args, "output_json", False):
        return True
    return getattr(args, "output_format", None) == "json"


def _emit(payload: dict[str, Any], args: argparse.Namespace, title: str) -> None:
    if _is_json(args):
        print(json.dumps(payload, sort_keys=True))
        return
    lines = [f"# {title}", ""]
    for key in sorted(payload.keys()):
        val = payload[key]
        if isinstance(val, (dict, list)):
            lines.append(f"- {key}: `{json.dumps(val, sort_keys=True)}`")
        else:
            lines.append(f"- {key}: {val}")
    print("\n".join(lines))


def _cmd_calibrate(args: argparse.Namespace) -> int:
    spec = load_gate_spec(args.gate_spec) if args.gate_spec else GateSpec()
    table = load_oof_table(args.oof, pos_label=args.pos_label)
    res = calibrate_oof(
        y=table["y"],
        probs=table["probs"],
        folds=table["folds"],
        spec=spec,
        classifier=args.classifier or spec.classifier,
        cycle=args.cycle,
        recipe=args.recipe_name,
        recipe_sha256=args.recipe_sha256,
        winner=args.winner,
        locked_test_sha256=args.locked_test_sha256 or spec.locked_test_sha256,
        champion_oof_probs=table.get("champion_oof_probs"),
        champion_thr_hr=table.get("champion_thr_hr"),
        output_dir=args.out,
        label_mapping=table.get("label_mapping"),
    )
    payload = res.to_dict()
    payload["selection_path"] = str(res.selection_path) if res.selection_path else None
    _emit(payload, args, "hc gate calibrate")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    spec = load_gate_spec(args.gate_spec) if args.gate_spec else GateSpec()
    try:
        verdict = verify_gate(
            selection_path=args.selection,
            test_path=args.test,
            spec=spec,
            sentinel_path=args.sentinel,
            candidate_probs_path=args.candidate_probs,
            champion_probs_path=args.champion_probs,
            train_path=args.train,
            expected_test_sha256=args.expected_test_sha256,
            expected_selection_sha256=args.selection_sha256,
            bundle_dir=args.bundle,
            keyring_path=args.keyring,
            allow_unsigned=args.allow_unsigned,
            pos_label=args.pos_label,
            output_path=args.out,
        )
    except OneShotSentinelError as exc:
        print(json.dumps({"error": str(exc), "verdict": "PAUSED_FOR_DEBUG"}))
        return 2
    payload = verdict.to_dict()
    _emit(payload, args, f"hc gate verify ({verdict.verdict})")
    return 0 if verdict.ok else 1


def register_gate_subcommand(subparsers: Any) -> None:
    p_gate = subparsers.add_parser(
        "gate",
        help="OOF-only threshold calibration and one-shot locked-test promotion gate.",
        description=(
            "gate: 'hc gate calibrate' freezes OOF-only thresholds "
            "(never reads test.jsonl); 'hc gate verify' enforces an atomic one-shot sentinel, "
            "locked-test SHA-256, zero train/test overlap, champion comparison, fresh-process "
            "ONNX parity, and bundle hygiene, emitting PROMOTE or PAUSED_FOR_DEBUG."
        ),
    )
    gate_sub = p_gate.add_subparsers(dest="gate_action", required=True)

    p_cal = gate_sub.add_parser(
        "calibrate",
        help="freeze OOF-only thresholds (thr_bal, thr_hr <= thr_bal) into selection.json + selection.sha256.",
    )
    p_cal.add_argument("--oof", required=True, help="grouped OOF JSON or JSONL (never test.jsonl)")
    p_cal.add_argument("--gate-spec", default=None, help="path to gate_spec.json")
    p_cal.add_argument("--classifier", default=None, help="classifier name recorded in selection.json")
    p_cal.add_argument("--cycle", default="cycle1", help="cycle identifier recorded in selection.json")
    p_cal.add_argument("--recipe-name", default="cpu-fast", help="recipe name recorded in selection.json")
    p_cal.add_argument("--recipe-sha256", default="", help="recipe SHA-256 recorded in selection.json")
    p_cal.add_argument("--winner", default="candidate", help="winner label recorded in selection.json")
    p_cal.add_argument("--locked-test-sha256", default=None, help="locked test SHA-256 hash only (never reads test)")
    p_cal.add_argument("--pos-label", default=None, help="positive label name when OOF uses string labels")
    p_cal.add_argument("--out", required=True, help="output directory for selection.json and selection.sha256")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_ver = gate_sub.add_parser(
        "verify",
        help="one-shot locked-test verification, champion comparison, ONNX parity, and hygiene gate.",
    )
    p_ver.add_argument("--selection", required=True, help="path to frozen selection.json")
    p_ver.add_argument("--selection-sha256", default=None, help="expected SHA-256 hex or .sha256 file")
    p_ver.add_argument("--test", required=True, help="path to locked test.jsonl")
    p_ver.add_argument("--expected-test-sha256", default=None, help="expected SHA-256 of locked test.jsonl")
    p_ver.add_argument("--train", default=None, help="path to train.jsonl for zero-overlap check")
    p_ver.add_argument("--candidate-probs", required=True, help="candidate probabilities JSON/JSONL on locked test")
    p_ver.add_argument("--champion-probs", default=None, help="optional champion probabilities JSON/JSONL on locked test")
    p_ver.add_argument("--gate-spec", default=None, help="path to gate_spec.json")
    p_ver.add_argument("--sentinel", required=True, help="per-cycle atomic one-shot sentinel path")
    p_ver.add_argument("--bundle", default=None, help="exported bundle directory for fresh-process ONNX parity & hygiene")
    p_ver.add_argument("--keyring", default=None, help="trust keyring JSON path when bundle is signed")
    p_ver.add_argument("--allow-unsigned", action="store_true", help="allow unsigned bundle verification")
    p_ver.add_argument("--pos-label", default=None, help="positive label name when test.jsonl uses string labels")
    p_ver.add_argument("--out", default=None, help="optional output path for verdict.json")
    p_ver.set_defaults(func=_cmd_verify)
