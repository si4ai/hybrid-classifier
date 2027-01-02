"""standalone hc-runtime CLI entrypoint (verify, parity, score, gate, serve, service-template)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence


def _load_modules():
    try:
        from hc_runtime._bundles import daemon, service_wrappers, signing, transposition, verify
        return daemon, service_wrappers, signing, transposition, verify
    except ImportError:
        from hybrid_classifier.bundles import daemon, service_wrappers, signing, transposition, verify
        return daemon, service_wrappers, signing, transposition, verify


def _format_check_md(action: str, payload: dict[str, object]) -> str:
    lines = [f"# hc-runtime {action}", ""]
    for key in sorted(payload.keys()):
        val = payload[key]
        if isinstance(val, (dict, list)):
            lines.append(f"- {key}: `{json.dumps(val, sort_keys=True)}`")
        else:
            lines.append(f"- {key}: {val}")
    return "\n".join(lines)


def _runtime_version() -> str:
    try:
        from hc_runtime import __version__ as rt_ver

        return str(rt_ver)
    except ImportError:
        from hybrid_classifier import __version__ as hc_ver

        return str(hc_ver)


def main(argv: Sequence[str] | None = None) -> int:
    daemon, service_wrappers, signing, transposition, verify = _load_modules()
    parser = argparse.ArgumentParser(
        prog="hc-runtime",
        description="standalone verified bundle runner (verify, parity, score, gate, serve).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hc-runtime {_runtime_version()}",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    for name in ("verify", "parity", "score", "gate"):
        p = sub.add_parser(name)
        if name == "gate":
            p.add_argument("bundle", nargs="?", default=None)
            p.add_argument("--bundle", dest="bundle_opt", default=None)
        else:
            p.add_argument("bundle", nargs="?", default=None)
            p.add_argument("--bundle", dest="bundle_opt", default=None)
        p.add_argument("--keyring", "--pubkey-file", dest="keyring", default=None)
        p.add_argument("--allow-unsigned", action="store_true")
        if name in ("parity", "score", "gate"):
            p.add_argument("--require-provider", choices=["cpu", "gpu", "any"], default="cpu")
            p.add_argument("--runtime", default=None)
        if name in ("verify", "parity"):
            p.add_argument("--format", dest="output_format", choices=["json", "md"], default="json")
            p.add_argument("--json", dest="as_json", action="store_true", help="emit JSON output.")
        if name == "parity":
            p.add_argument("--eps", type=float, default=2e-5, help="numeric tolerance for logits, scores, and margins (default 2e-5).")
        if name in ("score", "gate"):
            p.add_argument("--features", default=None)
            p.add_argument("--input", default=None)
            p.add_argument("--profile", default="balanced")
            p.add_argument("--label", default=None)
            p.add_argument("--format", dest="decision_format", choices=["json", "md", "jsonl"], default="json")
            p.add_argument("--json", dest="as_json", action="store_true", help="emit JSON output.")
        if name == "gate":
            p.add_argument("--gray-exit-code", type=int, default=2)
            p.add_argument("--fail-on-gray", action="store_true")

    p_serve = sub.add_parser("serve")
    daemon.add_daemon_arguments(p_serve, bundle_positional=True)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.action == "serve":
        return daemon.run_daemon_from_args(args)

    bundle = getattr(args, "bundle_opt", None) or getattr(args, "bundle", None)
    if not bundle:
        print(json.dumps({"error": "bundle path is required"}, sort_keys=True), file=sys.stderr)
        return 4 if args.action in ("score", "gate") else 2

    policy = signing.SignaturePolicy(allow_unsigned=bool(args.allow_unsigned))
    try:
        keyring = signing.TrustKeyring.from_file(args.keyring) if args.keyring else signing.TrustKeyring([])
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 3 if args.action in ("score", "gate") else 2

    if args.action == "verify":
        res = verify.verify_bundle(
            bundle,
            keyring,
            policy=policy,
            allowed_artifact_types=("onnx_classifier", "linear_classifier", "blend_onnx"),
        )
        out_fmt = "json" if getattr(args, "as_json", False) else getattr(args, "output_format", "json")
        if out_fmt == "md":
            print(_format_check_md("verify", res.to_dict()))
        else:
            print(json.dumps(res.to_dict(), sort_keys=True))
        return 0 if res.ok else 1

    consumer = transposition.ConsumerPolicy(require_provider=args.require_provider)
    if args.action == "parity":
        res = transposition.run_parity_check(
            bundle,
            args.runtime,
            keyring=keyring,
            policy=policy,
            consumer_policy=consumer,
            eps=args.eps,
        )
        out_fmt = "json" if getattr(args, "as_json", False) else getattr(args, "output_format", "json")
        if out_fmt == "md":
            print(_format_check_md("parity", res.to_dict()))
        else:
            print(json.dumps(res.to_dict(), sort_keys=True))
        return 0 if res.ok else 1

    # score / gate
    from pathlib import Path

    try:
        scorer = transposition.BundleScorer.open(
            bundle,
            keyring,
            policy=policy,
            consumer_policy=consumer,
            runtime=args.runtime,
        )
    except transposition.BundleVerificationFailed as exc:
        print(json.dumps({"error": str(exc), "stage": exc.stage}, sort_keys=True), file=sys.stderr)
        return 3
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 4

    try:
        rows = []
        if args.features:
            rows.append(json.loads(args.features))
        if args.input:
            raw_text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
            for line in raw_text.splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        if not rows:
            raise ValueError("pass --features or --input")
        decisions = [
            transposition.guard_empty_input(
                scorer, r, scorer.score(r, operating_profile=args.profile, label=args.label)
            )
            for r in rows
        ]
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 4

    dec_fmt = "json" if getattr(args, "as_json", False) else args.decision_format
    print(transposition.format_decision(decisions if len(decisions) > 1 else decisions[0], dec_fmt))
    code = transposition.decision_exit_code(decisions)
    if args.action == "gate" and code == 2:
        return 1 if args.fail_on_gray else int(args.gray_exit_code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
