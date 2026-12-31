"""hc export and hc bundle verify|parity|score: standalone bundle commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from hybrid_classifier.bundles.manifest import BundleError
from hybrid_classifier.bundles.signing import SignaturePolicy, TrustKeyring
from hybrid_classifier.cli import output as cli_output

EXPORT_DESCRIPTION = (
    "Export a trained hc artifact version as a standalone bundle directory that a runner can "
    "verify and score without the hc training stack. The bundle holds head_linear.json (linear or "
    "prototype head), calibration.json (calibrator plus every operating profile), "
    "parity_fixtures.jsonl (deterministic accept, reject, and gray fixtures with expected logits, "
    "scores, decisions, and margins), and manifest.json (creator license, advisory stat_block, "
    "sha256 for every file, optional ed25519 signature). Writes go to a staging directory and are "
    "swapped in atomically. "
    "--target cpu (default) writes one cpu fp32 bundle; --target gpu writes one gpu bundle; "
    "--target both runs parity_fixtures.jsonl on the cpu and gpu runtimes and writes one dual "
    "bundle only when both pass within --eps, otherwise it writes <output>-cpu and <output>-gpu "
    "sibling bundles with separate manifests. Without --signing-key the bundle is unsigned, and "
    "hc bundle verify rejects unsigned bundles unless --allow-unsigned is given. "
    "Output: md by default, json with --json. Exit codes: 0 ok, 2 usage or export error."
)

BUNDLE_DESCRIPTION = (
    "Verify, parity-check, or score a standalone bundle produced by hc export. Every action "
    "verifies manifest signatures against pinned out-of-band public keys (--pubkey-file) before "
    "reading any model file, then checks file digests and statically inspects model.onnx. "
    "verify: check the bundle. parity: also replay parity_fixtures.jsonl and require exact "
    "decision matches and logits, scores, and margins within --eps. score: score feature rows "
    "from --input (JSONL, each line {\"features\": [...]}) or one --features JSON array. "
    "consumer policy --require-provider (default cpu) and --runtime override any runtime_hint in "
    "manifest.json. Output format: json, md, or jsonl (score only) with --format. "
    "Exit codes: verify and parity: 0 pass, 1 fail. score: 0 accept, 1 reject, 2 gray; "
    "for several rows reject wins over gray, gray wins over accept. Errors exit 2 on verify and "
    "parity; on score an error exits 2 like gray, with a JSON error on stderr."
)


def _emit(payload: Any, args: argparse.Namespace) -> None:
    cli_output.emit(payload, args)


def _error(message: str, code: int = 2) -> int:
    print(json.dumps({"error": message}, sort_keys=True), file=sys.stderr)
    return code


def _keyring_and_policy(args: argparse.Namespace) -> tuple[Any, SignaturePolicy]:
    allow_unsigned = bool(getattr(args, "allow_unsigned", False))
    if args.pubkey_file:
        keyring: Any = TrustKeyring.from_file(args.pubkey_file)
    else:
        if not allow_unsigned:
            raise BundleError("no --pubkey-file given; pass pinned public keys, or --allow-unsigned for unsigned bundles")
        keyring = TrustKeyring([])
    return keyring, SignaturePolicy(allow_unsigned=allow_unsigned)


def _cmd_export(args: argparse.Namespace) -> int:
    from hybrid_classifier.bundles.export import export_standalone_bundle, resolve_artifact_version_dir

    try:
        if args.artifact:
            version_dir = Path(args.artifact)
        else:
            if not args.classifier:
                return _error("pass --artifact <version dir> or --classifier <name> (with optional --artifact-dir and --version)")
            version_dir = resolve_artifact_version_dir(args.artifact_dir, args.classifier, args.version)
        fixture_inputs = None
        if args.fixtures:
            fixture_inputs = [
                json.loads(line) for line in Path(args.fixtures).read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        result = export_standalone_bundle(
            version_dir,
            args.output,
            target=args.target,
            license_id=args.license_id,
            terms_ref=args.terms_ref,
            signing_key=args.signing_key,
            key_id=args.key_id,
            eps=args.eps,
            fixture_inputs=fixture_inputs,
            onnx_model=args.onnx_model,
            operating_profile=args.operating_profile,
        )
    except (BundleError, OSError, ValueError) as exc:
        return _error(str(exc))
    _emit(result.to_dict(), args)
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    from hybrid_classifier.bundles.transposition import (
        BundleScorer,
        ConsumerPolicy,
        TranspositionError,
        decision_exit_code,
        format_decision,
        run_parity_check,
    )
    from hybrid_classifier.bundles.verify import verify_bundle

    action = args.bundle_action
    try:
        keyring, policy = _keyring_and_policy(args)
        if action == "verify":
            result = verify_bundle(
                args.bundle,
                keyring,
                policy=policy,
                allowed_artifact_types=("onnx_classifier", "linear_classifier"),
            )
            _emit(result.to_dict(), args)
            return 0 if result.ok else 1
        consumer = ConsumerPolicy(
            require_provider=args.require_provider,
            allowed_runtimes=tuple(args.allowed_runtime) if args.allowed_runtime else ConsumerPolicy().allowed_runtimes,
        )
        if action == "parity":
            parity = run_parity_check(
                args.bundle,
                args.runtime,
                keyring=keyring,
                policy=policy,
                consumer_policy=consumer,
                eps=args.eps,
            )
            _emit(parity.to_dict(), args)
            return 0 if parity.ok else 1
        rows: list[Any] = []
        if args.features:
            rows.append(json.loads(args.features))
        if args.input:
            for line in Path(args.input).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        if not rows:
            return _error("score needs --features '[...]' or --input <jsonl>")
        scorer = BundleScorer.open(
            args.bundle,
            keyring,
            policy=policy,
            consumer_policy=consumer,
            runtime=args.runtime,
        )
        decisions = [
            scorer.score(row, operating_profile=args.profile, label=args.label)
            for row in rows
        ]
    except (BundleError, OSError, ValueError) as exc:
        return _error(str(exc))
    fmt = getattr(args, "decision_format", None) or getattr(args, "resolved_output_format", "md")
    if fmt == "markdown":
        fmt = "md"
    try:
        text = format_decision(decisions if len(decisions) > 1 or fmt == "jsonl" else decisions[0], fmt)
    except TranspositionError as exc:
        return _error(str(exc))
    print(text)
    return decision_exit_code(decisions)


def _add_trust_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pubkey-file", default=None, help='pinned trust keyring JSON ({"keys": [{"key_id", "alg", "pubkey_b64"}]}); required unless --allow-unsigned.')
    p.add_argument("--allow-unsigned", action="store_true", help="accept an unsigned bundle (default: reject unsigned bundles).")


def register_bundle_subcommands(sub: Any) -> None:
    p_exp = sub.add_parser(
        "export",
        help="Export a trained artifact version as a standalone bundle (signed when --signing-key is given).",
        description=EXPORT_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_exp.add_argument("--artifact", default=None, help="artifact version directory (contains head.json, profiles.json, manifest.json).")
    p_exp.add_argument("--artifact-dir", default="artifacts", help="artifact store root used with --classifier (default artifacts).")
    p_exp.add_argument("--classifier", default=None, help="classifier name inside --artifact-dir.")
    p_exp.add_argument("--version", default=None, help="artifact version such as v0003 (default: current promoted version).")
    p_exp.add_argument("--output", required=True, help="output bundle directory.")
    p_exp.add_argument("--target", choices=["cpu", "gpu", "both"], default="cpu", help="cpu (default), gpu, or both (dual bundle when parity matches, else -cpu/-gpu siblings).")
    p_exp.add_argument("--license-id", default="LicenseRef-unspecified", help="creator license identifier for the artifact (SPDX or LicenseRef-...); separate from the hc license.")
    p_exp.add_argument("--terms-ref", default=None, help="optional URL or path to the creator license terms.")
    p_exp.add_argument("--signing-key", default=None, help="ed25519 private key file: 32 raw bytes or base64.")
    p_exp.add_argument("--key-id", default=None, help="key id recorded in the signature; must match the pinned trust anchor.")
    p_exp.add_argument("--eps", type=float, default=1e-5, help="parity tolerance for --target both (default 1e-5).")
    p_exp.add_argument("--fixtures", default=None, help='optional JSONL of fixture inputs ({"features": [...], "operating_profile": "balanced"}); default deterministic inputs.')
    p_exp.add_argument("--onnx-model", default=None, help="optional model.onnx taking a float feature vector, copied into the bundle.")
    p_exp.add_argument("--operating-profile", default="balanced", help="operating profile recorded in stat_block (default balanced).")
    p_exp.set_defaults(func=_cmd_export)

    p_bundle = sub.add_parser(
        "bundle",
        help="Verify, parity-check, or score a standalone bundle.",
        description=BUNDLE_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    actions = p_bundle.add_subparsers(dest="bundle_action", required=True, metavar="{verify,parity,score}")
    for name, help_text in (
        ("verify", "Verify signatures, file digests, and static model checks."),
        ("parity", "Verify, then replay parity_fixtures.jsonl within --eps."),
        ("score", "Verify, then score feature rows; exit 0 accept, 1 reject, 2 gray."),
    ):
        p = actions.add_parser(name, help=help_text, description=BUNDLE_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument("bundle", help="bundle directory.")
        _add_trust_flags(p)
        if name in ("parity", "score"):
            p.add_argument("--require-provider", choices=["cpu", "gpu", "any"], default="cpu", help="consumer provider policy (default cpu; overrides manifest runtime_hint).")
            p.add_argument("--runtime", default=None, help="force one runtime: blas_linear, onnxruntime-cpu, or onnxruntime-gpu (still checked against consumer policy).")
            p.add_argument("--allowed-runtime", action="append", default=None, help="runtime allowed by consumer policy; repeatable.")
        if name == "parity":
            p.add_argument("--eps", type=float, default=1e-5, help="numeric tolerance for logits, scores, and margins (default 1e-5).")
        if name == "score":
            p.add_argument("--features", default=None, help="one feature vector as a JSON array.")
            p.add_argument("--input", default=None, help='JSONL file of {"features": [...]} rows.')
            p.add_argument("--profile", default="balanced", help="operating profile (default balanced).")
            p.add_argument("--label", default=None, help="decide for one label only (default: accept if any label accepts, else gray if any is gray, else reject).")
            p.add_argument("--format", dest="decision_format", choices=["json", "md", "markdown", "jsonl"], default=None, help="decision output format: md (default), json, or jsonl (one decision per line).")
        p.set_defaults(func=_cmd_bundle)
