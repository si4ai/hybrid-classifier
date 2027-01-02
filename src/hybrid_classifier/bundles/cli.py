"""hc export and hc bundle verify|parity|score|gate|serve: standalone bundle commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from hybrid_classifier.bundles.archive import ArchiveError
from hybrid_classifier.bundles.daemon import (
    DAEMON_DESCRIPTION,
    add_daemon_arguments,
    run_daemon_from_args,
)
from hybrid_classifier.bundles.manifest import (
    BundleError,
    BundlePathError,
    ManifestError,
    NonFiniteFloatError,
)
from hybrid_classifier.bundles.onnx_inspect import OnnxInspectionError
from hybrid_classifier.bundles.signing import SignatureError, SignaturePolicy, TrustKeyring
from hybrid_classifier.cli import output as cli_output

EXIT_ACCEPT = 0
EXIT_REJECT = 1
EXIT_GRAY = 2
EXIT_VERIFY_ERROR = 3
EXIT_RUNTIME_ERROR = 4

EXPORT_DESCRIPTION = (
    "Export a trained hc artifact version as a standalone bundle directory that a runner can "
    "verify and score without the hc training stack. The bundle holds head_linear.json (linear, "
    "prototype, or multiclass_softmax head), calibration.json (calibrator plus every operating profile), "
    "parity_fixtures.jsonl (deterministic accept, reject, and gray fixtures with expected logits, "
    "scores, decisions, and margins), and manifest.json (creator license, advisory stat_block, "
    "sha256 for every file, optional ed25519 signature). Writes go to a staging directory and are "
    "swapped in atomically. "
    "--target cpu (default) writes one cpu fp32 bundle; --target gpu writes one gpu bundle; "
    "--target both runs parity_fixtures.jsonl on the cpu and gpu runtimes and writes one dual "
    "bundle only when both pass within --eps, otherwise it writes <output>-cpu and <output>-gpu "
    "sibling bundles with separate manifests. Without --signing-key the bundle is unsigned, and "
    "hc bundle verify rejects unsigned bundles unless --allow-unsigned is given. "
    "Optional manifest contract flags: --feature-schema (JSON or @file), --text-preprocess (JSON or @file), "
    "--min-runner-version (PEP 440), --cycle-id, --model-backend, and --target-perf-range (JSON or @file). "
    "Output: md by default, json with --json. Exit codes: 0 ok, 2 usage or export error."
)

BUNDLE_DESCRIPTION = (
    "Verify, parity-check, score, gate, or serve a standalone bundle produced by hc export. Every "
    "action verifies manifest signatures against pinned out-of-band public keys "
    "(--pubkey-file / --keyring) before reading any model file, then checks file digests and "
    "statically inspects model.onnx. "
    "verify: check the bundle. parity: also replay parity_fixtures.jsonl and require exact "
    "decision matches and logits, scores, and margins within --eps. score: score feature rows "
    "from --input (JSONL or '-' for stdin) or one --features JSON array. gate: CI/script gate "
    "wrapper with --bundle, --keyring, --input/stdin, --profile, --format, --require-provider, "
    "--gray-exit-code (default 2), and --fail-on-gray. serve: run the hc-artifactd local HTTP "
    "daemon with atomic reload/rollback and optional HMAC webhooks. "
    "Every action takes the bundle directory as <bundle> or --bundle <dir>. "
    "consumer policy --require-provider (default cpu) and --runtime override any runtime_hint in "
    "manifest.json. Without --runtime, an onnx_classifier bundle runs on onnxruntime; if onnxruntime "
    "cannot run it fails instead of silently falling back to blas_linear (pass --runtime blas_linear "
    "to check the linear head). score and gate return gray for an all-zero feature vector that the "
    "head alone would accept (empty input guard); parity checks the raw model output. "
    "Output format: json, md, or jsonl (score/gate) with --format. "
    "Exit codes: verify and parity: 0 pass, 1 fail, 2 usage or verification error. "
    "score and gate: 0 accept, 1 reject, 2 gray (or --gray-exit-code on gate), 3 bundle "
    "verification/signature/trust/schema error, 4 runtime/input/CLI usage error; for several rows "
    "reject wins over gray, gray wins over accept."
)

GATE_DESCRIPTION = (
    "Script and CI gate wrapper over verified standalone bundle scoring. Verifies manifest "
    "signatures against --keyring/--pubkey-file (unless --allow-unsigned), scores input from "
    "--input <file|->, --features '[...]', or piped stdin, and exits with a non-colliding gate "
    "status code. For several rows, reject wins over gray and gray wins over accept. "
    "Use --fail-on-gray (shorthand for --gray-exit-code 1) to treat uncertain gray rows as gate "
    "failures. "
    "Exit codes: 0 accept (pass), 1 reject (fail gate), 2 gray (or --gray-exit-code), "
    "3 bundle verification/signature/trust/schema error, 4 runtime/input/CLI usage error."
)


def _emit(payload: Any, args: argparse.Namespace) -> None:
    cli_output.emit(payload, args)


def _error(message: str, code: int = 2) -> int:
    print(json.dumps({"error": message}, sort_keys=True), file=sys.stderr)
    return code


def _keyring_and_policy(args: argparse.Namespace) -> tuple[Any, SignaturePolicy]:
    allow_unsigned = bool(getattr(args, "allow_unsigned", False))
    if args.pubkey_file:
        try:
            keyring: Any = TrustKeyring.from_file(args.pubkey_file)
        except (BundleError, OSError, ValueError) as exc:
            raise SignatureError(f"failed to load trust keyring {args.pubkey_file!r}: {exc}") from exc
    else:
        if not allow_unsigned:
            raise SignatureError(
                "no --pubkey-file/--keyring given; pass pinned public keys, or --allow-unsigned for unsigned bundles"
            )
        keyring = TrustKeyring([])
    return keyring, SignaturePolicy(allow_unsigned=allow_unsigned)


def _classify_score_error(exc: Exception) -> int:
    from hybrid_classifier.bundles.transposition import BundleVerificationFailed, TranspositionError

    if isinstance(
        exc,
        (
            BundleVerificationFailed,
            ManifestError,
            SignatureError,
            ArchiveError,
            OnnxInspectionError,
            BundlePathError,
            NonFiniteFloatError,
        ),
    ):
        return EXIT_VERIFY_ERROR
    if isinstance(exc, TranspositionError):
        return EXIT_RUNTIME_ERROR
    if isinstance(exc, BundleError):
        return EXIT_VERIFY_ERROR
    return EXIT_RUNTIME_ERROR


def _parse_input_text(raw: str) -> list[Any]:
    stripped = raw.strip()
    if not stripped:
        return []
    # accept either a single JSON document (object, feature array, or list of objects) or JSONL
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        rows: list[Any] = []
        for line in stripped.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        if not parsed:
            return []
        if all(isinstance(item, (dict, list)) for item in parsed):
            return parsed
        return [parsed]
    raise ValueError("input JSON must be an object, feature array, or JSONL of rows")


def _load_scoring_rows(args: argparse.Namespace, *, allow_implicit_stdin: bool) -> list[Any]:
    rows: list[Any] = []
    if getattr(args, "features", None):
        rows.append(json.loads(args.features))
    input_spec = getattr(args, "input", None)
    if input_spec is not None:
        if input_spec == "-":
            rows.extend(_parse_input_text(sys.stdin.read()))
        else:
            rows.extend(_parse_input_text(Path(input_spec).read_text(encoding="utf-8")))
    elif not rows and allow_implicit_stdin and not sys.stdin.isatty():
        rows.extend(_parse_input_text(sys.stdin.read()))
    return rows


def _resolve_bundle_arg(args: argparse.Namespace) -> str | None:
    pos_bundle = getattr(args, "bundle", None)
    opt_bundle = getattr(args, "bundle_opt", None)
    if pos_bundle and opt_bundle and pos_bundle != opt_bundle:
        raise ValueError("pass bundle path either positionally or via --bundle, not both")
    return opt_bundle or pos_bundle


def _load_json_arg(raw: str | None, *, flag: str) -> Any:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        raise ValueError(f"{flag} must not be empty")
    if text.startswith("@"):
        path = Path(text[1:])
        return json.loads(path.read_text(encoding="utf-8"))
    if text[0] not in "{[":
        path = Path(text)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(text)


def _cmd_export(args: argparse.Namespace) -> int:
    from hybrid_classifier.bundles.export import (
        export_standalone_bundle,
        resolve_artifact_from_ledger,
        resolve_artifact_version_dir,
    )

    try:
        ledger_stat_block = None
        ledger_cycle_id = None
        if getattr(args, "from_ledger", None):
            if not args.classifier:
                return _error("--from-ledger requires --classifier <name>")
            version_dir, ledger_stat_block, ledger_cycle_id = resolve_artifact_from_ledger(
                args.from_ledger,
                args.classifier,
                target=args.target,
            )
        elif args.artifact:
            version_dir = Path(args.artifact)
        else:
            if not args.classifier:
                return _error("pass --from-ledger <ledger.json> --classifier <name>, --artifact <version dir>, or --classifier <name> (with optional --artifact-dir and --version)")
            version_dir = resolve_artifact_version_dir(args.artifact_dir, args.classifier, args.version)
        fixture_inputs = None
        if args.fixtures:
            fixture_inputs = [
                json.loads(line) for line in Path(args.fixtures).read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        feature_schema = _load_json_arg(getattr(args, "feature_schema", None), flag="--feature-schema")
        text_preprocess = _load_json_arg(getattr(args, "text_preprocess", None), flag="--text-preprocess")
        target_perf_range = _load_json_arg(getattr(args, "target_perf_range", None), flag="--target-perf-range")
        result = export_standalone_bundle(
            version_dir,
            args.output,
            target=args.target,
            license_id=args.license,
            terms_ref=args.terms_ref,
            signing_key=args.signing_key,
            key_id=args.key_id,
            eps=args.eps,
            fixture_inputs=fixture_inputs,
            onnx_model=args.onnx_model,
            export_format=(
                "auto"
                if getattr(args, "export_format", "auto") in ("md", "markdown", "json")
                else getattr(args, "export_format", "auto")
            ),
            operating_profile=args.operating_profile,
            feature_schema=feature_schema,
            text_preprocess=text_preprocess,
            min_runner_version=getattr(args, "min_runner_version", None),
            stat_block=ledger_stat_block,
            cycle_id=getattr(args, "cycle_id", None) or ledger_cycle_id,
            model_backend=getattr(args, "model_backend", None),
            target_perf_range=target_perf_range,
            verify=not bool(getattr(args, "no_verify", False)),
            keyring_path=getattr(args, "keyring", None),
        )
    except (BundleError, ImportError, OSError, ValueError) as exc:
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
        guard_empty_input,
        run_parity_check,
    )
    from hybrid_classifier.bundles.verify import verify_bundle

    action = args.bundle_action
    if action == "serve":
        return run_daemon_from_args(args)

    if action in ("verify", "parity"):
        try:
            bundle_path = _resolve_bundle_arg(args)
            if not bundle_path:
                return _error("missing bundle directory; pass <bundle> or --bundle <dir>", code=2)
            keyring, policy = _keyring_and_policy(args)
            if action == "verify":
                result = verify_bundle(
                    bundle_path,
                    keyring,
                    policy=policy,
                    allowed_artifact_types=("onnx_classifier", "linear_classifier", "blend_onnx"),
                )
                _emit(result.to_dict(), args)
                return 0 if result.ok else 1
            consumer = ConsumerPolicy(
                require_provider=args.require_provider,
                allowed_runtimes=tuple(args.allowed_runtime) if args.allowed_runtime else ConsumerPolicy().allowed_runtimes,
            )
            parity = run_parity_check(
                bundle_path,
                args.runtime,
                keyring=keyring,
                policy=policy,
                consumer_policy=consumer,
                eps=args.eps,
            )
            _emit(parity.to_dict(), args)
            return 0 if parity.ok else 1
        except (BundleError, ImportError, OSError, ValueError) as exc:
            return _error(str(exc), code=2)

    # action is "score" or "gate": non-colliding exit codes (0/1/2/3/4)
    try:
        bundle_path = _resolve_bundle_arg(args)
        if not bundle_path:
            return _error("missing bundle directory; pass <bundle> or --bundle <dir>", code=EXIT_RUNTIME_ERROR)
        gray_code = EXIT_GRAY
        if action == "gate":
            gray_code = int(getattr(args, "gray_exit_code", EXIT_GRAY))
            if gray_code < 0 or gray_code > 255:
                return _error("--gray-exit-code must be between 0 and 255", code=EXIT_RUNTIME_ERROR)
            if getattr(args, "fail_on_gray", False):
                gray_code = EXIT_REJECT
        keyring, policy = _keyring_and_policy(args)
        consumer = ConsumerPolicy(
            require_provider=args.require_provider,
            allowed_runtimes=tuple(args.allowed_runtime) if args.allowed_runtime else ConsumerPolicy().allowed_runtimes,
        )
        scorer = BundleScorer.open(
            bundle_path,
            keyring,
            policy=policy,
            consumer_policy=consumer,
            runtime=args.runtime,
        )
        rows = _load_scoring_rows(args, allow_implicit_stdin=(action == "gate"))
        if not rows:
            return _error(
                f"{action} needs --features '[...]', --input <jsonl|->, or piped stdin",
                code=EXIT_RUNTIME_ERROR,
            )
        decisions = [
            guard_empty_input(
                scorer,
                row,
                scorer.score(row, operating_profile=args.profile, label=args.label),
            )
            for row in rows
        ]
    except (BundleError, ImportError, OSError, ValueError, TypeError) as exc:
        return _error(str(exc), code=_classify_score_error(exc))

    fmt = getattr(args, "decision_format", None) or getattr(args, "resolved_output_format", "md")
    if fmt == "markdown":
        fmt = "md"
    try:
        text = format_decision(decisions if len(decisions) > 1 or fmt == "jsonl" else decisions[0], fmt)
    except TranspositionError as exc:
        return _error(str(exc), code=EXIT_RUNTIME_ERROR)
    print(text)
    code = decision_exit_code(decisions)
    if action == "gate" and code == EXIT_GRAY:
        return gray_code
    return code




SERVICE_TEMPLATE_DESCRIPTION = (
    "Render a least-privilege OS service wrapper template for hc-artifactd on linux (systemd), "
    "macOS (launchd), or windows (scheduled task XML plus powershell install/uninstall script). "
    "Validates paths, ports, service names, and loopback binding by default; never embeds plaintext "
    "secrets in generated unit files or scripts. Exit codes: 0 ok, 2 usage or validation error."
)


def _cmd_service_template(args: argparse.Namespace) -> int:
    from hybrid_classifier.bundles.service_wrappers import (
        ServiceWrapperConfig,
        ServiceWrapperError,
        render_service_template,
        resolve_default_executable,
        write_service_template,
    )

    keyring = args.keyring or args.pubkey_file
    executable = args.executable if args.executable is not None else resolve_default_executable()
    try:
        cfg = ServiceWrapperConfig(
            platform=args.platform,
            bundle=args.bundle,
            keyring=keyring,
            host=args.host,
            port=args.port,
            service_name=args.service_name,
            allow_non_local=bool(args.allow_non_local),
            executable=executable,
            env_file=args.env_file,
            log_dir=args.log_dir,
        )
        rendered = render_service_template(cfg)
        payload = rendered.to_dict()
        if args.output:
            payload["written_files"] = write_service_template(rendered, args.output)
    except (ServiceWrapperError, OSError, ValueError) as exc:
        return _error(str(exc))
    _emit(payload, args)
    return 0


def _add_trust_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--pubkey-file",
        "--keyring",
        dest="pubkey_file",
        default=None,
        help='pinned trust keyring JSON ({"keys": [{"key_id", "alg", "pubkey_b64"}]}); required unless --allow-unsigned.',
    )
    p.add_argument("--allow-unsigned", action="store_true", help="accept an unsigned bundle (default: reject unsigned bundles).")


def register_bundle_subcommands(sub: Any) -> None:
    p_exp = sub.add_parser(
        "export",
        help="Export a trained artifact version as a standalone bundle (signed when --signing-key is given).",
        description=EXPORT_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_exp.add_argument("--from-ledger", default=None, help="hc-loops-ledger/1 JSON file; resolves the verified champion artifact for --classifier and embeds truthful held-out stat_block metadata.")
    p_exp.add_argument("--artifact", default=None, help="artifact version directory (contains head.json, profiles.json, manifest.json).")
    p_exp.add_argument("--artifact-dir", default="artifacts", help="artifact store root used with --classifier (default artifacts).")
    p_exp.add_argument("--classifier", default=None, help="classifier name inside --artifact-dir.")
    p_exp.add_argument("--version", default=None, help="artifact version such as v0003 (default: current promoted version).")
    p_exp.add_argument("--output", required=True, help="output bundle directory.")
    p_exp.add_argument("--target", choices=["cpu", "gpu", "both"], default="cpu", help="cpu (default), gpu, or both (dual bundle when parity matches, else -cpu/-gpu siblings).")
    p_exp.add_argument("--license", dest="license", choices=["Apache-2.0", "MIT"], default=None, help="SPDX license identifier for the exported artifact (Apache-2.0 or MIT); overrides pack metadata license.")
    p_exp.add_argument("--terms-ref", default=None, help="optional URL or path to the creator license terms.")
    p_exp.add_argument("--signing-key", default=None, help="ed25519 private key file: 32 raw bytes, base64, or unencrypted PEM.")
    p_exp.add_argument("--key-id", default=None, help="key id recorded in the signature; must match the pinned trust anchor.")
    p_exp.add_argument("--keyring", "--pubkey-file", dest="keyring", default=None, help="optional pinned trust keyring JSON used to verify the signed bundle during export.")
    p_exp.add_argument("--no-verify", action="store_true", help="skip automatic post-export verify, empty-input guard, and parity replay (not recommended).")
    p_exp.add_argument("--eps", type=float, default=2e-5, help="parity tolerance for --target both (default 2e-5).")
    p_exp.add_argument("--fixtures", default=None, help='optional JSONL of fixture inputs ({"features": [...], "operating_profile": "balanced"}); default deterministic inputs.')
    p_exp.add_argument("--format", dest="export_format", choices=["auto", "linear", "onnx", "md", "markdown", "json"], default="auto", help="bundle model format: auto (linear for cpu, onnx for gpu/both), linear (zero-dep CPU only), or onnx (auto-exported model.onnx for portable CPU or GPU batch). md, markdown, and json select the stdout format instead and leave the bundle format at auto; --md and --json do the same.")
    p_exp.add_argument("--onnx-model", default=None, help="optional pre-built model.onnx taking a float feature vector, copied into the bundle (otherwise auto-exported when --format onnx or --target gpu|both).")
    p_exp.add_argument("--operating-profile", default=None, help="operating profile recorded in stat_block (default: ledger best.profile for --from-ledger, otherwise balanced).")
    p_exp.add_argument("--feature-schema", default=None, help="frozen ordered feature_schema[] as a JSON array or @path/to/schema.json.")
    p_exp.add_argument("--text-preprocess", default=None, help="frozen text_preprocess contract as a JSON object or @path/to/preprocess.json.")
    p_exp.add_argument("--min-runner-version", default=None, help="minimum PEP 440 runner version required to load this bundle (e.g. 0.3.1).")
    p_exp.add_argument("--cycle-id", default=None, help="optional training cycle_id recorded in stat_block.")
    p_exp.add_argument("--model-backend", default=None, help="optional model_backend recorded in stat_block (default inferred from head/runtime).")
    p_exp.add_argument("--target-perf-range", default=None, help="optional target_perf_range JSON object or @path/to/perf.json recorded in stat_block.")
    p_exp.set_defaults(func=_cmd_export)

    p_bundle = sub.add_parser(
        "bundle",
        help="Verify, parity-check, score, gate, or serve a standalone bundle.",
        description=BUNDLE_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    actions = p_bundle.add_subparsers(
        dest="bundle_action",
        required=True,
        metavar="{verify,parity,score,gate,serve,service-template}",
    )
    for name, help_text in (
        ("verify", "Verify signatures, file digests, and static model checks."),
        ("parity", "Verify, then replay parity_fixtures.jsonl within --eps."),
        ("score", "Verify, then score feature rows; exit 0 accept, 1 reject, 2 gray, 3 verify error, 4 runtime error."),
        ("gate", "Script/CI gate over verified bundle scoring with distinct exit codes (0/1/2/3/4)."),
        ("serve", "Run the hc-artifactd local HTTP daemon with atomic reload/rollback and optional webhooks."),
    ):
        desc = GATE_DESCRIPTION if name == "gate" else (DAEMON_DESCRIPTION if name == "serve" else BUNDLE_DESCRIPTION)
        p = actions.add_parser(name, help=help_text, description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
        if name == "serve":
            add_daemon_arguments(p, bundle_positional=True)
            p.set_defaults(func=_cmd_bundle)
            continue
        if name == "gate":
            p.add_argument("bundle", nargs="?", default=None, help="bundle directory (or pass --bundle).")
            p.add_argument("--bundle", dest="bundle_opt", default=None, help="bundle directory.")
        else:
            p.add_argument("bundle", nargs="?", default=None, help="bundle directory (or pass --bundle).")
            p.add_argument("--bundle", dest="bundle_opt", default=None, help="bundle directory.")
        _add_trust_flags(p)
        if name in ("parity", "score", "gate"):
            p.add_argument("--require-provider", choices=["cpu", "gpu", "any"], default="cpu", help="consumer provider policy (default cpu; overrides manifest runtime_hint).")
            p.add_argument("--runtime", default=None, help="force one runtime: blas_linear, onnxruntime-cpu, or onnxruntime-gpu (still checked against consumer policy). Without --runtime, an onnx_classifier bundle runs on onnxruntime and fails (exit 2/4) instead of falling back to blas_linear when onnxruntime cannot run.")
            p.add_argument("--allowed-runtime", action="append", default=None, help="runtime allowed by consumer policy; repeatable.")
        if name == "parity":
            p.add_argument("--eps", type=float, default=2e-5, help="numeric tolerance for logits, scores, and margins (default 2e-5).")
        if name in ("score", "gate"):
            p.add_argument("--features", default=None, help="one feature vector as a JSON array.")
            p.add_argument("--input", default=None, help='JSON/JSONL file of {"features": [...]} rows, or "-" for stdin.')
            p.add_argument("--profile", default="balanced", help="operating profile: recall, balanced (default), or precision.")
            p.add_argument("--label", default=None, help="decide for one label only (default: accept if any label accepts, else gray if any is gray, else reject).")
            p.add_argument("--format", dest="decision_format", choices=["json", "md", "markdown", "jsonl"], default=None, help="decision output format: md (default), json, or jsonl (one decision per line).")
        if name == "gate":
            p.add_argument("--gray-exit-code", type=int, default=EXIT_GRAY, help="exit code for gray decisions (default 2).")
            p.add_argument("--fail-on-gray", action="store_true", help="treat gray decisions as gate failure (exit 1; overrides --gray-exit-code).")
        p.set_defaults(func=_cmd_bundle)
    p_svc = actions.add_parser(
        "service-template",
        help="Render a least-privilege OS service wrapper for hc-artifactd (systemd, launchd, windows).",
        description=SERVICE_TEMPLATE_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_svc.add_argument("--platform", required=True, choices=["systemd", "launchd", "windows"], help="target OS service manager.")
    p_svc.add_argument("--bundle", required=True, help="bundle directory path passed to hc-artifactd.")
    p_svc.add_argument("--keyring", default=None, help="pinned trust keyring JSON path (--pubkey-file alias).")
    p_svc.add_argument("--pubkey-file", default=None, help="pinned trust keyring JSON path.")
    p_svc.add_argument("--host", default="127.0.0.1", help="loopback bind host (default 127.0.0.1; non-loopback requires --allow-non-local).")
    p_svc.add_argument("--port", type=int, default=8765, help="TCP bind port in 1..65535 (default 8765).")
    p_svc.add_argument("--service-name", default="hc-artifactd", help="service or task name (default hc-artifactd).")
    p_svc.add_argument("--allow-non-local", action="store_true", help="explicitly allow binding to a non-loopback host.")
    p_svc.add_argument("--executable", default=None, help="hc-artifactd executable path (default: auto-resolved from current Python env or PATH, else hc-artifactd).")
    p_svc.add_argument("--env-file", default=None, help="optional systemd EnvironmentFile path for reload/webhook secrets.")
    p_svc.add_argument("--log-dir", default=None, help="optional launchd log directory path.")
    p_svc.add_argument("--output", default=None, help="optional file path to write the rendered template (and Windows .ps1 companion).")
    p_svc.set_defaults(func=_cmd_service_template)

