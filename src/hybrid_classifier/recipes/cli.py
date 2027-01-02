"""CLI subcommands for hc recipe (list, show, init, run)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hybrid_classifier.bundles.signing import TrustKeyring
from hybrid_classifier.recipes.engine import run_recipe
from hybrid_classifier.recipes.gpu_stack import GpuDependencyError
from hybrid_classifier.recipes.loader import init_recipe, list_recipes, load_recipe
from hybrid_classifier.recipes.schema import RecipeValidationError


def _is_json(args: argparse.Namespace) -> bool:
    if getattr(args, "resolved_output_format", None) == "json":
        return True
    if getattr(args, "output_json", False):
        return True
    return getattr(args, "output_format", None) == "json"


def _emit(payload: Any, args: argparse.Namespace, title: str) -> None:
    if _is_json(args):
        print(json.dumps(payload, sort_keys=True))
        return
    lines = [f"# {title}", ""]
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                lines.append(
                    f"- **{item.get('name')}** ({item.get('source')}, `{item.get('kind')}`): {item.get('description')}"
                )
            else:
                lines.append(f"- {item}")
    elif isinstance(payload, dict):
        for key in sorted(payload.keys()):
            val = payload[key]
            if isinstance(val, (dict, list)):
                lines.append(f"- {key}: `{json.dumps(val, sort_keys=True)}`")
            else:
                lines.append(f"- {key}: {val}")
    print("\n".join(lines))


def _cmd_list(args: argparse.Namespace) -> int:
    entries = list_recipes(recipes_dir=args.recipes_dir)
    _emit([e.to_dict() for e in entries], args, "hc recipe list")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    try:
        spec = load_recipe(args.recipe, recipes_dir=args.recipes_dir)
    except RecipeValidationError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    if not _is_json(args) and spec.source_path is not None and args.raw:
        print(spec.source_path.read_text(encoding="utf-8"))
        return 0
    _emit(spec.to_dict(), args, f"hc recipe show ({spec.name})")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    try:
        out = init_recipe(
            from_builtin=args.from_builtin,
            output_path=args.output,
            name=args.name,
            recipes_dir=args.recipes_dir,
            overwrite=args.overwrite,
        )
    except RecipeValidationError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    _emit({"created": str(out), "from": args.from_builtin}, args, "hc recipe init")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    sign_pem = Path(args.sign_key).read_bytes() if args.sign_key else None
    keyring = TrustKeyring.from_file(args.keyring) if args.keyring else None
    try:
        res = run_recipe(
            args.recipe,
            train_path=args.train,
            output_dir=args.out,
            recipes_dir=args.recipes_dir,
            classifier=args.classifier,
            cycle=args.cycle,
            version=args.version,
            teacher_oof_path=args.teacher_oof,
            prior_oof_path=args.prior_oof,
            gate_spec_path=args.gate_spec,
            locked_test_sha256=args.locked_test_sha256,
            signing_key_pem=sign_pem,
            key_id=args.key_id,
            keyring=keyring,
            license_spdx=args.license,
        )
    except (RecipeValidationError, GpuDependencyError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    _emit(res.to_dict(), args, f"hc recipe run ({res.recipe_name})")
    return 0


def register_recipe_subcommand(subparsers: Any) -> None:
    p_rec = subparsers.add_parser(
        "recipe",
        help="declarative TOML recipe catalog and runner (list, show, init, run).",
        description=(
            "Run or inspect declarative TOML recipes. Built-ins live in packaged builtins/ "
            "(cpu-fast, cpu-distill, gpu-stack, veto-recall-1). Unnamed 'hc recipe run' uses "
            "./recipe.toml if present, otherwise cpu-distill (with --teacher-oof) or cpu-fast. "
            "Named runs resolve: explicit .toml path -> --recipes-dir/<name>.toml -> ./recipes/<name>.toml -> built-in."
        ),
    )
    rec_sub = p_rec.add_subparsers(dest="recipe_action", required=True)

    p_list = rec_sub.add_parser("list", help="list built-in and local folder TOML recipes.")
    p_list.add_argument("--recipes-dir", default=None, help="optional folder containing pack .toml recipes")
    p_list.set_defaults(func=_cmd_list)

    p_show = rec_sub.add_parser("show", help="inspect a resolved recipe (built-in, folder name, or .toml path).")
    p_show.add_argument("recipe", help="recipe name or path to .toml file")
    p_show.add_argument("--recipes-dir", default=None, help="optional folder containing pack .toml recipes")
    p_show.add_argument("--raw", action="store_true", help="print raw TOML file text")
    p_show.set_defaults(func=_cmd_show)

    p_init = rec_sub.add_parser("init", help="scaffold a custom .toml recipe extending a built-in.")
    p_init.add_argument("--from", dest="from_builtin", required=True, help="built-in recipe name (e.g. cpu-distill)")
    p_init.add_argument("--output", "-o", default="recipe.toml", help="output .toml path (default: recipe.toml)")
    p_init.add_argument("--name", default=None, help="custom recipe name (defaults to output filename stem)")
    p_init.add_argument("--recipes-dir", default=None, help="optional folder containing pack .toml recipes")
    p_init.add_argument("--overwrite", action="store_true", help="overwrite existing output file")
    p_init.set_defaults(func=_cmd_init)

    p_run = rec_sub.add_parser("run", help="run a TOML recipe (default: ./recipe.toml or built-in cpu-fast/cpu-distill).")
    p_run.add_argument("recipe", nargs="?", default=None, help="optional recipe name or .toml path")
    p_run.add_argument("--recipes-dir", default=None, help="optional folder containing pack .toml recipes")
    p_run.add_argument("--train", default=None, help="path to training JSONL (not required for blend-onnx)")
    p_run.add_argument("--out", required=True, help="output directory for OOF, selection.json, and verified ONNX bundle")
    p_run.add_argument("--classifier", default=None, help="classifier identifier for bundle and selection.json")
    p_run.add_argument("--cycle", default="cycle1", help="cycle identifier recorded in selection.json")
    p_run.add_argument("--version", default="0.1.0", help="bundle version string (default: 0.1.0)")
    p_run.add_argument("--teacher-oof", default=None, help="teacher OOF probabilities JSON (auto-selects cpu-distill when unnamed)")
    p_run.add_argument("--prior-oof", default=None, help="optional prior champion OOF probabilities JSON for logit blending")
    p_run.add_argument("--gate-spec", default=None, help="optional external gate_spec.json overriding [gate]")
    p_run.add_argument("--locked-test-sha256", default=None, help="locked test SHA-256 hash only (never reads test)")
    p_run.add_argument("--sign-key", default=None, help="optional Ed25519 private key PEM path to sign exported bundle")
    p_run.add_argument("--key-id", default=None, help="key_id matching --sign-key")
    p_run.add_argument("--keyring", default=None, help="trust keyring JSON path to verify signed bundle")
    p_run.add_argument("--license", choices=("Apache-2.0", "MIT"), default=None, help="bundle SPDX license override")
    p_run.set_defaults(func=_cmd_run)
