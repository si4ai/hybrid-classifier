"""CLI entry point for hybrid-classifier (hc / hybrid-classifier)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from hybrid_classifier import __version__
from hybrid_classifier.cli import output as cli_output
from hybrid_classifier.cli import telemetry as cli_telemetry
from hybrid_classifier.cli import usage as cli_usage
from hybrid_classifier.cli.usage import SelfDescribingParser, apply_guides, emit_error
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.models import Item
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.telemetry.bundles import (
    CorruptAuditLineError,
    RunEnvelope,
    atomic_write_text,
    canonical_config_hash,
    collate_inputs,
    default_env_id,
)
from hybrid_classifier.telemetry.violations import (
    ManifestHashMismatchError,
    StaleBaselineError,
    UnrecordedJudgeCallError,
    is_strict_protocol,
)


def _parse_jsonl_line(path: str | Path, line_number: int, line: str) -> Any:
    """parse one JSONL line, naming the file and 1-based line on a JSON syntax error."""
    try:
        return json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSONL in {path} at line {line_number}: {exc.msg} "
            f"(column {exc.colno}); each non-empty line must be one JSON object, "
            'for example {"id": "1", "text": "example text", "labels": ["a"]}'
        ) from exc


def _merge_row_metadata(
    row: Mapping[str, Any], *, include_top_level_signals: bool = True
) -> dict[str, Any]:
    """Build item metadata, optionally merging top-level 'signals' without clobbering explicit metadata."""
    raw_meta = row.get("metadata")
    meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    if include_top_level_signals:
        signals = row.get("signals")
        if isinstance(signals, Mapping):
            for sk, sv in signals.items():
                if sk not in meta:
                    meta[sk] = sv
    return meta


def _load_jsonl_items(
    path: str | Path, *, include_top_level_signals: bool = True
) -> tuple[list[Item], list[list[str]]]:
    items: list[Item] = []
    labels: list[list[str]] = _GoldLabels()
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = _parse_jsonl_line(path, idx, line)
        item_id = str(row.get("id", f"row-{idx}"))
        meta = _merge_row_metadata(row, include_top_level_signals=include_top_level_signals)
        if "text" in row:
            text = str(row["text"])
        elif "left" in row and "right" in row:
            text = f"{row['left']} || {row['right']}"
        elif "text_a" in row and "text_b" in row:
            text = f"{row['text_a']} || {row['text_b']}"
        else:
            raise KeyError("text")
        for key in ("left", "right", "text_a", "text_b", "pair"):
            if key in row and key not in meta:
                meta[key] = row[key]
        items.append(Item(id=item_id, text=text, metadata=meta))
        labels.append(_row_labels(row, path, idx))
        labels.from_label_key.append("labels" not in row and "label" in row)  # type: ignore[attr-defined]
    return items, labels


class _GoldLabels(list):
    """gold label rows plus, per row, whether the row used "label" instead of "labels"."""

    def __init__(self) -> None:
        super().__init__()
        self.from_label_key: list[bool] = []


def _normalize_label_key_gold(cfg: Any, classifier: str, gold: Sequence[Sequence[str]]) -> list[list[str]]:
    """binary tasks: a "label" string naming another class is a negative row.

    Binary gold is the positive label or an empty set. Rows written with a single
    "label" string often name the negative class (for example "core_runtime_bug"
    against positive "install_or_env_issue"); map those to []. Rows that used the
    "labels" list keep the strict unknown-label check.
    """
    flags = getattr(gold, "from_label_key", None)
    out = [list(row) for row in gold]
    if not flags:
        return out
    spec = cfg.classifiers.get(classifier)
    if spec is None or getattr(spec, "task", "binary") != "binary" or len(getattr(spec, "labels", ())) != 1:
        return out
    positive = str(spec.labels[0])
    for idx, (row, from_label) in enumerate(zip(out, flags)):
        if from_label and len(row) == 1 and row[0] != positive:
            out[idx] = []
    return out


def _row_labels(row: Mapping[str, Any], path: str | Path, line_number: int) -> list[str]:
    """gold labels of one JSONL row: "labels" (list), else "label" (string or list).

    A row with "label" but no "labels" used to load as unlabeled, so train fitted an
    all-negative head and eval reported support 0 with exit 0. Such rows now use
    "label". A row with neither key stays unlabeled, as before (predict/classify
    inputs carry no gold). A non-list "labels" or a non-string "label" fails loudly.
    """
    if "labels" in row:
        raw = row["labels"]
        if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
            raise ValueError(
                f"invalid labels in {path} at line {line_number}: 'labels' must be a list of label "
                f"strings (use [] for a negative row), got {type(raw).__name__}"
            )
        return [str(x) for x in raw]
    if "label" in row:
        raw = row["label"]
        if isinstance(raw, (list, tuple)):
            return [str(x) for x in raw]
        if isinstance(raw, str):
            return [raw]
        raise ValueError(
            f"invalid label in {path} at line {line_number}: 'label' must be a string or a list of "
            f"strings, got {type(raw).__name__}"
        )
    return []



def _load_jsonl_targets(path: str | Path, target: str) -> tuple[list[Item], list[float]]:
    from hybrid_classifier.estimators.handle import target_from_record

    items: list[Item] = []
    targets: list[float] = []
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = _parse_jsonl_line(path, idx, line)
        items.append(
            Item(
                id=str(row.get("id", f"row-{idx}")),
                text=str(row["text"]),
                metadata=_merge_row_metadata(row),
            )
        )
        targets.append(target_from_record(row, target, idx))
    return items, targets


def _strategy_for(catalog: ClassifierCatalog, name: str) -> Any:
    """task strategy for a named classifier; unknown names fall back to classifier."""
    from hybrid_classifier.tasks import default_registry

    registry = default_registry()
    try:
        task = catalog.task_of(name)
    except KeyError:
        task = "classifier"
    if not registry.has(task):
        task = "classifier"
    return registry.get(task)



def _escalation_log_target(args: argparse.Namespace, cfg: Any) -> Path | None:
    """escalation-log destination for hc predict, or None when logging is off.

    --escalation-log PATH writes there. --escalation-log with no PATH uses the first
    configured escalation_log miner path of the classifier (already resolved against
    the config directory). without the flag nothing is written.
    """
    requested = getattr(args, "escalation_log", None)
    if requested is None:
        return None
    if requested != "":
        return Path(requested)
    spec = cfg.classifiers.get(args.classifier)
    for miner in getattr(spec, "miners", ()) or ():
        if miner.type == "escalation_log" and miner.path:
            return Path(miner.path)
    emit_error(
        {
            "error": (
                "--escalation-log without a PATH needs a configured "
                "[[classifiers.<name>.miners]] entry of type escalation_log"
            )
        },
        cli_usage.CURRENT_ARGV,
    )
    raise _EscalationLogUnconfigured


class _EscalationLogUnconfigured(Exception):
    """internal signal: no escalation-log destination; a JSON error was printed."""


def _prediction_rows(
preds: Sequence[Any]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for p in preds:
        out.append(
            {
                "classifier": p.classifier,
                "item_id": p.item_id,
                "artifact_version": p.artifact_version,
                "scores": {k: round(v, 4) for k, v in p.scores.items()},
                "by_profile": {
                    pname: {
                        "preset": pdec.preset,
                        "accepted_labels": list(pdec.accepted_labels),
                        "decisions": pdec.decisions,
                        "gray_labels": list(pdec.gray_labels),
                        "escalated": pdec.escalated,
                    }
                    for pname, pdec in p.by_profile.items()
                },
            }
        )
        precheck = getattr(p, "precheck", None)
        if precheck is not None:
            out[-1]["precheck"] = precheck
    return out


def _reject_pair_flags_for_other_tasks(args: argparse.Namespace, cfg: Any) -> bool:
    """--left/--right describe a pair, so they are only valid for pairwise classifiers."""
    if getattr(args, "left", None) is None and getattr(args, "right", None) is None:
        return False
    spec = cfg.classifiers.get(args.classifier)
    if spec is None:
        return False
    from hybrid_classifier.tasks import default_registry

    registry = default_registry()
    task = spec.task if registry.has(spec.task) else "classifier"
    if registry.get(task).name == "pairwise":
        return False
    emit_error(
        {
            "error": (
                f"--left/--right are only supported for pairwise classifiers; "
                f"{args.classifier!r} is task {spec.task!r}"
            ),
            "task": spec.task,
            "valid_options": ["--text", "--input"],
        },
        cli_usage.CURRENT_ARGV,
    )
    return True


def _cmd_predict(args: argparse.Namespace) -> int:
    daemon_url = getattr(args, "daemon_url", None)
    if daemon_url:
        return _predict_via_daemon(args, daemon_url)
    overrides: dict[str, object] = {}
    if args.threshold_low is not None or args.threshold_high is not None:
        overrides = {
            "classifier": args.classifier,
            "profile": args.profile[0] if args.profile else None,
            "threshold_low": args.threshold_low,
            "threshold_high": args.threshold_high,
        }
    cfg = load_config(args.config, cli_overrides=overrides or None)
    if _reject_pair_flags_for_other_tasks(args, cfg):
        return 2
    catalog = ClassifierCatalog(cfg)

    if getattr(args, "left", None) is not None and getattr(args, "right", None) is not None:
        items = [
            Item(
                id="cli-1",
                text=f"{args.left} || {args.right}",
                metadata={"left": args.left, "right": args.right},
            )
        ]
    elif args.text is not None:
        items = [Item(id="cli-1", text=args.text)]
    elif args.input is not None:
        include_signals = catalog.artifact_includes_top_level_signals(args.classifier)
        items, _ = _load_jsonl_items(args.input, include_top_level_signals=include_signals)
    else:
        emit_error({"error": "predict requires --text, --left/--right, or --input"}, cli_usage.CURRENT_ARGV)
        return 2

    profiles = tuple(args.profile) if args.profile else None
    try:
        preds = catalog.predict(
            args.classifier,
            items,
            profiles=profiles,
            allow_judge=not args.no_judge,
        )
    except (ManifestHashMismatchError, UnrecordedJudgeCallError) as exc:
        emit_error({"error": str(exc), "code": exc.kind}, cli_usage.CURRENT_ARGV)
        return 2
    except (RuntimeError, ValueError, KeyError) as exc:
        if _strategy_for(catalog, args.classifier).cli_catches_predict_errors:
            emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
            return 2
        raise
    if preds:
        from hybrid_classifier.tasks import default_registry

        registry = default_registry()
        if registry.task_of_prediction(preds[0]).name != "classifier":
            # task-specific wire format: ranked order, margin and top-k (ranker),
            # coarse/fine stage details (cascade), anomaly score, binary score,
            # top-1 and margin (multiclass), estimator fields.
            out_task = [registry.task_of_prediction(p).prediction_to_dict(p) for p in preds]
            cli_output.emit(out_task, args)
            if is_strict_protocol() and catalog.violations.total() > 0:
                return 2
            return 0
    try:
        log_path = _escalation_log_target(args, cfg)
    except _EscalationLogUnconfigured:
        return 2
    if log_path is not None:
        from hybrid_classifier.miners.escalation_log import write_escalation_log

        written = write_escalation_log(log_path, preds, items)
        print(
            json.dumps({"escalation_log": str(log_path), "escalations_written": written}, sort_keys=True),
            file=sys.stderr,
        )
    out = _prediction_rows(preds)
    cli_output.emit(out, args)
    if is_strict_protocol() and catalog.violations.total() > 0:
        return 2
    return 0


def _predict_via_daemon(args: argparse.Namespace, daemon_url: str) -> int:
    from hybrid_classifier.daemon.client import DaemonClient, DaemonClientError

    if args.threshold_low is not None or args.threshold_high is not None:
        emit_error({"error": "--threshold-low/--threshold-high are not supported with --daemon-url"}, cli_usage.CURRENT_ARGV)
        return 2
    cfg = load_config(args.config)
    if _reject_pair_flags_for_other_tasks(args, cfg):
        return 2
    if getattr(args, "left", None) is not None and getattr(args, "right", None) is not None:
        items = [
            Item(
                id="cli-1",
                text=f"{args.left} || {args.right}",
                metadata={"left": args.left, "right": args.right},
            )
        ]
    elif args.text is not None:
        items = [Item(id="cli-1", text=args.text)]
    elif args.input is not None:
        include_signals = ClassifierCatalog(cfg).artifact_includes_top_level_signals(args.classifier)
        items, _ = _load_jsonl_items(args.input, include_top_level_signals=include_signals)
    else:
        emit_error({"error": "classify requires --text, --left/--right, or --input"}, cli_usage.CURRENT_ARGV)
        return 2
    profiles = tuple(args.profile) if args.profile else None
    client = DaemonClient(daemon_url)
    try:
        preds = client.predict(
            args.classifier,
            items,
            profiles=profiles,
            allow_judge=not args.no_judge,
        )
    except DaemonClientError as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 1
    if preds and isinstance(preds[0], dict):
        cli_output.emit(preds, args)
        return 0
    if preds:
        from hybrid_classifier.tasks import default_registry

        registry = default_registry()
        if registry.task_of_prediction(preds[0]).name != "classifier":
            out_task = [registry.task_of_prediction(p).prediction_to_dict(p) for p in preds]
            cli_output.emit(out_task, args)
            return 0
    cli_output.emit(_prediction_rows(preds), args)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from hybrid_classifier.daemon.server import build_server

    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    try:
        server = build_server(catalog, host=args.host, port=args.port)
    except OSError as exc:
        reason = exc.strerror or str(exc)
        emit_error(
            {"error": f"cannot bind hc serve to {args.host}:{args.port}: {reason}"},
            cli_usage.CURRENT_ARGV,
        )
        return 2
    except ManifestHashMismatchError as exc:
        emit_error(
            {
                "error": f"hc serve refused to start: artifact integrity check failed: {exc}",
                "code": exc.kind,
            },
            cli_usage.CURRENT_ARGV,
        )
        return 2
    server.service.start()
    host, port = server.server_address[:2]
    cli_output.emit(
        {
            "serving": True,
            "url": f"http://{host}:{port}",
            "warm": [info.name for info in catalog.list() if info.loaded],
        },
        args,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.service.stop()
        server.server_close()
    return 0


class _LoopBuildFailed(Exception):
    """internal signal: building the loop failed and a JSON error was already printed."""



def _cmd_mcp(args: argparse.Namespace) -> int:
    from hybrid_classifier.mcp.server import serve_stdio

    return serve_stdio()



def _add_predict_args(p: argparse.ArgumentParser, *, daemon: bool) -> None:
    p.add_argument("--config", required=True, help="Path to TOML config.")
    p.add_argument("--classifier", required=True, help="Named classifier.")
    p.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Profile name (repeatable, e.g. --profile recall --profile precision).",
    )
    p.add_argument("--text", default=None, help="Single inline text to classify.")
    p.add_argument("--left", default=None, help="Left text for a pairwise similarity check.")
    p.add_argument("--right", default=None, help="Right text for a pairwise similarity check.")
    p.add_argument("--input", default=None, help="Input JSONL path.")
    p.add_argument("--threshold-low", type=float, default=None, help="CLI override for low.")
    p.add_argument("--threshold-high", type=float, default=None, help="CLI override for high.")
    p.add_argument("--no-judge", action="store_true", help="Disable outbound judge calls.")
    p.add_argument(
        "--escalation-log",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Append gray-zone escalations and settled judge verdicts as JSONL for "
            "hc loop miners. Without PATH, uses the configured escalation_log miner path."
        ),
    )
    if daemon:
        p.add_argument(
            "--daemon-url",
            default=None,
            help="Optional warm daemon URL (e.g. http://127.0.0.1:8765); default runs in-process.",
        )



def build_parser() -> argparse.ArgumentParser:
    parser = SelfDescribingParser(
        prog="hc",
        description="Pre-LLM hybrid classifier with multi-classifier and multi-profile support.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"hc {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from hybrid_classifier.training.cli_train import register_train_subcommand

    register_train_subcommand(sub)

    p_cls = sub.add_parser(
        "classify",
        help="classify text or JSONL items (supports --daemon-url).",
    )
    _add_predict_args(p_cls, daemon=True)
    p_cls.set_defaults(func=_cmd_predict)

    p_pred = sub.add_parser(
        "predict",
        help="Classify text or JSONL items under one or more profiles in a single pass.",
    )
    _add_predict_args(p_pred, daemon=True)
    p_pred.set_defaults(func=_cmd_predict)

    p_serve = sub.add_parser(
        "serve",
        help="Run the optional local HTTP daemon that shares warm models across callers.",
    )
    p_serve.add_argument("--config", required=True, help="Path to TOML config.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default 8765; 0 = ephemeral).")
    p_serve.set_defaults(func=_cmd_serve, default_output_format=cli_output.JSON)

    from hybrid_classifier.bundles.cli import register_bundle_subcommands

    register_bundle_subcommands(sub)

    from hybrid_classifier.ledger.cli import register_ledger_subcommand

    register_ledger_subcommand(sub)

    from hybrid_classifier.recipes.cli import register_recipe_subcommand

    register_recipe_subcommand(sub)

    from hybrid_classifier.gate.cli import register_gate_subcommand

    register_gate_subcommand(sub)

    p_mcp = sub.add_parser(
        "mcp",
        help="Run the MCP stdio server (JSON-RPC 2.0) exposing hc tools to agents.",
    )
    p_mcp.set_defaults(func=_cmd_mcp)
    cli_output.add_format_flags_everywhere(parser)
    apply_guides(parser)

    return parser


@cli_telemetry.recorded
def main(argv: Sequence[str] | None = None) -> int:
    cli_usage.CURRENT_ARGV[:] = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    cli_telemetry.identify(parser, cli_usage.CURRENT_ARGV)
    args = parser.parse_args(argv)
    try:
        args.resolved_output_format = cli_output.resolve_output_format(args, cli_usage.CURRENT_ARGV)
    except cli_output.OutputFormatError as exc:
        emit_error({"error": str(exc), "kind": "usage"}, cli_usage.CURRENT_ARGV)
        return 2
    try:
        return int(args.func(args))
    except ImportError as exc:
        emit_error({"error": str(exc), "kind": "dependency"}, cli_usage.CURRENT_ARGV)
        return 2
    except ValueError as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    except KeyError as exc:
        message = str(exc.args[0]) if exc.args else str(exc)
        folded = message.casefold()
        if not (folded.startswith("unknown classifier") or folded.startswith("unknown profile")):
            raise
        emit_error({"error": message}, cli_usage.CURRENT_ARGV)
        return 2
    except FileNotFoundError as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    except json.JSONDecodeError as exc:
        emit_error({"error": f"invalid JSON input: {exc}", "kind": "input"}, cli_usage.CURRENT_ARGV)
        return 2
    except OverflowError as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    except RuntimeError as exc:
        folded = str(exc).casefold()
        if "must be fitted" not in folded and "has not been fitted" not in folded:
            raise
        classifier = cli_usage._argv_value(cli_usage.CURRENT_ARGV, "--classifier")
        subject = f"classifier {classifier!r}" if classifier else "this classifier"
        emit_error(
            {
                "error": f"no promoted artifact exists yet for {subject}",
                "kind": "no_promoted_artifact",
                "hint": "run hc train first, then retry this command",
            },
            cli_usage.CURRENT_ARGV,
        )
        return 2
    except SystemExit as exc:
        if isinstance(exc.code, str):
            emit_error({"error": exc.code, "kind": "usage"}, cli_usage.CURRENT_ARGV)
            return 2
        raise


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
