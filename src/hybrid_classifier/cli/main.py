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


def _load_jsonl_items(path: str | Path) -> tuple[list[Item], list[list[str]]]:
    items: list[Item] = []
    labels: list[list[str]] = _GoldLabels()
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = _parse_jsonl_line(path, idx, line)
        item_id = str(row.get("id", f"row-{idx}"))
        meta = dict(row.get("metadata", {}))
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


def _cmd_validate_config(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except ValueError as exc:
        emit_error({"valid": False, "error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    payload = {
        "valid": True,
        "classifiers": sorted(cfg.classifiers.keys()),
        "max_workers": cfg.runtime.max_workers,
        "config_hash": canonical_config_hash(cfg.to_canonical_dict()),
    }
    cli_output.emit(payload, args)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    rows = [asdict(info) for info in catalog.list()]
    cli_output.emit(rows, args)
    return 0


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
                metadata=dict(row.get("metadata", {})),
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


def _journaled(args: argparse.Namespace, kind: str, inner: Any) -> int:
    """run a training command and journal its outcome for the hc serve dashboard."""
    from hybrid_classifier.dashboard.recorder import journal_run, state_dir_of

    state_dir = state_dir_of(args.config)
    if state_dir is None:
        return int(inner(args))
    with journal_run(state_dir, kind=kind, classifier=args.classifier) as journal:
        code = int(inner(args))
        if journal is not None:
            journal.status = "completed" if code == 0 else "failed"
            journal.update(exit_code=code, **_JOURNAL_DETAILS.pop(id(args), {}))
        return code


_JOURNAL_DETAILS: dict[int, dict[str, Any]] = {}


def _note_loop_journal(args: argparse.Namespace, result: Any) -> None:
    from hybrid_classifier.dashboard.recorder import summarize_loop_result

    try:
        _note_journal(args, **summarize_loop_result(result.to_dict()))
    except Exception:
        pass


def _note_journal(args: argparse.Namespace, **details: Any) -> None:
    _JOURNAL_DETAILS[id(args)] = {**_JOURNAL_DETAILS.get(id(args), {}), **details}


def _record_learning(state_dir: Any, classifier: str, **point: Any) -> None:
    """append a dashboard learning-curve point; never fails the command."""
    try:
        from hybrid_classifier.dashboard.learning import record_run_learning_point

        record_run_learning_point(state_dir, classifier, **point)
    except Exception:
        pass


def _profile_metric(eval_block: Any, profile: str | None, key: str) -> float | None:
    """read one metric for a profile from an eval block, or None when absent."""
    if not isinstance(eval_block, dict):
        return None
    by_profile = eval_block.get("by_profile")
    if isinstance(by_profile, dict) and by_profile:
        row = by_profile.get(profile) if profile else None
        if not isinstance(row, dict):
            row = by_profile.get("balanced") if isinstance(by_profile.get("balanced"), dict) else None
        if not isinstance(row, dict):
            row = next((r for r in by_profile.values() if isinstance(r, dict)), None)
        if isinstance(row, dict) and isinstance(row.get(key), (int, float)):
            return float(row[key])
        return None
    value = eval_block.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _cmd_train(args: argparse.Namespace) -> int:
    return _journaled(args, "train", _cmd_train_inner)


def _cmd_train_inner(args: argparse.Namespace) -> int:
    from hybrid_classifier.dashboard.recorder import report_progress

    report_progress(stage="load", progress_pct=5, stage_detail="loading config and training rows")
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    strategy = _strategy_for(catalog, args.classifier)
    if strategy.uses_numeric_target():
        target = cfg.classifiers[args.classifier].target
        try:
            items, targets = _load_jsonl_targets(args.input, target)
            report_progress(stage="train", progress_pct=30, stage_detail=f"fitting on {len(items)} rows")
            version = catalog.train_estimator(args.classifier, items, targets)
        except (ValueError, KeyError) as exc:
            emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
            return 2
        _note_journal(args, candidate_version=version, train_items=len(items), task=strategy.name)
        _record_learning(
            cfg.runtime.state_dir,
            args.classifier,
            source="train",
            n_samples=len(items),
        )
        cli_output.emit(
            {
                "task": strategy.name,
                "classifier": args.classifier,
                "version": version,
                "train_items": len(items),
            },
            args,
        )
        return 0
    items, gold = _load_jsonl_items(args.input)
    gold = _normalize_label_key_gold(cfg, args.classifier, gold)
    report_progress(stage="train", progress_pct=25, stage_detail=f"fitting on {len(items)} rows")
    version = catalog.train(
        args.classifier,
        items,
        gold,
        calibrate_bands=bool(args.calibrate_bands),
    )
    report_progress(stage="publish", progress_pct=95, stage_detail=f"published {version}")
    _note_journal(args, candidate_version=version, train_items=len(items))
    _record_learning(
        cfg.runtime.state_dir,
        args.classifier,
        source="train",
        n_samples=len(items),
        train_f1=_train_micro_f1(catalog, args.classifier, items, gold),
    )
    cli_output.emit(
        {
            "classifier": args.classifier,
            "version": version,
            "train_items": len(items),
        },
        args,
    )
    return 0


def _train_micro_f1(
    catalog: Any,
    classifier: str,
    items: Sequence[Item],
    gold: Sequence[Sequence[str]],
) -> float | None:
    """training-set micro f1 of the just-trained artifact on the default profile, or none."""
    try:
        default_profile = catalog.load(classifier).config.default_profile
        preds = catalog.predict(classifier, items, profiles=(default_profile,), allow_judge=False)
        tp = fp = fn = 0
        for pred, labels in zip(preds, gold):
            decision = pred.by_profile.get(default_profile)
            if decision is None:
                return None
            accepted = set(decision.accepted_labels)
            gold_set = set(labels)
            tp += len(accepted & gold_set)
            fp += len(accepted - gold_set)
            fn += len(gold_set - accepted)
        denom = 2 * tp + fp + fn
        return round(2 * tp / denom, 4) if denom else None
    except Exception:
        return None


def _record_loop_learning(cfg: Any, classifier: str, result: Any) -> None:
    """append one loop-round point: train size, held-out f1, and gray-zone rate."""
    try:
        data = result.to_dict()
    except Exception:
        return
    if not isinstance(data, dict):
        return
    split = data.get("split") if isinstance(data.get("split"), dict) else {}
    train_items = split.get("train_items")
    profile = None
    try:
        profile = cfg.classifiers[classifier].default_profile
    except Exception:
        profile = None
    candidate = data.get("candidate_eval")
    _record_learning(
        cfg.runtime.state_dir,
        classifier,
        source="loop",
        n_samples=int(train_items) if isinstance(train_items, int) else None,
        val_f1=_profile_metric(candidate, profile, "micro_f1"),
        gray_zone_rate=_profile_metric(candidate, profile, "gray_zone_rate"),
    )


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
        items, _ = _load_jsonl_items(args.input)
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
    if _reject_pair_flags_for_other_tasks(args, load_config(args.config)):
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
        items, _ = _load_jsonl_items(args.input)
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


def _attach_cli_miners(
    catalog: ClassifierCatalog, args: argparse.Namespace, options: dict[str, Any]
) -> None:
    """add CLI --miner-log escalation miners to the loop options for every task type."""
    miner_logs = getattr(args, "miner_log", None) or []
    if not miner_logs:
        return
    from hybrid_classifier.miners import EscalationLogMiner, require_miner_source

    # CLI --miner-log paths stay relative to the working directory.
    require_miner_source(EscalationLogMiner.name, miner_logs)
    if _strategy_for(catalog, args.classifier).uses_numeric_target():
        # estimator rows are labeled by a numeric target, not by escalation or verdict.
        miner = EscalationLogMiner(
            miner_logs,
            classifier=args.classifier,
            only_escalated=False,
            require_verdict=False,
        )
    else:
        miner = EscalationLogMiner(miner_logs, classifier=args.classifier, require_verdict=True)
    options["miners"] = [miner]


def _build_loop_or_report(build_loop: Any, catalog: ClassifierCatalog, args: argparse.Namespace) -> Any:
    """build the task loop; unsupported tasks report a JSON error on stderr and exit 2."""

    options: dict[str, Any] = {}
    if getattr(args, "loop_command", None) == "run" and not _strategy_for(
        catalog, args.classifier
    ).uses_numeric_target():
        from hybrid_classifier.loop.train import make_trainer

        options = {
            "trainer": make_trainer(args.trainer),
            "heldout_fraction": args.heldout_fraction,
            "seed": args.seed,
        }
        task_name = _strategy_for(catalog, args.classifier).name
        if task_name in ("classifier", "binary"):
            options["val_fraction"] = float(getattr(args, "val_fraction", 0.0) or 0.0)
            if getattr(args, "calibration", None) is not None:
                options["calibration_method"] = args.calibration
            options["top_misses"] = int(getattr(args, "top_misses", 0) or 0)
    elif getattr(args, "loop_command", None) == "run":
        options = {"heldout_fraction": args.heldout_fraction, "seed": args.seed}
    try:
        _attach_cli_miners(catalog, args, options)
        return build_loop(catalog, args.classifier, **options)
    except ValueError as exc:
        try:
            task = catalog.task_of(args.classifier)
        except KeyError:
            task = None
        emit_error({"error": str(exc), "task": task}, cli_usage.CURRENT_ARGV)
        raise _LoopBuildFailed from exc


def _cmd_loop_run(args: argparse.Namespace) -> int:
    return _journaled(args, "loop", _cmd_loop_run_inner)


def _cmd_loop_run_inner(args: argparse.Namespace) -> int:
    from hybrid_classifier.loop.curate import load_rows_jsonl

    from hybrid_classifier.actions.protocol import LoopLifecycleEvent
    from hybrid_classifier.actions.webhook import build_webhook_adapter_from_args

    try:
        webhook_adapter = build_webhook_adapter_from_args(args)
        cfg = load_config(args.config)
    except ValueError as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    from hybrid_classifier.dashboard.recorder import report_progress

    report_progress(stage="load", progress_pct=5, stage_detail="loading config and loop rows")
    catalog = ClassifierCatalog(cfg)
    rows = load_rows_jsonl(args.input)
    heldout = load_rows_jsonl(args.heldout) if args.heldout else None
    val_rows = load_rows_jsonl(args.val) if getattr(args, "val", None) else None
    from hybrid_classifier.loop.pipeline import build_loop

    try:
        loop = _build_loop_or_report(build_loop, catalog, args)
    except _LoopBuildFailed:
        return 2
    if _strategy_for(catalog, args.classifier).uses_numeric_target():
        est_loop = loop
        try:
            est_result = est_loop.run(rows, heldout)
        except (ValueError, StaleBaselineError, ManifestHashMismatchError) as exc:
            emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
            return 2
        _note_loop_journal(args, est_result)
        _record_loop_learning(cfg, args.classifier, est_result)
        est_dict = est_result.to_dict()
        if webhook_adapter is not None:
            promoted = str(est_dict.get("decision", "")).lower() == "promote"
            ev = LoopLifecycleEvent(
                event_type="candidate_ready" if promoted else "wave_finished",
                classifier=str(args.classifier),
                artifact_path=str(est_dict.get("candidate_version", "") or ""),
                metrics={"decision": est_dict.get("decision")},
            )
            est_dict["webhook_receipt"] = webhook_adapter.dispatch(ev).to_dict()
        cli_output.emit(est_dict, args)
        return 0
    pipeline = loop
    try:
        if val_rows is not None:
            result = pipeline.run(rows, heldout, val_rows)
        else:
            result = pipeline.run(rows, heldout)
    except (ValueError, StaleBaselineError, ManifestHashMismatchError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    _note_loop_journal(args, result)
    _record_loop_learning(cfg, args.classifier, result)
    res_dict = result.to_dict()
    if webhook_adapter is not None:
        decision_val = str(res_dict.get("decision", "")).lower()
        promoted = decision_val in ("promote", "promoted", "candidate_ready")
        eval_block = res_dict.get("evaluation") or {}
        cls_cfg = cfg.classifiers[args.classifier]
        test_f1 = _profile_metric(eval_block, cls_cfg.default_profile, "micro_f1")
        ev = LoopLifecycleEvent(
            event_type="candidate_ready" if promoted else "wave_finished",
            classifier=str(args.classifier),
            test_micro_f1=test_f1,
            split_hash=str(res_dict.get("split_hash", "") or ""),
            artifact_path=str(res_dict.get("candidate_version", "") or ""),
            metrics={"decision": res_dict.get("decision")},
        )
        res_dict["webhook_receipt"] = webhook_adapter.dispatch(ev).to_dict()
    cli_output.emit(res_dict, args)
    if is_strict_protocol() and result.protocol_violations:
        return 2
    return 0


def _cmd_loop_rollback(args: argparse.Namespace) -> int:

    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    from hybrid_classifier.loop.pipeline import build_loop

    try:
        pipeline: Any = _build_loop_or_report(build_loop, catalog, args)
    except _LoopBuildFailed:
        return 2
    try:
        target = pipeline.rollback(args.to_version)
    except (RuntimeError, ValueError, FileNotFoundError, ManifestHashMismatchError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    cli_output.emit(
        {"classifier": args.classifier, "current_version": target, "decision": "rollback"},
        args,
    )
    return 0


def _cmd_budget_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    ledger = catalog.budget_ledger(args.classifier)
    if args.expire:
        ledger.expire_leases()
    bsum = ledger.summary()
    spec = cfg.classifiers[args.classifier]
    envelope = RunEnvelope(
        env_id=cfg.runtime.env_id or default_env_id(),
        config_hash=canonical_config_hash(cfg.to_canonical_dict()),
        judge_model_id=spec.judge.model or spec.judge.adapter,
        pricing_table_version=spec.judge.pricing_table_version,
    )
    payload = bsum.to_dict()
    payload["envelope"] = envelope.to_dict()
    cli_output.emit(payload, args)
    if is_strict_protocol() and (bsum.protocol_violations or not bsum.cap_check_ok):
        return 2
    return 0


def _parse_kv_hashes(entries: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in entries:
        if "=" not in raw:
            raise ValueError(f"hash spec must be PATH=SHA256, got {raw!r}")
        path_part, hash_part = raw.rsplit("=", 1)
        path_part = path_part.strip()
        hash_part = hash_part.strip()
        if not path_part or not hash_part:
            raise ValueError(f"hash spec must be PATH=SHA256, got {raw!r}")
        out[path_part] = hash_part
    return out


def _cmd_wave_verify(args: argparse.Namespace) -> int:
    from hybrid_classifier.loop.wave_verify import HashMismatchError, run_wave_verify

    try:
        split_hashes: dict[str, str] = {}
        baseline_hashes: dict[str, str] = {}
        if args.hashes_file:
            raw_hf = json.loads(Path(args.hashes_file).read_text(encoding="utf-8"))
            if not isinstance(raw_hf, dict):
                raise ValueError("--hashes-file must contain a JSON object")
            for k, v in (raw_hf.get("splits") or {}).items():
                split_hashes[str(k)] = str(v)
            for k, v in (raw_hf.get("baselines") or {}).items():
                baseline_hashes[str(k)] = str(v)
        split_hashes.update(_parse_kv_hashes(args.split_hash))
        baseline_hashes.update(_parse_kv_hashes(args.baseline_hash))

        loop_update: dict[str, Any] | None = None
        if args.update_json:
            raw_upd = args.update_json.strip()
            if raw_upd.startswith("@"):
                raw_upd = Path(raw_upd[1:]).read_text(encoding="utf-8")
            parsed_upd = json.loads(raw_upd)
            if not isinstance(parsed_upd, dict):
                raise ValueError("--update-json must decode to a JSON object")
            loop_update = parsed_upd

        summary = run_wave_verify(
            loop_key=args.loop,
            ledger_path=args.ledger,
            ledger_md_path=args.ledger_md,
            split_hashes=split_hashes,
            baseline_hashes=baseline_hashes,
            collate_paths=args.collate_input,
            loop_update=loop_update,
            note=args.note,
            strict_protocol=not bool(args.allow_protocol_violations),
        )
    except HashMismatchError as exc:
        emit_error(exc.to_error_dict(), cli_usage.CURRENT_ARGV)
        return 2
    except (ValueError, KeyError, FileNotFoundError, CorruptAuditLineError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2

    cli_output.emit(summary, args)
    return 0


def _cmd_collate_wave(args: argparse.Namespace) -> int:
    """run the two-loop collate barrier for one wave manifest."""

    from hybrid_classifier.loop.collate_barrier import CollateBarrier, CollateBarrierConfig
    from hybrid_classifier.loop.drift_gates import DriftGateConfig, SliceGateSpec

    try:
        slice_gates = tuple(SliceGateSpec.parse(text) for text in (args.slice_gate or []))
        drift = DriftGateConfig(
            min_holdout_metric=args.min_holdout_metric,
            max_step_delta=args.max_step_delta,
            slice_gates=slice_gates,
        )
        config = CollateBarrierConfig(
            strict_quorum=args.strict_quorum,
            shadow_only=args.shadow_only,
            require_reload_zero=args.require_reload_zero,
            calibration_method=args.calibration_method,
            drift=drift,
        )
        history = None
        if args.history:
            history = [float(x) for x in args.history.split(",") if x.strip()]
        baseline = None
        if args.baseline_slices:
            baseline = json.loads(Path(args.baseline_slices).read_text(encoding="utf-8"))
        summary = CollateBarrier(config).run(
            args.wave_manifest,
            history=history,
            baseline_slice_metrics=baseline,
            reload_scores_path=args.reload_scores,
        )
    except (OSError, ValueError, KeyError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    payload = summary.to_dict()
    if args.json_out:
        atomic_write_text(args.json_out, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    cli_output.emit(payload, args)
    return 0 if summary.verdict in ("promote", "shadow_only") else 1


def _cmd_collate(args: argparse.Namespace) -> int:
    if getattr(args, "wave_manifest", None):
        return _cmd_collate_wave(args)
    if not args.input:
        emit_error(
            {"error": "hc collate needs --input PATH or --wave-manifest PATH"},
            cli_usage.CURRENT_ARGV,
        )
        return 2
    try:
        merged = collate_inputs(args.input)
    except (CorruptAuditLineError, FileNotFoundError) as exc:
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    fmt = getattr(args, "resolved_output_format", cli_output.MD)
    markdown: str | None = None
    if fmt != cli_output.JSON:
        from hybrid_classifier.search.complementarity import format_collate_markdown

        markdown = format_collate_markdown(merged)
    if args.output:
        atomic_write_text(args.output, cli_output.render(merged, args, markdown=markdown))
        cli_output.emit(
            {
                "output": args.output,
                "format": "markdown" if fmt != cli_output.JSON else "json",
                "bundle_count": merged["bundle_count"],
                "record_count": merged["record_count"],
                "environments": merged["environments"],
            },
            args,
        )
    else:
        cli_output.emit(merged, args, markdown=markdown)
    if is_strict_protocol() and merged["protocol_violations"]:
        return 2
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    profiles = tuple(args.profile) if args.profile else None
    if _strategy_for(catalog, args.classifier).uses_numeric_target():
        target = cfg.classifiers[args.classifier].target
        try:
            items, targets = _load_jsonl_targets(args.input, target)
            est_metrics = catalog.evaluate_estimator(
                args.classifier, items, targets, profiles=profiles
            )
        except (ManifestHashMismatchError,) as exc:
            emit_error({"error": str(exc), "code": exc.kind}, cli_usage.CURRENT_ARGV)
            return 2
        except (RuntimeError, ValueError, KeyError) as exc:
            emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
            return 2
        cli_output.emit({pname: m.to_dict() for pname, m in est_metrics.items()}, args)
        return 0
    items, gold = _load_jsonl_items(args.input)
    gold = _normalize_label_key_gold(cfg, args.classifier, gold)
    metrics = catalog.evaluate(args.classifier, items, gold, profiles=profiles)
    payload: dict[str, Any] = {pname: asdict(m) for pname, m in metrics.items()}
    spec = cfg.classifiers[args.classifier]
    active = profiles or tuple(spec.active_profiles) or (spec.default_profile,)
    if spec.precheck.enabled:
        from hybrid_classifier.precheck.engine import (
            combined_precheck_metrics,
            summarize_precheck,
        )

        shadow_preds = catalog.predict(
            args.classifier, items, profiles=active, allow_judge=False
        )
        summary = summarize_precheck(shadow_preds)
        if summary is not None:
            payload["precheck"] = summary
            payload["combined"] = combined_precheck_metrics(shadow_preds, gold, active)
    top_misses = int(getattr(args, "top_misses", 0) or 0)
    slice_by = getattr(args, "slice_by", None)
    preds = None
    spec = cfg.classifiers[args.classifier]
    active = profiles or (spec.default_profile,)
    if top_misses > 0 or slice_by:
        preds = catalog.predict(args.classifier, items, profiles=active, allow_judge=False)

    if top_misses > 0 and preds is not None:
        from hybrid_classifier.loop.error_analysis import collect_top_misses

        ea_by_profile: dict[str, Any] = {}
        for pname in active:
            ea = collect_top_misses(
                items,
                preds,
                gold,
                profile_name=pname,
                operating_profile=spec.profiles.get(pname),
                split="eval",
                top_k=top_misses,
                include_text=bool(spec.features.include_text),
            )
            ea_by_profile[pname] = ea.to_dict()
        payload["error_analysis"] = ea_by_profile

    markdown: str | None = None
    if slice_by and preds is not None:
        from hybrid_classifier.loop.slicing import (
            check_slice_field,
            compute_slice_breakdown,
            format_eval_markdown,
            load_slice_baseline,
        )

        baseline_path = getattr(args, "baseline", None)
        regression_margin = float(getattr(args, "regression_margin", 0.0) or 0.0)
        check_slice_field(items, str(slice_by))
        sb_objs = {}
        sb_dicts: dict[str, Any] = {}
        for pname in active:
            base_map = (
                load_slice_baseline(baseline_path, profile=pname)
                if baseline_path
                else None
            )
            sb = compute_slice_breakdown(
                classifier=args.classifier,
                profile=pname,
                labels=spec.labels,
                items=items,
                predictions=preds,
                gold_labels=gold,
                slice_by=str(slice_by),
                baseline_by_slice=base_map,
                regression_margin=regression_margin,
            )
            sb_objs[pname] = sb
            sb_dicts[pname] = sb.to_dict()
        payload["slice_breakdown"] = sb_dicts
        markdown = format_eval_markdown(payload, sb_objs)

    cli_output.emit(payload, args, markdown=markdown)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from hybrid_classifier.mcp.server import serve_stdio

    return serve_stdio()


def _cmd_monitor(args: argparse.Namespace) -> int:
    monitor = SystemResourceMonitor(probe_gpu=not args.no_gpu)
    snap = monitor.snapshot(stage=args.stage, classifier=args.classifier)
    cli_output.emit(asdict(snap), args)
    return 0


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

    p_val = sub.add_parser("validate-config", help="Validate a TOML configuration file.")
    p_val.add_argument("--config", required=True, help="Path to TOML config.")
    p_val.set_defaults(func=_cmd_validate_config)

    p_list = sub.add_parser("list", help="List configured classifiers and artifact versions.")
    p_list.add_argument("--config", required=True, help="Path to TOML config.")
    p_list.set_defaults(func=_cmd_list)

    p_train = sub.add_parser("train", help="Train and promote an artifact for one classifier.")
    p_train.add_argument("--config", required=True, help="Path to TOML config.")
    p_train.add_argument("--classifier", required=True, help="Named classifier.")
    p_train.add_argument("--input", required=True, help="Training JSONL path.")
    p_train.add_argument(
        "--calibrate-bands",
        action="store_true",
        help="Tune threshold bands on training scores for each profile.",
    )
    p_train.set_defaults(func=_cmd_train)

    p_cls = sub.add_parser(
        "classify",
        help="Classify text or JSONL items (alias of predict; supports --daemon-url).",
    )
    _add_predict_args(p_cls, daemon=True)
    p_cls.set_defaults(func=_cmd_predict)

    p_pred = sub.add_parser(
        "predict",
        help="Classify text or JSONL items under one or more profiles in a single pass.",
    )
    _add_predict_args(p_pred, daemon=True)
    p_pred.set_defaults(func=_cmd_predict)

    p_eval = sub.add_parser("eval", help="Evaluate a classifier across one or more profiles.")
    p_eval.add_argument("--config", required=True, help="Path to TOML config.")
    p_eval.add_argument("--classifier", required=True, help="Named classifier.")
    p_eval.add_argument("--input", required=True, help="Evaluation JSONL path.")
    p_eval.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Profile name (repeatable).",
    )
    p_eval.add_argument(
        "--top-misses",
        type=int,
        default=0,
        help="optional top-k worst false positives and false negatives to dump per profile (default 0).",
    )
    p_eval.add_argument(
        "--slice-by",
        default=None,
        help="optional item metadata field (e.g. source) for per-slice evaluation breakdown.",
    )
    p_eval.add_argument(
        "--baseline",
        default=None,
        help="optional JSON file of baseline per-slice micro_f1 values for regression flagging.",
    )
    p_eval.add_argument(
        "--regression-margin",
        type=float,
        default=0.0,
        help="minimum drop below baseline micro_f1 to flag a slice regression (default 0.0).",
    )
    p_eval.set_defaults(func=_cmd_eval)

    p_mon = sub.add_parser("monitor", help="Print a system resource snapshot and bottleneck.")
    p_mon.add_argument("--stage", default="cli", help="Stage label.")
    p_mon.add_argument("--classifier", default=None, help="Optional classifier name.")
    p_mon.add_argument("--no-gpu", action="store_true", help="Skip GPU probe.")
    p_mon.set_defaults(func=_cmd_monitor)

    p_serve = sub.add_parser(
        "serve",
        help="Run the optional local HTTP daemon that shares warm models across callers.",
    )
    p_serve.add_argument("--config", required=True, help="Path to TOML config.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port (default 8765; 0 = ephemeral).")
    p_serve.set_defaults(func=_cmd_serve, default_output_format=cli_output.JSON)

    p_loop = sub.add_parser("loop", help="Self-improvement loop commands.")
    loop_sub = p_loop.add_subparsers(dest="loop_command", required=True)
    p_run = loop_sub.add_parser(
        "run", help="Run the five stages: curate, train, calibrate, evaluate, promote."
    )
    p_run.add_argument("--config", required=True, help="Path to TOML config.")
    p_run.add_argument("--classifier", required=True, help="Named classifier.")
    p_run.add_argument("--input", required=True, help="Labeled JSONL (train pool, or all rows).")
    from hybrid_classifier.calibration import CALIBRATION_METHODS

    p_run.add_argument(
        "--val",
        default=None,
        help="optional explicit validation JSONL for calibration and band tuning (keeps --heldout untouched as final test gate).",
    )
    p_run.add_argument(
        "--val-fraction",
        type=float,
        default=0.0,
        help="optional deterministic stratified validation fraction carved from train when --val is not supplied (default 0.0).",
    )
    p_run.add_argument(
        "--heldout", default=None, help="Optional explicit held-out/test JSONL (must be disjoint)."
    )
    p_run.add_argument(
        "--calibration",
        default=None,
        choices=list(CALIBRATION_METHODS),
        help=(
            "probability calibration fitted on val (never train or test): "
            "none, temperature, platt, or isotonic."
        ),
    )
    p_run.add_argument(
        "--top-misses",
        type=int,
        default=0,
        help="optional top-k worst false positives and false negatives to dump on held-out/test (default 0).",
    )
    p_run.add_argument(
        "--trainer",
        default="linear_logistic",
        choices=["linear_logistic", "prototype"],
        help="Trainer strategy (default linear_logistic).",
    )
    p_run.add_argument(
        "--heldout-fraction", type=float, default=0.25, help="Held-out fraction for group split."
    )
    p_run.add_argument("--seed", type=int, default=0, help="Deterministic split seed.")
    p_run.add_argument(
        "--miner-log",
        action="append",
        default=[],
        help="Optional escalation JSONL log path to mine judge-verified rows into stage 1 (repeatable).",
    )
    from hybrid_classifier.actions.webhook import add_webhook_cli_args

    add_webhook_cli_args(p_run)
    p_run.set_defaults(func=_cmd_loop_run)

    p_rb = loop_sub.add_parser("rollback", help="Roll back to the previously promoted version.")
    p_rb.add_argument("--config", required=True, help="Path to TOML config.")
    p_rb.add_argument("--classifier", required=True, help="Named classifier.")
    p_rb.add_argument(
        "--to-version",
        default=None,
        help="Explicit previously promoted version to roll back to (gate-rejected versions are refused).",
    )
    p_rb.set_defaults(func=_cmd_loop_rollback)

    from hybrid_classifier.loop.derivatives_cli import register_derivatives_subcommands

    register_derivatives_subcommands(loop_sub)

    p_budget = sub.add_parser("budget", help="Judge budget ledger inspection commands.")
    budget_sub = p_budget.add_subparsers(dest="budget_command", required=True)
    p_bstat = budget_sub.add_parser("status", help="Show judge budget ledger totals and protocol checks.")
    p_bstat.add_argument("--config", required=True, help="Path to TOML config.")
    p_bstat.add_argument("--classifier", required=True, help="Named classifier.")
    p_bstat.add_argument(
        "--expire",
        action="store_true",
        help="Run opportunistic lease expiry before reporting status.",
    )
    p_bstat.set_defaults(func=_cmd_budget_status)

    p_col = sub.add_parser(
        "collate",
        help="Merge multi-environment run bundles and audit JSONL files (fails loudly on torn lines).",
        description=(
            "Merge multi-environment run bundles and audit JSONL files (fails loudly on torn "
            "lines). Copies of one bundle (same env_id and run_id, ignoring surrounding "
            "whitespace in run_id) count once. A bundle whose run_id is missing, null, empty, "
            "or whitespace-only is runless and is matched by a fingerprint of its canonical "
            "content, so copies count once; two separately written runless bundles with "
            "identical content also count once. Give each distinct run a run_id when "
            "identical results from separate runs must be counted separately."
        ),
    )
    p_col.add_argument(
        "--input",
        action="append",
        required=False,
        default=None,
        help="Input JSONL file, bundle JSON file, or directory (repeatable). Required unless --wave-manifest is given.",
    )
    p_col.add_argument(
        "--wave-manifest",
        default=None,
        help="two-loop wave manifest path; runs the collate barrier (quorum, quarantine, frozen-validation recalibration, drift gates).",
    )
    p_col.add_argument(
        "--shadow-only",
        action="store_true",
        help="record the wave verdict as shadow_only; never promotes.",
    )
    p_col.add_argument(
        "--strict-quorum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fail when any expected shard is missing (default true; --no-strict-quorum allows quorum_min_shards). The lineage check covers admitted shards only.",
    )
    p_col.add_argument(
        "--require-reload-zero",
        action="store_true",
        help="require reloaded scores to match recorded frozen-validation scores (reload_diff within tolerance, default 0.0).",
    )
    p_col.add_argument(
        "--reload-scores",
        default=None,
        help="reloaded scores JSONL for --require-reload-zero (default reload_scores.jsonl beside the wave manifest).",
    )
    p_col.add_argument(
        "--json-out",
        default=None,
        help="write the collate barrier summary JSON to this path (atomic write).",
    )
    p_col.add_argument(
        "--slice-gate",
        action="append",
        default=[],
        help="named slice gate NAME:METRIC:MIN_DELTA versus baseline slices (repeatable), for example gold:micro_f1:0.0.",
    )
    p_col.add_argument(
        "--baseline-slices",
        default=None,
        help="JSON file of baseline slice metrics {slice: {metric: value}} for --slice-gate.",
    )
    p_col.add_argument(
        "--calibration-method",
        choices=["none", "temperature", "platt"],
        default="temperature",
        help="probability recalibration fitted on the frozen validation split only (default temperature).",
    )
    p_col.add_argument(
        "--min-holdout-metric",
        type=float,
        default=None,
        help="frozen holdout floor for micro_f1 on the frozen test split.",
    )
    p_col.add_argument(
        "--max-step-delta",
        type=float,
        default=None,
        help="reject a single-step jump larger than this in --history.",
    )
    p_col.add_argument(
        "--history",
        default=None,
        help="comma-separated recent metric or threshold history for step and flip-flop checks.",
    )
    p_col.add_argument("--output", default=None, help="Optional output path (atomic write).")
    p_col.add_argument(
        "--format",
        default=argparse.SUPPRESS,
        choices=["json", "markdown", "md"],
        help="output format (default md; md and markdown render leaderboard, complementarity, and top misses; json is compact one-line JSON).",
    )
    p_col.set_defaults(func=_cmd_collate)

    p_wv = sub.add_parser(
        "wave-verify",
        help="Verify locked split/baseline hashes, collate bundles, and atomically update one ledger key.",
    )
    p_wv.add_argument(
        "--loop",
        required=True,
        help="Single loop key inside ledger.json['loops'] to update atomically.",
    )
    p_wv.add_argument(
        "--ledger",
        required=True,
        help="Path to ledger.json (updated via lock + temp-file + atomic rename).",
    )
    p_wv.add_argument(
        "--ledger-md",
        default=None,
        help="Optional output path for regenerated ledger.md (defaults to sibling of --ledger).",
    )
    p_wv.add_argument(
        "--hashes-file",
        default=None,
        help="Optional JSON file with {'splits': {path: sha256}, 'baselines': {path: sha256}}.",
    )
    p_wv.add_argument(
        "--split-hash",
        action="append",
        default=[],
        help="locked split hash check as PATH=SHA256 (or 8+ hex prefix); repeatable.",
    )
    p_wv.add_argument(
        "--baseline-hash",
        action="append",
        default=[],
        help="locked baseline file or directory hash check as PATH=SHA256; repeatable.",
    )
    p_wv.add_argument(
        "--collate-input",
        action="append",
        default=[],
        help="telemetry bundle JSON or audit JSONL path for hc collate; repeatable.",
    )
    p_wv.add_argument(
        "--update-json",
        default=None,
        help="Optional JSON object (or @path) of fields/cycle to merge into the loop key.",
    )
    p_wv.add_argument(
        "--note",
        default=None,
        help="Optional note to append to ledger['notes'] (deduplicated against last note).",
    )
    p_wv.add_argument(
        "--allow-protocol-violations",
        action="store_true",
        help="Allow ledger update even when hc collate reports protocol violations.",
    )
    p_wv.set_defaults(func=_cmd_wave_verify, default_output_format=cli_output.JSON)

    from hybrid_classifier.search.cli import register_search_subcommand

    register_search_subcommand(sub)

    from hybrid_classifier.augmentation.cli import register_augment_subcommand

    register_augment_subcommand(sub)

    from hybrid_classifier.encoders.onnx_export import register_export_onnx_subcommand

    register_export_onnx_subcommand(sub)

    from hybrid_classifier.bundles.cli import register_bundle_subcommands

    register_bundle_subcommands(sub)

    from hybrid_classifier.telemetry.cli import register_telemetry_subcommands

    register_telemetry_subcommands(sub)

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
    except ValueError as exc:
        # boundary: a config or input validation error a command did not report itself
        # (for example an invalid pairwise config on train, eval, predict, or list)
        # exits 2 with a JSON error instead of a traceback.
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    except KeyError as exc:
        message = str(exc.args[0]) if exc.args else str(exc)
        # loop pipelines raise "Unknown classifier" (capital U), so match case-insensitively.
        folded = message.casefold()
        if not (folded.startswith("unknown classifier") or folded.startswith("unknown profile")):
            raise
        emit_error({"error": message}, cli_usage.CURRENT_ARGV)
        return 2
    except FileNotFoundError as exc:
        # a missing input, config, or other file named on the command line
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    except json.JSONDecodeError as exc:
        # a JSONL input or bundle that is not valid JSON
        emit_error({"error": f"invalid JSON input: {exc}", "kind": "input"}, cli_usage.CURRENT_ARGV)
        return 2
    except OverflowError as exc:
        # for example hc serve --port outside 0-65535
        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    except RuntimeError as exc:
        # predict, classify, or eval before any artifact is promoted (never trained,
        # or every loop candidate was rejected) reaches an unfitted head, which
        # raises "must be fitted" or "has not been fitted". report the standard
        # exit-2 JSON error with the next step instead of a traceback.
        folded = str(exc).casefold()
        if "must be fitted" not in folded and "has not been fitted" not in folded:
            raise
        classifier = cli_usage._argv_value(cli_usage.CURRENT_ARGV, "--classifier")
        subject = f"classifier {classifier!r}" if classifier else "this classifier"
        emit_error(
            {
                "error": f"no promoted artifact exists yet for {subject}",
                "kind": "no_promoted_artifact",
                "hint": (
                    "run hc train or hc loop run until a candidate is promoted, "
                    "then retry this command"
                ),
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
