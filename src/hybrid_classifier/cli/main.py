"""CLI entry point for hybrid-classifier (hc / hybrid-classifier)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from hybrid_classifier.config.loader import load_config
from hybrid_classifier.models import Item
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.runtime.catalog import ClassifierCatalog


def _load_jsonl_items(path: str | Path) -> tuple[list[Item], list[list[str]]]:
    items: list[Item] = []
    labels: list[list[str]] = []
    for idx, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        item_id = str(row.get("id", f"row-{idx}"))
        text = str(row["text"])
        meta = dict(row.get("metadata", {}))
        items.append(Item(id=item_id, text=text, metadata=meta))
        labels.append([str(x) for x in row.get("labels", [])])
    return items, labels


def _cmd_validate_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    payload = {
        "valid": True,
        "classifiers": sorted(cfg.classifiers.keys()),
        "max_workers": cfg.runtime.max_workers,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    rows = [asdict(info) for info in catalog.list()]
    print(json.dumps(rows, indent=2, sort_keys=True))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    items, gold = _load_jsonl_items(args.input)
    version = catalog.train(
        args.classifier,
        items,
        gold,
        calibrate_bands=bool(args.calibrate_bands),
    )
    print(
        json.dumps(
            {
                "classifier": args.classifier,
                "version": version,
                "train_items": len(items),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    overrides: dict[str, object] = {}
    if args.threshold_low is not None or args.threshold_high is not None:
        overrides = {
            "classifier": args.classifier,
            "profile": args.profile[0] if args.profile else None,
            "threshold_low": args.threshold_low,
            "threshold_high": args.threshold_high,
        }
    cfg = load_config(args.config, cli_overrides=overrides or None)
    catalog = ClassifierCatalog(cfg)

    if args.text is not None:
        items = [Item(id="cli-1", text=args.text)]
    elif args.input is not None:
        items, _ = _load_jsonl_items(args.input)
    else:
        raise SystemExit("predict requires either --text or --input")

    profiles = tuple(args.profile) if args.profile else None
    preds = catalog.predict(
        args.classifier,
        items,
        profiles=profiles,
        allow_judge=not args.no_judge,
    )
    out = []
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
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    catalog = ClassifierCatalog(cfg)
    items, gold = _load_jsonl_items(args.input)
    profiles = tuple(args.profile) if args.profile else None
    metrics = catalog.evaluate(args.classifier, items, gold, profiles=profiles)
    print(
        json.dumps(
            {pname: asdict(m) for pname, m in metrics.items()},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    monitor = SystemResourceMonitor(probe_gpu=not args.no_gpu)
    snap = monitor.snapshot(stage=args.stage, classifier=args.classifier)
    print(json.dumps(asdict(snap), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hc",
        description="Pre-LLM hybrid classifier with multi-classifier and multi-profile support.",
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

    p_pred = sub.add_parser(
        "predict",
        help="Classify text or JSONL items under one or more profiles in a single pass.",
    )
    p_pred.add_argument("--config", required=True, help="Path to TOML config.")
    p_pred.add_argument("--classifier", required=True, help="Named classifier.")
    p_pred.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Profile name (repeatable, e.g. --profile recall --profile precision).",
    )
    p_pred.add_argument("--text", default=None, help="Single inline text to classify.")
    p_pred.add_argument("--input", default=None, help="Input JSONL path.")
    p_pred.add_argument("--threshold-low", type=float, default=None, help="CLI override for low.")
    p_pred.add_argument("--threshold-high", type=float, default=None, help="CLI override for high.")
    p_pred.add_argument("--no-judge", action="store_true", help="Disable outbound Judge calls.")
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
    p_eval.set_defaults(func=_cmd_eval)

    p_mon = sub.add_parser("monitor", help="Print a system resource snapshot and bottleneck.")
    p_mon.add_argument("--stage", default="cli", help="Stage label.")
    p_mon.add_argument("--classifier", default=None, help="Optional classifier name.")
    p_mon.add_argument("--no-gpu", action="store_true", help="Skip GPU probe.")
    p_mon.set_defaults(func=_cmd_monitor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
