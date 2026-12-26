"""cli registration for hc augment (targeted hard-negative and edge-case generator)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from hybrid_classifier.augmentation.hard_negatives import (
    AugmentationTarget,
    DryRunAugmenter,
    HardNegativeGenerator,
    OpenAICompatibleAugmenter,
    VALID_AUGMENTATION_KINDS,
    assert_no_synthetic_in_eval,
    load_gray_zone_examples,
    write_synthetic_jsonl,
)
from hybrid_classifier.cli.output import emit
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.curate import load_rows_jsonl


def _parse_confusion_pair(raw: str) -> tuple[str, str]:
    if ":" not in raw:
        raise ValueError(
            f"invalid --confusion-pair {raw!r}; expected TARGET:CONFUSED_WITH "
            "(for example benign:malicious)"
        )
    left, right = raw.split(":", 1)
    left = left.strip()
    right = right.strip()
    if not left or not right:
        raise ValueError(
            f"invalid --confusion-pair {raw!r}; both TARGET and CONFUSED_WITH must be non-empty"
        )
    return (left, right)


def _cmd_augment(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.classifier not in cfg.classifiers:
        raise KeyError(f"unknown classifier {args.classifier!r}")
    cls_cfg = cfg.classifiers[args.classifier]

    seed_rows = load_rows_jsonl(args.train) if args.train else []
    eval_rows = load_rows_jsonl(args.eval) if args.eval else []
    if eval_rows:
        assert_no_synthetic_in_eval(eval_rows, split_name="eval")

    gray_examples = tuple(load_gray_zone_examples(args.gray_zone)) if args.gray_zone else ()
    confusion_pairs = tuple(_parse_confusion_pair(raw) for raw in (args.confusion_pair or ()))
    weak_classes = tuple(str(c) for c in (args.weak_class or ()))
    kinds = tuple(args.kind) if args.kind else ("hard_negative",)

    target = AugmentationTarget(
        classifier=cls_cfg.name,
        valid_labels=cls_cfg.labels,
        weak_classes=weak_classes,
        confusion_pairs=confusion_pairs,
        gray_zone_examples=gray_examples,
        kinds=kinds,
        count_per_target=int(args.count),
        seed=int(args.seed),
    )
    target.validate()

    if args.dry_run:
        provider: Any = DryRunAugmenter()
    else:
        provider = OpenAICompatibleAugmenter.from_judge_config(cls_cfg.judge)

    gen = HardNegativeGenerator(provider)
    report = gen.generate(
        target,
        seed_rows=seed_rows,
        blocked_rows=eval_rows,
        dry_run=bool(args.dry_run),
    )

    summary = report.to_summary_dict()
    if args.output:
        written = write_synthetic_jsonl(Path(args.output), report.examples)
        summary["output"] = str(args.output)
        summary["written"] = written
    else:
        summary["examples"] = [ex.to_record() for ex in report.examples]

    emit(summary, args)
    return 0


def register_augment_subcommand(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "augment",
        help="generate targeted hard-negative, paraphrase, and boundary examples for train splits.",
    )
    p.add_argument("--config", required=True, help="Path to TOML config.")
    p.add_argument("--classifier", required=True, help="Named classifier.")
    p.add_argument(
        "--weak-class",
        action="append",
        default=[],
        help="Target weak class name (repeatable).",
    )
    p.add_argument(
        "--confusion-pair",
        action="append",
        default=[],
        help="confusion pair as TARGET:CONFUSED_WITH (repeatable, e.g. benign:malicious).",
    )
    p.add_argument(
        "--gray-zone",
        default=None,
        help="Optional gray-zone / escalation JSONL path to use as seed examples.",
    )
    p.add_argument(
        "--train",
        default=None,
        help="Optional train JSONL path for class seed examples and dedup.",
    )
    p.add_argument(
        "--eval",
        default=None,
        help="Optional frozen eval/test JSONL path (verified synthetic-free and used for leak dedup).",
    )
    p.add_argument(
        "--kind",
        action="append",
        choices=list(VALID_AUGMENTATION_KINDS),
        default=[],
        help="generation kind (repeatable; default hard_negative).",
    )
    p.add_argument(
        "--count",
        type=int,
        default=3,
        help="Examples to generate per target and kind (default 3).",
    )
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed for dry-run generation.")
    p.add_argument(
        "--output",
        default=None,
        help="Optional output JSONL path for train-only synthetic rows.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="generate deterministic offline examples without calling an external LLM.",
    )
    p.set_defaults(func=_cmd_augment)
