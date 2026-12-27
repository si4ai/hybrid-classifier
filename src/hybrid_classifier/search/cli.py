"""CLI wiring for hc search subcommand."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from hybrid_classifier.actions.protocol import LoopLifecycleEvent
from hybrid_classifier.actions.webhook import (
    add_webhook_cli_args,
    build_webhook_adapter_from_args,
)
from hybrid_classifier.calibration import CALIBRATION_METHODS
from hybrid_classifier.cli.output import emit
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.curate import CurateStage, load_rows_jsonl
from hybrid_classifier.loop.slicing import (
    format_slice_breakdown_markdown,
    load_slice_baseline,
)
from hybrid_classifier.search.protocol import ObjectiveSpec, default_search_registry
from hybrid_classifier.search.runner import ClassifierTrialEvaluator, ParallelSearchRunner
from hybrid_classifier.search.space_loader import (
    default_search_space_for_classifier,
    load_search_space,
    search_space_from_dict,
)
from hybrid_classifier.telemetry.bundles import default_env_id


SEARCH_UNSUPPORTED_TASKS = ("estimator", "anomaly")
# metrics every search trial records (see ClassifierTrialEvaluator); --objective must name one.
SEARCH_OBJECTIVES = (
    "precision",
    "recall",
    "micro_f1",
    "macro_f1",
    "item_f1",
    "roc_auc",
    "full_recall_precision",
    "gray_zone_rate",
    "latency_ms",
    "judge_cost",
    "ece",
    "brier_score",
)
SEARCH_MIN_OBJECTIVES = ("latency_ms", "gray_zone_rate", "judge_cost", "ece", "brier_score")
SEARCH_STRATEGIES = (
    "monte_carlo",
    "halving",
    "grid",
    "hyperband",
    "bayesian",
    "evolutionary",
    "bandit",
    "local_search",
)


def _reject_unsupported_search_task(cls_cfg: Any) -> None:
    """search trials train label-set heads scored by F1; estimator and anomaly need other objectives."""
    from hybrid_classifier.tasks import default_registry

    registry = default_registry()
    task = cls_cfg.task if registry.has(cls_cfg.task) else "classifier"
    name = registry.get(task).name
    if name in SEARCH_UNSUPPORTED_TASKS:
        supported = [n for n in registry.names() if n not in SEARCH_UNSUPPORTED_TASKS]
        raise ValueError(
            f"hc search does not support task {cls_cfg.task!r}; supported tasks: {supported}"
        )


def cmd_search(args: argparse.Namespace) -> int:
    """run parallel recipe search and emit JSON report (plus optional env-stamped bundle)."""
    from hybrid_classifier.dashboard.recorder import journal_run, state_dir_of

    state_dir = state_dir_of(args.config)
    if state_dir is None:
        return _cmd_search_inner(args, None)
    with journal_run(state_dir, kind="search", classifier=args.classifier) as journal:
        code = _cmd_search_inner(args, journal)
        if journal is not None:
            journal.status = "completed" if code == 0 else "failed"
            journal.update(exit_code=code)
        return code


def _cmd_search_inner(args: argparse.Namespace, journal: Any) -> int:

    from hybrid_classifier.dashboard.recorder import report_progress

    report_progress(stage="plan", progress_pct=0, stage_detail="loading search space and rows")
    try:
        webhook_adapter = build_webhook_adapter_from_args(args)
        cfg = load_config(args.config)
        if args.classifier not in cfg.classifiers:
            raise ValueError(f"unknown classifier {args.classifier!r}")
        cls_cfg = cfg.classifiers[args.classifier]
        _reject_unsupported_search_task(cls_cfg)

        if args.space:
            space = load_search_space(args.space, classifier=args.classifier)
        else:
            # check whether the main config file also defines a [search] table.
            import sys as _sys

            if _sys.version_info >= (3, 11):
                import tomllib as _toml
            else:  # pragma: no cover
                import tomli as _toml
            with open(args.config, "rb") as fh:
                raw_cfg = _toml.load(fh)
            if "search" in raw_cfg:
                space = search_space_from_dict(raw_cfg, classifier=args.classifier)
            else:
                space = default_search_space_for_classifier(cls_cfg)

        rows = load_rows_jsonl(args.input)
        heldout = load_rows_jsonl(args.heldout) if args.heldout else None
        val_rows = load_rows_jsonl(args.val) if getattr(args, "val", None) else None
        split = CurateStage(
            heldout_fraction=args.heldout_fraction,
            val_fraction=float(getattr(args, "val_fraction", 0.0) or 0.0),
            seed=args.seed,
        ).run(args.classifier, rows, heldout, val_rows)

        registry = default_search_registry()
        strategy = registry.get(args.strategy)
        env_id = args.env_id or cfg.runtime.env_id or default_env_id()
        host_class = args.host_class

        cli_profile = getattr(args, "profile", None)
        if cli_profile is not None:
            if cli_profile not in cls_cfg.profiles:
                raise ValueError(
                    f"unknown profile {cli_profile!r}; available: {sorted(cls_cfg.profiles)}"
                )
            target_profile: str | None = str(cli_profile)
        elif cls_cfg.default_profile in space.profiles:
            target_profile = cls_cfg.default_profile
        else:
            target_profile = None

        cli_objective = getattr(args, "objective", None)
        if cli_objective and cli_objective not in SEARCH_OBJECTIVES:
            raise ValueError(
                f"unknown search objective {cli_objective!r}; valid objectives: {list(SEARCH_OBJECTIVES)}"
            )
        if cli_objective:
            direction = "min" if cli_objective in SEARCH_MIN_OBJECTIVES else "max"
            from dataclasses import replace as _replace

            other_objs = tuple(o for o in space.objectives if o.metric != cli_objective)
            space = _replace(
                space,
                objectives=(ObjectiveSpec(metric=str(cli_objective), direction=direction),) + other_objs,
            )

        slice_by = getattr(args, "slice_by", None)
        baseline_path = getattr(args, "baseline", None)
        baseline_map = (
            load_slice_baseline(baseline_path, profile=target_profile or cls_cfg.default_profile)
            if baseline_path
            else None
        )
        regression_margin = float(getattr(args, "regression_margin", 0.0) or 0.0)

        evaluator = ClassifierTrialEvaluator(
            classifier_cfg=cls_cfg,
            split=split,
            env_id=env_id,
            host_class=host_class,
            probe_gpu=True,
            confidence_level=space.confidence_level,
            bootstrap_resamples=space.bootstrap_resamples,
            primary_metric=space.objectives[0].metric,
            calibration_method=getattr(args, "calibration", None),
            top_misses=int(getattr(args, "top_misses", 0) or 0),
            target_profile=target_profile,
            presets=cfg.presets,
            slice_by=slice_by,
            baseline_by_slice=baseline_map,
            regression_margin=regression_margin,
        )
        runner = ParallelSearchRunner(
            evaluator=evaluator,
            max_workers=args.workers,
            max_workers_cap=cfg.runtime.max_workers,
            env_id=env_id,
            host_class=host_class,
            probe_gpu=True,
        )
        report = runner.run(
            space,
            strategy,
            max_trials=args.trials,
            seed=args.seed,
            out_bundle=args.out_bundle,
            artifact_dir=cfg.runtime.artifact_dir,
        )
    except (ValueError, KeyError, FileNotFoundError) as exc:
        from hybrid_classifier.cli import usage as cli_usage
        from hybrid_classifier.cli.usage import emit_error

        emit_error({"error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2

    if journal is not None:
        from hybrid_classifier.dashboard.recorder import summarize_search_report

        try:
            journal.update(**summarize_search_report(report.to_dict()))
        except Exception:
            pass
    _record_search_learning(cfg.runtime.state_dir, args.classifier, report, len(split.train))
    report_dict = report.to_dict()
    if webhook_adapter is not None:
        promo = report_dict.get("promotion") or {}
        best = report_dict.get("best_trial") or {}
        best_metrics = best.get("metrics") or {}
        test_f1 = best_metrics.get("test_micro_f1", best_metrics.get("micro_f1"))
        delta_est = promo.get("delta_estimate")
        artifact_path = str(
            report_dict.get("artifact_path")
            or promo.get("artifact_path")
            or ""
        )
        ev = LoopLifecycleEvent(
            event_type="candidate_ready" if promo.get("promote") else "wave_finished",
            classifier=str(args.classifier),
            test_micro_f1=float(test_f1) if isinstance(test_f1, (int, float)) else None,
            delta=float(delta_est) if isinstance(delta_est, (int, float)) else None,
            split_hash=str(getattr(split, "split_hash", "") or ""),
            artifact_path=artifact_path,
            metrics={
                "completed_trials": report.completed_trials,
                "failed_trials": report.failed_trials,
                "total_trials": report.total_trials,
            },
        )
        receipt = webhook_adapter.dispatch(ev)
        report_dict["webhook_receipt"] = receipt.to_dict()
    markdown: str | None = None
    if evaluator.last_slice_breakdown is not None:
        from hybrid_classifier.cli.output import render_markdown

        base_md = render_markdown(report_dict)
        slice_md = format_slice_breakdown_markdown(evaluator.last_slice_breakdown)
        markdown = base_md + "\n\n" + slice_md
    emit(report_dict, args, markdown=markdown)
    if report.total_trials > 0 and report.completed_trials == 0:
        errors = sorted({str(t.error) for t in report.trials if t.error})
        from hybrid_classifier.cli import usage as cli_usage
        from hybrid_classifier.cli.usage import emit_error

        emit_error(
            {"error": "all search trials failed", "failed_trials": report.failed_trials, "trial_errors": errors},
            cli_usage.CURRENT_ARGV,
        )
        return 2
    return 0


def register_search_subcommand(subparsers: Any) -> None:
    """register the hc search subcommand on the main CLI parser."""

    p_search = subparsers.add_parser(
        "search",
        help="run parallel recipe search (8 strategies: monte_carlo, halving, grid, hyperband, bayesian, evolutionary, bandit, local_search) with bootstrap CIs.",
    )
    p_search.add_argument("--config", required=True, help="path to classifier TOML config.")
    p_search.add_argument("--classifier", required=True, help="named classifier.")
    p_search.add_argument("--input", required=True, help="labeled JSONL dataset.")
    p_search.add_argument(
        "--val",
        default=None,
        help="optional explicit validation JSONL for search ranking and calibration (keeps --heldout untouched as final test gate).",
    )
    p_search.add_argument(
        "--val-fraction",
        type=float,
        default=0.0,
        help="optional deterministic stratified validation fraction carved from train when --val is not supplied (default 0.0).",
    )
    p_search.add_argument(
        "--heldout",
        default=None,
        help="optional explicit held-out/test JSONL (must be disjoint).",
    )
    p_search.add_argument(
        "--calibration",
        default=None,
        choices=list(CALIBRATION_METHODS),
        help=(
            "probability calibration fitted on val (never train or test): "
            "none = raw probabilities; "
            "temperature = scalar temperature scaling; "
            "platt = logistic sigmoid calibration; "
            "isotonic = monotonic PAVA isotonic regression."
        ),
    )
    p_search.add_argument(
        "--profile",
        default=None,
        help="optional operating profile for primary ranking and test evaluation (defaults to classifier default_profile).",
    )
    p_search.add_argument(
        "--top-misses",
        type=int,
        default=0,
        help="optional top-k worst false positives and false negatives to dump for the winning recipe (default 0).",
    )
    p_search.add_argument(
        "--space",
        default=None,
        help="optional search space TOML file (defaults to [search] in config or classifier defaults).",
    )
    p_search.add_argument(
        "--strategy",
        default="monte_carlo",
        choices=list(SEARCH_STRATEGIES),
        help=(
            "search strategy (default monte_carlo): "
            "monte_carlo = seeded random recipes; "
            "halving = successive halving, prune weak recipes on small data fractions; "
            "grid = deterministic cartesian sweep, strided to --trials; "
            "hyperband = multi-bracket halving balancing breadth and budget; "
            "bayesian = TPE density-ratio model proposing promising recipes; "
            "evolutionary = tournament selection, crossover, and mutation; "
            "bandit = UCB1 allocation across encoder+head+profile families; "
            "local_search = simulated annealing around the current recipe."
        ),
    )
    p_search.add_argument("--trials", type=int, default=8, help="number of initial trials.")
    p_search.add_argument(
        "--workers",
        type=int,
        default=2,
        help="parallel worker count (capped by runtime.max_workers).",
    )
    p_search.add_argument("--seed", type=int, default=0, help="deterministic search seed.")
    p_search.add_argument(
        "--heldout-fraction",
        type=float,
        default=0.25,
        help="held-out fraction when --heldout is not supplied.",
    )
    p_search.add_argument(
        "--env-id",
        default=None,
        help="non-identifying environment label (e.g. aws-c7i, workstation-gpu).",
    )
    p_search.add_argument(
        "--host-class",
        default="workstation",
        help="host class label (e.g. workstation, cloud-vm, aws, gcp, azure).",
    )
    p_search.add_argument(
        "--out-bundle",
        default=None,
        help="optional path to write env-stamped trial telemetry bundle JSON.",
    )
    p_search.add_argument(
        "--slice-by",
        default=None,
        help="optional item metadata field (e.g. source) for per-slice evaluation breakdown.",
    )
    p_search.add_argument(
        "--baseline",
        default=None,
        help="optional JSON file of baseline per-slice micro_f1 values for regression flagging.",
    )
    p_search.add_argument(
        "--regression-margin",
        type=float,
        default=0.0,
        help="minimum drop below baseline micro_f1 to flag a slice regression (default 0.0).",
    )
    p_search.add_argument(
        "--objective",
        default=None,
        help="override primary search objective; one of: " + ", ".join(SEARCH_OBJECTIVES) + ".",
    )
    add_webhook_cli_args(p_search)
    p_search.set_defaults(func=cmd_search)


def _record_search_learning(state_dir: Any, classifier: str, report: Any, train_rows: int | None) -> None:
    """append one learning-curve point per completed search trial; never fails search."""
    try:
        from hybrid_classifier.dashboard.learning import append_learning_point

        for trial in getattr(report, "trials", ()) or ():
            if getattr(trial, "status", None) != "ok":
                continue
            metrics = getattr(trial, "metrics", None) or {}
            fraction = getattr(trial, "data_fraction", None)
            n_samples = None
            if isinstance(train_rows, int) and isinstance(fraction, (int, float)):
                n_samples = int(round(train_rows * float(fraction)))
            append_learning_point(
                state_dir,
                classifier,
                {
                    "fraction": float(fraction) if isinstance(fraction, (int, float)) else 1.0,
                    "n_samples": n_samples,
                    "train_f1": metrics.get("train_micro_f1", metrics.get("train_f1")),
                    "val_f1": metrics.get("micro_f1", metrics.get("val_f1")),
                    "gray_zone_rate": metrics.get("gray_zone_rate"),
                    "source": "search",
                    "trial": getattr(trial, "trial_id", None),
                },
            )
    except Exception:
        pass
