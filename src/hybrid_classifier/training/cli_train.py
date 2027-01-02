"""unified hc train CLI subcommand (strict config, preflight, grouped OOF, distill, test_once gates)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from hybrid_classifier.cli import output as cli_output
from hybrid_classifier.cli import usage as cli_usage
from hybrid_classifier.cli.usage import emit_error
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.models import Item
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.training.distillation import load_teacher_oof, select_distillation
from hybrid_classifier.training.gates import (
    TestOnceError,
    acquire_test_once_guard,
    compute_deltas,
    compute_eval_metrics,
    evaluate_promotion_gates,
    evaluate_seen_unseen,
    selection_digest_for,
)
from hybrid_classifier.training.oof_calibration import (
    extract_groups,
    fit_grouped_oof_calibration,
)
from hybrid_classifier.training.preflight import (
    PreflightError,
    check_empty_input_guard,
    run_preflight,
    sha256_file,
    verify_locked_test_hash,
)


def _load_jsonl_with_raw(
    path: str | Path, *, include_top_level_signals: bool = True
) -> tuple[list[Item], list[list[str]], list[dict[str, Any]]]:
    from hybrid_classifier.cli.main import _load_jsonl_items

    items, gold = _load_jsonl_items(path, include_top_level_signals=include_top_level_signals)
    p = Path(path)
    raw_rows: list[dict[str, Any]] = []
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        text_line = raw_line.strip()
        if text_line:
            raw_rows.append(json.loads(text_line))
    return items, gold, raw_rows


def _normalize_gold(cfg: Any, classifier: str, gold: Sequence[Sequence[str]]) -> list[list[str]]:
    from hybrid_classifier.cli.main import _normalize_label_key_gold
    return _normalize_label_key_gold(cfg, classifier, gold)

def _unused_normalize_gold(cfg: Any, classifier: str, gold: Sequence[Sequence[str]]) -> list[list[str]]:
    cls_cfg = cfg.classifiers[classifier]
    if len(cls_cfg.labels) == 1:
        pos = cls_cfg.labels[0]
        out: list[list[str]] = []
        for row in gold:
            norm = []
            for lbl in row:
                if lbl in ("1", "true", "True", "yes", pos):
                    norm.append(pos)
                elif lbl in ("0", "false", "False", "no"):
                    continue
                else:
                    norm.append(lbl)
            out.append(norm)
        return out
    return [list(r) for r in gold]


def _artifact_dir_bytes(catalog: ClassifierCatalog, classifier: str, version: str) -> int:
    try:
        handle = catalog.load(classifier)
        vdir = handle.artifacts.root / version
        if not vdir.is_dir():
            return 0
        return sum(f.stat().st_size for f in vdir.rglob("*") if f.is_file())
    except Exception:
        return 0


def _extract_gate_failures(test_eval_block: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(test_eval_block, Mapping):
        return []
    gates = test_eval_block.get("gates")
    if not isinstance(gates, Mapping):
        return []
    failures: list[str] = []
    if isinstance(gates.get("failures"), list):
        failures.extend(str(x) for x in gates["failures"])
    checks = gates.get("checks")
    if not failures and isinstance(checks, list):
        for chk in checks:
            if isinstance(chk, Mapping) and chk.get("passed") is False:
                name = str(chk.get("name") or "gate")
                detail = str(chk.get("detail") or "").strip()
                failures.append(f"{name}: {detail}" if detail else name)
    return failures


def _mark_candidate_rejected(handle: Any, version: str, failures: Sequence[str]) -> None:
    """Mark a staged candidate manifest as rejected without touching current."""
    from hybrid_classifier.telemetry.bundles import atomic_write_text

    manifest_path = handle.artifacts.root / version / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["status"] = "rejected"
            data["gate"] = {"promote": False, "failures": [str(x) for x in failures]}
            atomic_write_text(manifest_path, json.dumps(data, indent=2, sort_keys=True) + "\n")
    except Exception:
        pass


def _cmd_validate_only(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        emit_error({"valid": False, "error": str(exc)}, cli_usage.CURRENT_ARGV)
        return 2
    classifiers_summary = []
    for name, cls_cfg in sorted(cfg.classifiers.items()):
        classifiers_summary.append(
            {
                "name": name,
                "task": cls_cfg.task,
                "labels": list(cls_cfg.labels),
                "default_profile": cls_cfg.default_profile,
                "profiles": sorted(
                    cls_cfg.estimator_profiles.keys() if cls_cfg.is_estimator else cls_cfg.profiles.keys()
                ),
                "has_gates": cls_cfg.gates.has_any(),
                "has_hygiene": bool(
                    cls_cfg.hygiene.forbidden_patterns
                    or cls_cfg.hygiene.hook_command
                    or cls_cfg.hygiene.check_label_leakage
                ),
            }
        )
    payload = {
        "valid": True,
        "config": str(args.config),
        "classifiers": classifiers_summary,
    }
    if getattr(args, "output", None):
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    cli_output.emit(payload, args)
    return 0


def _evaluate_split(
    catalog: ClassifierCatalog,
    cfg: Any,
    classifier: str,
    version: str,
    test_items: Sequence[Item],
    test_gold: Sequence[Sequence[str]],
    test_raw: Sequence[Mapping[str, Any]],
    *,
    group_by: str | None = None,
    train_groups: set[str] | None = None,
    baseline_path: str | Path | None = None,
    profiles_filter: Sequence[str] | None = None,
    eval_version: str | None = None,
) -> tuple[dict[str, Any], bool]:
    cls_cfg = cfg.classifiers[classifier]
    default_profile = cls_cfg.default_profile
    all_profiles = list(profiles_filter) if profiles_filter else list(cls_cfg.profiles.keys())
    if default_profile not in all_profiles and default_profile in cls_cfg.profiles:
        all_profiles.insert(0, default_profile)

    latencies_ms: list[float] = []
    preds = []
    for item in test_items:
        t0 = time.perf_counter()
        if eval_version is not None:
            pred = catalog.predict(
                classifier,
                [item],
                profiles=tuple(all_profiles),
                allow_judge=False,
                version=eval_version,
            )[0]
        else:
            pred = catalog.predict(classifier, [item], profiles=tuple(all_profiles), allow_judge=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(pred)

    art_bytes = _artifact_dir_bytes(catalog, classifier, version)
    overall = compute_eval_metrics(
        preds,
        test_gold,
        cls_cfg.labels,
        default_profile,
        latencies_ms=latencies_ms,
        artifact_bytes=art_bytes,
    )

    by_profile: dict[str, dict[str, Any]] = {}
    stance_metrics: dict[str, dict[str, Any]] = {}
    for p_name in all_profiles:
        pm = compute_eval_metrics(preds, test_gold, cls_cfg.labels, p_name)
        by_profile[p_name] = pm
        if p_name in cls_cfg.profiles:
            preset = cls_cfg.profiles[p_name].preset
            if preset not in stance_metrics:
                stance_metrics[preset] = pm

    seen_unseen = None
    if group_by and train_groups is not None:
        seen_unseen = evaluate_seen_unseen(
            test_items,
            test_raw,
            preds,
            test_gold,
            cls_cfg.labels,
            default_profile,
            group_by=group_by,
            train_groups=train_groups,
        )

    baseline_data = None
    if baseline_path:
        baseline_data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    deltas = compute_deltas(overall, seen_unseen, baseline_data)

    gate_report = None
    gates_passed = True
    if cls_cfg.gates.has_any():
        gate_report = evaluate_promotion_gates(
            overall=overall,
            seen_unseen=seen_unseen,
            stance_metrics=stance_metrics,
            deltas=deltas,
            gates=cls_cfg.gates,
        )
        gates_passed = gate_report.passed

    block: dict[str, Any] = {
        "overall": overall,
        "by_profile": by_profile,
    }
    if seen_unseen is not None:
        block["seen_unseen"] = seen_unseen
    if deltas:
        block["deltas"] = deltas
    if gate_report is not None:
        block["gates"] = gate_report.to_dict()
    return block, gates_passed


def _run_eval_only(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.classifier not in cfg.classifiers:
        raise KeyError(f"unknown classifier {args.classifier!r}")
    eval_path = args.test or args.input
    if not eval_path:
        emit_error({"error": "--eval-only requires --test or --input"}, cli_usage.CURRENT_ARGV)
        return 2

    test_sha = None
    verified = False
    if args.test:
        test_sha, verified = verify_locked_test_hash(
            args.test,
            expected_sha256=args.test_sha256,
            hashes_file=args.hashes_file,
            ledger_path=args.ledger,
            classifier=args.classifier,
        )
    catalog = ClassifierCatalog(cfg)
    include_signals = catalog.artifact_includes_top_level_signals(args.classifier)
    test_items, test_gold_raw, test_raw = _load_jsonl_with_raw(
        eval_path, include_top_level_signals=include_signals
    )
    test_gold = _normalize_gold(cfg, args.classifier, test_gold_raw)

    train_groups: set[str] | None = None
    if args.group_by and args.input and args.test:
        tr_items, _, tr_raw = _load_jsonl_with_raw(
            args.input, include_top_level_signals=include_signals
        )
        train_groups = set(extract_groups(tr_items, tr_raw, args.group_by))

    handle = catalog.load(args.classifier)
    version = handle.artifacts.read_current_target() or handle.artifact_version
    if version == "unfitted":
        emit_error(
            {"error": f"classifier {args.classifier!r} has no trained artifact yet; run hc train first"},
            cli_usage.CURRENT_ARGV,
        )
        return 2

    if args.test:
        marker_path = (
            Path(args.test_once_marker)
            if args.test_once_marker
            else Path(cfg.runtime.state_dir)
            / "test_once"
            / f"{args.classifier}_{version}_{(test_sha or '')[:12]}.started"
        )
        acquire_test_once_guard(
            marker_path,
            selection_digest=version,
            test_sha256=test_sha or sha256_file(args.test),
        )

    profiles_filter = [p.strip() for p in args.profiles.split(",") if p.strip()] if args.profiles else None
    eval_block, gates_passed = _evaluate_split(
        catalog,
        cfg,
        args.classifier,
        version,
        test_items,
        test_gold,
        test_raw,
        group_by=args.group_by,
        train_groups=train_groups,
        baseline_path=args.baseline,
        profiles_filter=profiles_filter,
    )
    payload: dict[str, Any] = {
        "mode": "eval_only",
        "classifier": args.classifier,
        "version": version,
        "eval_path": str(eval_path),
        "test_sha256": test_sha,
        "test_hash_verified": verified,
        "test_eval": eval_block,
        "gates_passed": gates_passed,
    }
    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    cli_output.emit(payload, args)
    return 0 if gates_passed else 1


def _run_augment_step(
    cfg: Any,
    classifier: str,
    train_path: str | Path,
    eval_paths: Sequence[str | Path],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[Item], list[list[str]], list[dict[str, Any]]]:
    from hybrid_classifier.augmentation.hard_negatives import (
        AugmentationTarget,
        DryRunAugmenter,
        HardNegativeGenerator,
        OpenAICompatibleAugmenter,
        assert_no_synthetic_in_eval,
        write_synthetic_jsonl,
    )
    from hybrid_classifier.loop.curate import load_rows_jsonl

    cls_cfg = cfg.classifiers[classifier]
    seed_rows = load_rows_jsonl(train_path)
    blocked: list[dict[str, Any]] = []
    for ep in eval_paths:
        erows = load_rows_jsonl(ep)
        assert_no_synthetic_in_eval(erows, split_name=Path(ep).name)
        blocked.extend(erows)

    target = AugmentationTarget(
        classifier=cls_cfg.name,
        valid_labels=cls_cfg.labels,
        weak_classes=tuple(cls_cfg.labels),
        kinds=("hard_negative",),
        count_per_target=int(args.augment_count),
        seed=int(args.seed),
    )
    target.validate()
    use_dry = bool(args.augment_dry_run or cls_cfg.judge.adapter == "noop")
    provider: Any = DryRunAugmenter() if use_dry else OpenAICompatibleAugmenter.from_judge_config(cls_cfg.judge)
    gen = HardNegativeGenerator(provider)
    report = gen.generate(target, seed_rows=seed_rows, blocked_rows=blocked, dry_run=use_dry)

    extra_items: list[Item] = []
    extra_gold: list[list[str]] = []
    extra_raw: list[dict[str, Any]] = []
    for idx, ex in enumerate(report.examples):
        rec = ex.to_record()
        extra_items.append(Item(id=str(rec.get("id", f"aug-{idx}")), text=str(rec.get("text", "")), metadata={"synthetic": True}))
        extra_gold.append([str(x) for x in rec.get("labels", [])])
        extra_raw.append(rec)

    summary = report.to_summary_dict()
    if args.augment_output:
        summary["written"] = write_synthetic_jsonl(Path(args.augment_output), report.examples)
        summary["output"] = str(args.augment_output)
    return summary, extra_items, extra_gold, extra_raw


def _run_search_step(
    cfg: Any,
    classifier: str,
    train_path: str | Path,
    val_path: str | Path | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from hybrid_classifier.loop.curate import CurateStage, load_rows_jsonl
    from hybrid_classifier.search.protocol import ObjectiveSpec, default_search_registry
    from hybrid_classifier.search.runner import ClassifierTrialEvaluator, ParallelSearchRunner
    from hybrid_classifier.search.space_loader import (
        default_search_space_for_classifier,
        load_search_space,
    )

    cls_cfg = cfg.classifiers[classifier]
    space = (
        load_search_space(args.search_space)
        if args.search_space
        else default_search_space_for_classifier(cls_cfg)
    )
    train_rows = load_rows_jsonl(train_path)
    curate = CurateStage(heldout_fraction=0.25, seed=int(args.seed))
    if val_path:
        val_rows = load_rows_jsonl(val_path)
        split = curate.run(classifier, train_rows, heldout_rows=val_rows)
    else:
        split = curate.run(classifier, train_rows)

    strategy = default_search_registry().get(args.search_strategy)
    evaluator = ClassifierTrialEvaluator(
        classifier_cfg=cls_cfg,
        split=split,
    )
    runner = ParallelSearchRunner(
        evaluator=evaluator,
        max_workers=1,
        max_workers_cap=1,
    )
    report = runner.run(
        space,
        strategy,
        max_trials=int(args.search_budget),
        seed=int(args.seed),
    )
    rep = report.to_dict()
    best = rep.get("best_trial") or {}
    return {
        "strategy": args.search_strategy,
        "budget": int(args.search_budget),
        "trials_completed": len(rep.get("trials", [])),
        "best_score": best.get("metrics", {}).get("micro_f1"),
        "best_params": best.get("recipe") or {},
    }


def _record_learning(state_dir: Any, classifier: str, **point: Any) -> None:
    try:
        from hybrid_classifier.dashboard.learning import record_run_learning_point

        record_run_learning_point(state_dir, classifier, **point)
    except Exception:
        pass


def _train_micro_f1(
    catalog: ClassifierCatalog,
    classifier: str,
    items: Sequence[Item],
    gold: Sequence[Sequence[str]],
    *,
    version: str | None = None,
) -> float | None:
    try:
        default_profile = catalog.load(classifier).config.default_profile
        if version is not None:
            preds = catalog.predict(classifier, items, profiles=(default_profile,), allow_judge=False, version=version)
        else:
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


def cmd_train(args: argparse.Namespace) -> int:
    """unified hc train entry point."""
    from hybrid_classifier.dashboard.recorder import journal_run, state_dir_of

    if args.validate_only or args.eval_only or not args.classifier:
        return _cmd_train_inner(args, None)
    state_dir = state_dir_of(args.config)
    if state_dir is None:
        return _cmd_train_inner(args, None)
    with journal_run(state_dir, kind="train", classifier=args.classifier) as journal:
        code = _cmd_train_inner(args, journal)
        if journal is not None:
            journal.status = "completed" if code == 0 else "failed"
            journal.update(exit_code=code)
        return code


def _cmd_train_inner(args: argparse.Namespace, journal: Any) -> int:
    try:
        if args.validate_only:
            return _cmd_validate_only(args)
        if not args.classifier:
            emit_error({"error": "--classifier is required unless --validate-only is set"}, cli_usage.CURRENT_ARGV)
            return 2
        if args.eval_only:
            return _run_eval_only(args)
        if not args.input:
            emit_error({"error": "--input is required for training (or pass --validate-only / --eval-only)"}, cli_usage.CURRENT_ARGV)
            return 2

        cfg = load_config(args.config)
        if args.classifier not in cfg.classifiers:
            raise KeyError(f"unknown classifier {args.classifier!r}")
        cls_cfg = cfg.classifiers[args.classifier]
        catalog = ClassifierCatalog(cfg)

        from hybrid_classifier.tasks import strategy_for

        strategy = strategy_for(cls_cfg.task)
        if strategy.uses_numeric_target():
            from hybrid_classifier.cli.main import _load_jsonl_targets

            items, targets = _load_jsonl_targets(args.input, cls_cfg.target)
            version = catalog.train_estimator(args.classifier, items, targets)
            est_handle = catalog.load(args.classifier)
            est_vdir = str((est_handle.artifacts.root / version).resolve())
            payload: dict[str, Any] = {
                "task": strategy.name,
                "classifier": args.classifier,
                "version": version,
                "promoted": True,
                "artifact_dir": est_vdir,
                "artifact_bytes": _artifact_dir_bytes(catalog, args.classifier, version),
                "train_items": len(items),
            }
            if args.output:
                Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            cli_output.emit(payload, args)
            return 0

        train_items, train_gold_raw, train_raw = _load_jsonl_with_raw(args.input)
        train_gold = _normalize_gold(cfg, args.classifier, train_gold_raw)

        val_items: list[Item] | None = None
        val_gold: list[list[str]] | None = None
        if args.val:
            val_items, val_gold_raw, _ = _load_jsonl_with_raw(args.val)
            val_gold = _normalize_gold(cfg, args.classifier, val_gold_raw)

        test_items: list[Item] | None = None
        test_gold: list[list[str]] | None = None
        test_raw: list[dict[str, Any]] | None = None
        if args.test:
            test_items, test_gold_raw, test_raw = _load_jsonl_with_raw(args.test)
            test_gold = _normalize_gold(cfg, args.classifier, test_gold_raw)

        # 1. Pre-flight anti-leakage & hygiene (fail closed)
        extra_hook = tuple(args.hygiene_hook.split()) if args.hygiene_hook else ()
        preflight = run_preflight(
            train_items=train_items,
            train_gold=train_gold,
            hygiene=cls_cfg.hygiene,
            val_items=val_items,
            test_items=test_items,
            test_path=args.test,
            expected_test_sha256=args.test_sha256,
            hashes_file=args.hashes_file,
            ledger_path=args.ledger,
            classifier=args.classifier,
            extra_patterns=tuple(args.hygiene_pattern or ()),
            extra_hook=extra_hook,
            check_label_leakage=bool(args.check_label_leakage),
            input_path=args.input,
        )

        # 1b. Fail closed BEFORE training/staging if explicit --test-once-marker already exists
        if args.test and args.test_once_marker:
            explicit_marker = Path(args.test_once_marker)
            if explicit_marker.exists():
                raise TestOnceError(
                    f"locked test split already evaluated (test_once guard exists at {explicit_marker}); "
                    "refusing to re-evaluate the test split."
                )

        # 2. Optional augmentation
        augment_summary = None
        if args.augment:
            eval_paths = [p for p in (args.val, args.test) if p]
            augment_summary, aug_items, aug_gold, aug_raw = _run_augment_step(
                cfg, args.classifier, args.input, eval_paths, args
            )
            train_items.extend(aug_items)
            train_gold.extend(aug_gold)
            train_raw.extend(aug_raw)

        # 3. Optional search
        search_summary = None
        if args.search:
            search_summary = _run_search_step(cfg, args.classifier, args.input, args.val, args)

        # 4. Training: stage candidate without moving current until gates & guards pass
        from hybrid_classifier.loop.promote import PromotionStore

        distill_report = None
        oof_report = None
        groups = extract_groups(train_items, train_raw, args.group_by)
        handle = catalog.load(args.classifier)
        staged_only = False

        if args.distill_from or args.group_by:
            from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
            from hybrid_classifier.loop.train import LinearLogisticTrainer

            adapted_train = handle.feature_adapter.adapt_items(train_items)
            with handle.lock.acquire():
                train_vecs = catalog.encoder_cache.encode_items(handle.encoder_key, adapted_train)
                val_vecs = None
                if val_items:
                    adapted_val = handle.feature_adapter.adapt_items(val_items)
                    val_vecs = catalog.encoder_cache.encode_items(handle.encoder_key, adapted_val)

                if args.distill_from:
                    teacher_train = load_teacher_oof(args.distill_from, train_items, cls_cfg.labels)
                    head, distill_report = select_distillation(
                        train_vecs,
                        train_gold,
                        cls_cfg.labels,
                        teacher_train,
                        source_path=str(args.distill_from),
                        val_vectors=val_vecs,
                        val_gold=val_gold,
                        groups=groups,
                        epochs=cls_cfg.head.epochs,
                        learning_rate=cls_cfg.head.learning_rate,
                        n_splits=int(args.folds),
                        seed=int(args.seed),
                    )
                else:
                    head = LinearLogisticHead(
                        learning_rate=cls_cfg.head.learning_rate,
                        epochs=cls_cfg.head.epochs,
                        l2=cls_cfg.head.l2,
                    )
                    head.fit(train_vecs, train_gold, cls_cfg.labels)

                calibrator = None
                profiles = dict(cls_cfg.profiles)
                if args.group_by or args.calibrate_bands:
                    trainer = LinearLogisticTrainer(
                        learning_rate=cls_cfg.head.learning_rate,
                        epochs=cls_cfg.head.epochs,
                        l2=cls_cfg.head.l2,
                    )
                    calibrator, profiles, oof_report = fit_grouped_oof_calibration(
                        train_vecs,
                        train_gold,
                        cls_cfg.labels,
                        groups,
                        trainer,
                        profiles,
                        group_by=args.group_by or "group",
                        n_splits=int(args.folds),
                        seed=int(args.seed),
                    )

                manifest_extra: dict[str, Any] = {
                    "encoder_id": cls_cfg.encoder.encoder_id,
                    "encoder_revision": cls_cfg.encoder.revision,
                    "train_items": len(train_items),
                    "test_used_for_selection": False,
                    "include_top_level_signals": True,
                }
                if oof_report is not None:
                    manifest_extra["oof_calibration"] = oof_report.to_dict()
                if distill_report is not None:
                    manifest_extra["distillation"] = distill_report.to_dict()

                prom = PromotionStore(handle.artifacts, lock=handle.lock, violations=catalog.violations)
                version = prom.save_candidate(
                    head,
                    profiles,
                    manifest_extra=manifest_extra,
                    calibrator=calibrator,
                )
            staged_only = True
        elif cls_cfg.task in ("binary", "multilabel", "classifier"):
            version = catalog._train_classifier(
                args.classifier,
                train_items,
                train_gold,
                calibrate_bands=bool(args.calibrate_bands),
                promote=False,
            )
            staged_only = True
        else:
            version = catalog.train(
                args.classifier,
                train_items,
                train_gold,
                calibrate_bands=bool(args.calibrate_bands),
            )

        if journal is not None:
            journal.update(candidate_version=version, train_items=len(train_items))
        _record_learning(
            cfg.runtime.state_dir,
            args.classifier,
            source="train",
            n_samples=len(train_items),
            train_f1=_train_micro_f1(
                catalog,
                args.classifier,
                train_items,
                train_gold,
                version=version if staged_only else None,
            ),
        )

        # 5. Pre-promotion empty_input_guard check (fail closed)
        empty_ok = check_empty_input_guard(
            catalog,
            args.classifier,
            profile=cls_cfg.default_profile,
            version=version if staged_only else None,
        )
        preflight_dict = preflight.to_dict()
        preflight_dict["empty_input_guard_ok"] = empty_ok

        # 6. Single-shot locked-test eval & declarative promotion gates (before promoting current)
        test_eval_block = None
        gates_passed = True
        if args.test and test_items is not None and test_gold is not None and test_raw is not None:
            sel_digest = selection_digest_for(
                {
                    "classifier": args.classifier,
                    "version": version,
                    "oof": oof_report.to_dict() if oof_report else None,
                    "distill": distill_report.to_dict() if distill_report else None,
                }
            )
            marker_path = (
                Path(args.test_once_marker)
                if args.test_once_marker
                else Path(cfg.runtime.state_dir)
                / "test_once"
                / f"{args.classifier}_{sel_digest}.started"
            )
            acquire_test_once_guard(
                marker_path,
                selection_digest=sel_digest,
                test_sha256=preflight.test_sha256 or sha256_file(args.test),
            )
            test_eval_block, gates_passed = _evaluate_split(
                catalog,
                cfg,
                args.classifier,
                version,
                test_items,
                test_gold,
                test_raw,
                group_by=args.group_by,
                train_groups=set(groups) if args.group_by else None,
                baseline_path=args.baseline,
                eval_version=version if staged_only else None,
            )

        gate_failures = _extract_gate_failures(test_eval_block)
        promoted = bool(gates_passed and empty_ok)
        if staged_only:
            prom = PromotionStore(handle.artifacts, lock=handle.lock, violations=catalog.violations)
            if promoted:
                prom.promote(version)
                catalog.reload(args.classifier)
            else:
                _mark_candidate_rejected(handle, version, gate_failures)

        vdir = str((handle.artifacts.root / version).resolve())
        art_bytes = _artifact_dir_bytes(catalog, args.classifier, version)
        payload = {
            "classifier": args.classifier,
            "version": version,
            "promoted": promoted,
            "artifact_dir": vdir if promoted else None,
            "artifact_bytes": art_bytes,
            "primary_metric": "micro_f1",
            "train_items": len(train_items),
            "preflight": preflight_dict,
        }
        if not promoted:
            payload["candidate_artifact_dir"] = vdir
        if oof_report is not None:
            payload["oof_calibration"] = oof_report.to_dict()
        if distill_report is not None:
            payload["distillation"] = distill_report.to_dict()
        if augment_summary is not None:
            payload["augmentation"] = augment_summary
        if search_summary is not None:
            payload["search"] = search_summary
        if test_eval_block is not None:
            overall = test_eval_block.get("overall") if isinstance(test_eval_block.get("overall"), Mapping) else {}
            deltas = test_eval_block.get("deltas") if isinstance(test_eval_block.get("deltas"), Mapping) else {}
            payload["test_eval"] = test_eval_block
            payload["gates_passed"] = gates_passed
            payload["gate_failures"] = gate_failures
            payload["metrics"] = dict(overall)
            payload["heldout_score"] = overall.get("micro_f1")
            payload["delta_vs_baseline"] = (
                deltas.get("overall_f1_delta") if "overall_f1_delta" in deltas else None
            )
            payload["n_test"] = len(test_items) if test_items is not None else overall.get("n_samples")
            payload["latency_ms_p50"] = overall.get("latency_ms_p50")
            payload["test_sha256"] = preflight.test_sha256

        if args.output:
            Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        cli_output.emit(payload, args)
        return 0 if promoted else 1
    except (PreflightError, TestOnceError) as exc:
        emit_error({"error": str(exc), "kind": "preflight"}, cli_usage.CURRENT_ARGV)
        return 2


def register_train_subcommand(sub: Any) -> Any:
    """register unified hc train subcommand."""
    p = sub.add_parser(
        "train",
        help="validate config, run pre-flight checks, train/distill/calibrate, and evaluate locked test gates.",
    )
    p.add_argument("--config", required=True, help="Path to TOML configuration file.")
    p.add_argument("--classifier", default=None, help="Classifier name in config (omitted only with --validate-only).")
    p.add_argument("--input", default=None, help="training JSONL path.")
    p.add_argument("--val", default=None, help="Optional clean validation JSONL path (used for distillation/search).")
    p.add_argument("--test", default=None, help="Optional locked test JSONL path (single-shot eval after locking thresholds).")
    p.add_argument("--validate-only", action="store_true", help="strictly validate TOML config and exit without training.")
    p.add_argument("--eval-only", action="store_true", help="Evaluate an existing trained artifact on --test or --input.")
    p.add_argument("--profiles", default=None, help="comma-separated profile names for --eval-only.")
    p.add_argument("--group-by", default=None, help="Group field for grouped K-fold OOF calibration and seen/unseen test breakdown.")
    p.add_argument("--folds", type=int, default=5, help="Number of grouped OOF folds (default 5).")
    p.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default 0).")
    p.add_argument("--calibrate-bands", action="store_true", help="calibrate profile threshold bands on out-of-fold scores.")
    p.add_argument("--distill-from", default=None, help="Path to teacher OOF probabilities JSON for KL+CE knowledge distillation.")
    p.add_argument("--baseline", default=None, help="Path to baseline metrics JSON for overall/seen/unseen delta computation.")
    p.add_argument("--test-sha256", default=None, help="Expected SHA-256 hex digest (or 8+ char prefix) of --test.")
    p.add_argument("--hashes-file", default=None, help="JSON file mapping split filenames to locked SHA-256 digests.")
    p.add_argument("--ledger", default=None, help="ledger JSON containing locked test SHA-256 digest.")
    p.add_argument("--test-once-marker", default=None, help="Explicit marker path for the single-shot test_once guard.")
    p.add_argument("--hygiene-pattern", action="append", default=[], help="Forbidden regex pattern for pre-flight hygiene scan (repeatable).")
    p.add_argument("--hygiene-hook", default=None, help="External hygiene check command (receives --input path; non-zero fails closed).")
    p.add_argument("--check-label-leakage", action="store_true", help="Fail closed when label words appear in training text.")
    p.add_argument("--search", action="store_true", help="Run hyperparameter/recipe search before publishing.")
    p.add_argument("--search-strategy", default="monte_carlo", help="search strategy when --search is set (default monte_carlo).")
    p.add_argument("--search-budget", type=int, default=8, help="trial budget when --search is set (default 8).")
    p.add_argument("--search-space", default=None, help="Optional search-space TOML path when --search is set.")
    p.add_argument("--augment", action="store_true", help="generate hard-negative augmentation rows before training.")
    p.add_argument("--augment-count", type=int, default=2, help="augmented rows per label when --augment is set (default 2).")
    p.add_argument("--augment-dry-run", action="store_true", help="Use deterministic dry-run augmenter when --augment is set.")
    p.add_argument("--augment-output", default=None, help="Optional JSONL path to save generated augmentation rows.")
    p.add_argument("--output", default=None, help="Optional path to write full JSON training report.")
    p.set_defaults(func=cmd_train)
    return p