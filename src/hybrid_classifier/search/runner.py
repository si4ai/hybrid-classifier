"""parallel trial runner writing env-stamped telemetry bundles (no raw payloads)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import random
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from hybrid_classifier.calibration import (
    BandCalibrator,
    NoopCalibrator,
    compute_calibration_metrics,
    compute_oof_scores,
    make_calibrator,
)
from hybrid_classifier.calibration.bands import apply_gray_controls
from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetDefinition
from hybrid_classifier.config.schema import ClassifierConfig
from hybrid_classifier.encoders.finetune import (
    FineTuneConfig,
    FineTunedEncoder,
    VALID_FINETUNE_STRATEGIES,
)
from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.encoders.onnx_sentence import wants_onnx
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.heads.prototype import PrototypeHead
from hybrid_classifier.loop.curate import CuratedSplit, LabeledRow, adapt_rows
from hybrid_classifier.loop.error_analysis import (
    build_error_signature,
    collect_top_misses,
    strip_error_analysis_text,
)
from hybrid_classifier.calibration.source_thresholds import (
    apply_per_source_bands,
    fit_per_source_bands,
)
from hybrid_classifier.loop.evaluate import gray_zone_rate
from hybrid_classifier.loop.slicing import (
    SliceBreakdown,
    compute_full_recall_precision,
    compute_roc_auc,
    compute_slice_breakdown,
    extract_meta_field,
)
from hybrid_classifier.loop.train import LinearLogisticTrainer, PrototypeTrainer, Trainer
from hybrid_classifier.models import OperatingProfile, Prediction, ThresholdBand
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.protocols import EncoderAdapter, HeadStrategy
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey
from hybrid_classifier.runtime.scorer import SinglePassScorer, compute_eval_metrics
from hybrid_classifier.search.champion import (
    ChampionArtifact,
    FittedCandidate,
    persist_champion,
)
from hybrid_classifier.search.protocol import (
    SearchReport,
    SearchSpace,
    SearchStrategy,
    TrialResult,
    TrialSpec,
)
from hybrid_classifier.search.stats import (
    bootstrap_ci,
    evaluate_promotion,
    select_pareto_frontier,
)
from hybrid_classifier.telemetry.bundles import (
    RunEnvelope,
    default_env_id,
    write_run_bundle,
)


@runtime_checkable
class TrialEvaluator(Protocol):
    """executes one TrialSpec and returns an env-stamped TrialResult."""

    def evaluate(self, spec: TrialSpec) -> TrialResult: ...


def _subsample_rows(rows: Sequence[LabeledRow], fraction: float, seed: int) -> list[LabeledRow]:
    if fraction >= 1.0 or len(rows) <= 2:
        return list(rows)
    rng = random.Random(seed)
    target = max(2, int(round(len(rows) * fraction)))
    target = min(target, len(rows))
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    chosen = sorted(indices[:target])
    return [rows[i] for i in chosen]


def _per_item_f1(
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
    profile: str,
) -> tuple[float, ...]:
    outcomes: list[float] = []
    for pred, gold in zip(predictions, gold_labels):
        pdec = pred.for_profile(profile)
        pred_set = set(pdec.accepted_labels)
        gold_set = set(gold)
        if not pred_set and not gold_set:
            outcomes.append(1.0)
            continue
        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        denom = 2 * tp + fp + fn
        outcomes.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return tuple(outcomes)


def _build_encoder(spec: TrialSpec, default_cfg: ClassifierConfig) -> EncoderAdapter:
    enc = dict(spec.encoder)
    hp = spec.hyperparams
    enc_type = str(enc.get("type", default_cfg.encoder.type))
    dims = int(hp.get("dims", enc.get("dims", default_cfg.encoder.dims)))
    if enc_type == "hash_projection":
        return HashProjectionEncoder(
            encoder_id=str(enc.get("encoder_id", default_cfg.encoder.encoder_id)),
            revision=str(enc.get("revision", default_cfg.encoder.revision)),
            device=str(enc.get("device", default_cfg.encoder.device)),
            dtype=str(enc.get("dtype", default_cfg.encoder.dtype)),
            dims=dims,
        )
    backend = str(enc.get("backend", default_cfg.encoder.backend))
    if wants_onnx(enc_type, backend):
        from dataclasses import replace

        from hybrid_classifier.encoders.onnx_sentence import build_onnx_encoder

        base = default_cfg.encoder
        merged = replace(
            base,
            encoder_id=str(enc.get("encoder_id", base.encoder_id)),
            revision=str(enc.get("revision", base.revision)),
            device=str(enc.get("device", base.device)),
            dtype=str(enc.get("dtype", base.dtype)),
            model_name=str(enc.get("model_name", base.model_name)),
            model_path=str(enc.get("model_path", base.model_path)),
            onnx_path=str(enc.get("onnx_path", base.onnx_path)),
            quantization=str(enc.get("quantization", enc.get("quantize", base.quantization))),
            pooling=str(enc.get("pooling", base.pooling)),
            intra_op_num_threads=int(enc.get("intra_op_num_threads", base.intra_op_num_threads)),
        )
        return build_onnx_encoder(merged, dims=dims)
    if enc_type == "sentence_transformer":
        from hybrid_classifier.encoders.sentence_transformer import SentenceTransformerEncoder

        encoder_id = str(enc.get("encoder_id", default_cfg.encoder.encoder_id))
        model_name = enc.get("model_name") or default_cfg.encoder.model_name or encoder_id
        return SentenceTransformerEncoder(
            str(model_name),
            encoder_id=encoder_id,
            revision=str(enc.get("revision", default_cfg.encoder.revision)),
            device=str(enc.get("device", default_cfg.encoder.device)),
            dtype=str(enc.get("dtype", default_cfg.encoder.dtype)),
            dims=dims,
        )
    if enc_type == "finetuned" or enc_type in VALID_FINETUNE_STRATEGIES:
        strategy = str(enc.get("strategy", default_cfg.encoder.strategy)) if enc_type == "finetuned" else enc_type
        lora_targets = enc.get("lora_target_modules", default_cfg.encoder.lora_target_modules)
        ft_cfg = FineTuneConfig(
            strategy=strategy,
            base_encoder=str(enc.get("base_encoder", default_cfg.encoder.base_encoder)),
            model_name=str(enc.get("model_name", default_cfg.encoder.model_name)),
            encoder_id=str(enc.get("encoder_id", default_cfg.encoder.encoder_id)),
            revision=str(enc.get("revision", default_cfg.encoder.revision)),
            device=str(enc.get("device", default_cfg.encoder.device)),
            dtype=str(enc.get("dtype", default_cfg.encoder.dtype)),
            dims=dims,
            input_dims=int(hp.get("input_dims", enc.get("input_dims", default_cfg.encoder.input_dims))),
            epochs=int(hp.get("finetune_epochs", enc.get("epochs", default_cfg.encoder.epochs))),
            learning_rate=float(hp.get("finetune_lr", enc.get("learning_rate", default_cfg.encoder.learning_rate))),
            l2=float(hp.get("finetune_l2", enc.get("l2", default_cfg.encoder.l2))),
            margin=float(hp.get("margin", enc.get("margin", default_cfg.encoder.margin))),
            pairs_per_example=int(hp.get("pairs_per_example", enc.get("pairs_per_example", default_cfg.encoder.pairs_per_example))),
            lora_r=int(hp.get("lora_r", enc.get("lora_r", default_cfg.encoder.lora_r))),
            lora_alpha=int(hp.get("lora_alpha", enc.get("lora_alpha", default_cfg.encoder.lora_alpha))),
            lora_dropout=float(hp.get("lora_dropout", enc.get("lora_dropout", default_cfg.encoder.lora_dropout))),
            lora_target_modules=tuple(str(m) for m in lora_targets),
            batch_size=int(hp.get("batch_size", enc.get("batch_size", default_cfg.encoder.batch_size))),
            seed=int(enc.get("seed", spec.seed)),
            checkpoint_dir=str(enc.get("checkpoint_dir", default_cfg.encoder.checkpoint_dir)),
        )
        return FineTunedEncoder(ft_cfg)
    raise ValueError(f"unsupported search encoder type {enc_type!r}")


def _build_head(spec: TrialSpec, default_cfg: ClassifierConfig) -> HeadStrategy:
    head = dict(spec.head)
    hp = spec.hyperparams
    head_type = str(head.get("type", default_cfg.head.type))
    if head_type == "linear_logistic":
        return LinearLogisticHead(
            learning_rate=float(hp.get("learning_rate", head.get("learning_rate", default_cfg.head.learning_rate))),
            epochs=int(hp.get("epochs", head.get("epochs", default_cfg.head.epochs))),
            l2=float(hp.get("l2", head.get("l2", default_cfg.head.l2))),
        )
    if head_type == "prototype":
        return PrototypeHead(
            scale=float(hp.get("scale", head.get("scale", 4.0))),
        )
    raise ValueError(f"unsupported search head type {head_type!r}")


def _resolve_profiles(
    spec: TrialSpec,
    default_cfg: ClassifierConfig,
) -> tuple[dict[str, OperatingProfile], str]:
    profiles = dict(default_cfg.profiles)
    profile_name = spec.profile if spec.profile in profiles else default_cfg.default_profile
    base_profile = profiles[profile_name]
    hp = spec.hyperparams
    if "low" in hp or "high" in hp:
        low = float(hp.get("low", base_profile.default_band.low))
        high = float(hp.get("high", base_profile.default_band.high))
        if low > high:
            low, high = high, low
        band = ThresholdBand(
            low=max(0.0, min(1.0, low)),
            high=max(0.0, min(1.0, high)),
            source="search",
        )
        profiles[profile_name] = replace(base_profile, default_band=band)
    return profiles, profile_name


def _tune_calibrated_profiles(
    profiles: dict[str, OperatingProfile],
    cal_scores: Sequence[dict[str, float]],
    cal_gold: Sequence[Sequence[str]],
    *,
    fit_split: str,
    skip_profile: str | None = None,
    presets: Mapping[str, PresetDefinition] | None = None,
) -> dict[str, OperatingProfile]:
    """re-tune profile (low, high) bands on calibrated scores so posteriors stay aligned.

    presets are the loaded catalog presets (TOML [presets.*] overrides merged over
    the built-ins), matching loop.calibrate.CalibrateStage; None uses the built-ins.
    """

    preset_table = presets if presets is not None else BUILTIN_PRESETS
    source_prefix = f"calibrated:{fit_split}"
    tuned: dict[str, OperatingProfile] = {}
    for name, prof in profiles.items():
        if skip_profile is not None and name == skip_profile:
            tuned[name] = prof
            continue
        preset = preset_table.get(prof.preset, BUILTIN_PRESETS["balanced"])
        band_cal = BandCalibrator(
            precision_floor=preset.precision_floor if preset.precision_floor is not None else 0.45,
            recall_floor=preset.recall_floor if preset.recall_floor is not None else 0.60,
        )
        band = band_cal.calibrate_band(cal_scores, cal_gold, prof, source_prefix=source_prefix)
        band, class_bands = apply_gray_controls(
            cal_scores,
            cal_gold,
            prof,
            band,
            band_cal,
            source_prefix=source_prefix,
        )
        tuned[name] = replace(prof, default_band=band, class_bands=class_bands)
    return tuned


def _serialize_tuned_thresholds(
    profiles: dict[str, OperatingProfile],
) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "low": round(float(prof.default_band.low), 6),
            "high": round(float(prof.default_band.high), 6),
            "source": prof.default_band.source,
        }
        for name, prof in sorted(profiles.items())
    }


def _build_trainer_for_spec(spec: TrialSpec, default_cfg: ClassifierConfig) -> Trainer:
    head = dict(spec.head)
    hp = spec.hyperparams
    head_type = str(head.get("type", default_cfg.head.type))
    if head_type == "linear_logistic":
        return LinearLogisticTrainer(
            learning_rate=float(hp.get("learning_rate", head.get("learning_rate", default_cfg.head.learning_rate))),
            epochs=int(hp.get("epochs", head.get("epochs", default_cfg.head.epochs))),
            l2=float(hp.get("l2", head.get("l2", default_cfg.head.l2))),
        )
    if head_type == "prototype":
        return PrototypeTrainer(
            scale=float(hp.get("scale", head.get("scale", 4.0))),
        )
    raise ValueError(f"unsupported search head type {head_type!r}")


class ClassifierTrialEvaluator:
    """trains a candidate recipe on train and evaluates on val (or held-out in 2-way mode)."""

    def __init__(
        self,
        *,
        classifier_cfg: ClassifierConfig,
        split: CuratedSplit,
        env_id: str | None = None,
        host_class: str = "workstation",
        probe_gpu: bool = False,
        judge_unit_cost: float = 0.01,
        confidence_level: float = 0.95,
        bootstrap_resamples: int = 500,
        primary_metric: str = "micro_f1",
        calibration_method: str | None = None,
        calibration_bins: int | None = None,
        top_misses: int = 0,
        target_profile: str | None = None,
        presets: Mapping[str, PresetDefinition] | None = None,
        slice_by: str | None = None,
        baseline_by_slice: Mapping[str, float] | None = None,
        regression_margin: float = 0.0,
    ) -> None:
        self.classifier_cfg = classifier_cfg
        self.split = split
        self.presets: Mapping[str, PresetDefinition] = (
            dict(presets) if presets is not None else dict(BUILTIN_PRESETS)
        )
        self.env_id = env_id or default_env_id()
        self.host_class = host_class
        self.monitor = SystemResourceMonitor(probe_gpu=probe_gpu)
        self.judge_unit_cost = judge_unit_cost
        self.confidence_level = confidence_level
        self.bootstrap_resamples = bootstrap_resamples
        self.primary_metric = primary_metric
        self.calibration_method = (
            str(calibration_method)
            if calibration_method is not None
            else str(classifier_cfg.calibration.method)
        )
        # validate calibration method up front so invalid names fail cleanly.
        make_calibrator(self.calibration_method)
        self.calibration_bins = (
            int(calibration_bins)
            if calibration_bins is not None
            else int(classifier_cfg.calibration.bins)
        )
        self.top_misses = max(0, int(top_misses))
        if target_profile is not None and target_profile not in classifier_cfg.profiles:
            raise ValueError(
                f"unknown target profile {target_profile!r}; available: {sorted(classifier_cfg.profiles)}"
            )
        self.target_profile = target_profile
        self.slice_by = str(slice_by).strip() if slice_by else None
        self.baseline_by_slice: dict[str, float] | None = (
            {str(k): float(v) for k, v in baseline_by_slice.items()}
            if baseline_by_slice is not None
            else None
        )
        self.regression_margin = max(0.0, float(regression_margin))
        self.last_slice_breakdown: SliceBreakdown | None = None
        self.split_mode = "train_val_test" if split.has_val else "train_heldout"
        self._encoder_cache = EncoderCache(max_batch_size=64, embedding_cache=True)
        from hybrid_classifier.runtime.catalog import _build_feature_adapter

        self._feature_adapter = _build_feature_adapter(classifier_cfg.features)
        # adapt once per evaluator so every trial encodes the same text hc predict serves.
        self._adapted_train = adapt_rows(self._feature_adapter, split.train)
        self._adapted_val = adapt_rows(self._feature_adapter, split.val) if split.has_val else []
        self._adapted_heldout = adapt_rows(self._feature_adapter, split.heldout)
        self._raw_val = list(split.val) if split.has_val else []
        self._raw_heldout = list(split.heldout)
        # per-item outcomes of the last 3-way test evaluation, used to gate
        # promotion on held-out test instead of validation.
        self.last_test_outcomes: tuple[float, ...] = ()

    def _fit_candidate(
        self,
        spec: TrialSpec,
    ) -> tuple[EncoderKey, HeadStrategy, dict[str, OperatingProfile], str, Any, str]:
        train_rows = _subsample_rows(self._adapted_train, spec.data_fraction, spec.seed)
        encoder = _build_encoder(spec, self.classifier_cfg)
        head = _build_head(spec, self.classifier_cfg)
        profiles, profile_name = _resolve_profiles(spec, self.classifier_cfg)

        cache = self._encoder_cache
        if isinstance(encoder, FineTunedEncoder):
            encoder.fit(
                [r.item.text for r in train_rows],
                [list(r.labels) for r in train_rows],
                self.classifier_cfg.labels,
            )
            enc_key: EncoderKey = (
                f"{encoder.encoder_id}:{encoder.dims}:{spec.trial_id}",
                encoder.revision,
                encoder.device,
                encoder.dtype,
            )
        else:
            enc_key = (
                f"{encoder.encoder_id}:{encoder.dims}",
                encoder.revision,
                encoder.device,
                encoder.dtype,
            )
        cache.acquire(enc_key, lambda: encoder)

        train_vecs = cache.encode_items(enc_key, [r.item for r in train_rows])
        train_gold = [list(r.labels) for r in train_rows]
        head.fit(train_vecs, train_gold, self.classifier_cfg.labels)

        calibrator = make_calibrator(self.calibration_method)
        fit_split = "none"
        cal_fit_raw: list[dict[str, float]] = []
        cal_fit_gold: list[list[str]] = []
        if self.calibration_method != "none":
            if self.split.has_val:
                val_vecs = cache.encode_items(enc_key, [r.item for r in self._adapted_val])
                val_raw = head.predict_scores(val_vecs)
                val_gold = [list(r.labels) for r in self._adapted_val]
                calibrator.fit(val_raw, val_gold)
                fit_split = "val"
                cal_fit_raw = val_raw
                cal_fit_gold = val_gold
            else:
                trainer = _build_trainer_for_spec(spec, self.classifier_cfg)
                oof_scores, folds_used = compute_oof_scores(
                    train_vecs,
                    train_gold,
                    self.classifier_cfg.labels,
                    [r.group_key for r in train_rows],
                    trainer,
                    n_splits=5,
                    seed=spec.seed,
                )
                if oof_scores and folds_used >= 2:
                    calibrator.fit(oof_scores, train_gold)
                    fit_split = "train_oof"
                    cal_fit_raw = oof_scores
                    cal_fit_gold = train_gold
                else:
                    calibrator = NoopCalibrator()
                    fit_split = "none_fallback"
        band_scores: list[dict[str, float]] | None = None
        band_gold: list[list[str]] = []
        band_split = fit_split
        if calibrator.name != "none" and cal_fit_raw:
            band_scores = calibrator.transform(cal_fit_raw)
            band_gold = cal_fit_gold
        elif self.calibration_method == "none":
            # --calibration none skips probability calibration only; bands are
            # still tuned on the same fit split (val, else train OOF, else
            # in-sample train) instead of leaving the raw config bands.
            band_scores, band_gold, band_split = self._band_fit_scores(
                spec, cache, enc_key, head, train_rows, train_vecs, train_gold
            )
        if band_scores:
            explicit_band = "low" in spec.hyperparams or "high" in spec.hyperparams
            profiles = _tune_calibrated_profiles(
                profiles,
                band_scores,
                band_gold,
                fit_split=band_split,
                skip_profile=profile_name if explicit_band else None,
                presets=self.presets,
            )
        operating_profile = (
            self.target_profile
            if (self.target_profile is not None and self.target_profile in profiles)
            else profile_name
        )
        return enc_key, head, profiles, operating_profile, calibrator, fit_split

    def _band_fit_scores(
        self,
        spec: TrialSpec,
        cache: EncoderCache,
        enc_key: EncoderKey,
        head: HeadStrategy,
        train_rows: Sequence[LabeledRow],
        train_vecs: Any,
        train_gold: Sequence[list[str]],
    ) -> tuple[list[dict[str, float]], list[list[str]], str]:
        """raw scores for band tuning when probability calibration is off."""

        if self.split.has_val:
            val_vecs = cache.encode_items(enc_key, [r.item for r in self._adapted_val])
            return (
                head.predict_scores(val_vecs),
                [list(r.labels) for r in self._adapted_val],
                "val",
            )
        trainer = _build_trainer_for_spec(spec, self.classifier_cfg)
        oof_scores, folds_used = compute_oof_scores(
            train_vecs,
            train_gold,
            self.classifier_cfg.labels,
            [r.group_key for r in train_rows],
            trainer,
            n_splits=5,
            seed=spec.seed,
        )
        if oof_scores and folds_used >= 2:
            return list(oof_scores), [list(g) for g in train_gold], "train_oof"
        return head.predict_scores(train_vecs), [list(g) for g in train_gold], "train"

    def fit_champion(self, spec: TrialSpec) -> FittedCandidate:
        """refit one recipe exactly as its trial did, keeping the encoder for persistence."""

        enc_key, head, profiles, profile_name, calibrator, fit_split = self._fit_candidate(spec)
        encoder = self._encoder_cache.get_encoder(enc_key)
        return FittedCandidate(
            encoder=encoder,
            head=head,
            profiles=profiles,
            profile_name=profile_name,
            calibrator=calibrator,
            fit_split=fit_split,
        )

    def evaluate(self, spec: TrialSpec) -> TrialResult:
        eval_rows = list(self._adapted_val) if self.split.has_val else list(self._adapted_heldout)
        eval_split = "val" if self.split.has_val else "heldout"

        enc_key, head, profiles, profile_name, calibrator, fit_split = self._fit_candidate(spec)
        cache = self._encoder_cache

        eval_vecs = cache.encode_items(enc_key, [r.item for r in eval_rows])
        raw_scores = head.predict_scores(eval_vecs)

        scorer = SinglePassScorer(
            classifier=self.classifier_cfg.name,
            encoder_key=enc_key,
            encoder_cache=cache,
            head=head,
            profiles=profiles,
            default_profile=profile_name,
            judge=None,
            escalation_mode="off",
            calibrator=calibrator if calibrator.name != "none" else None,
        )
        active_profiles = tuple(
            p
            for p in dict.fromkeys((profile_name, *self.classifier_cfg.active_profiles, *profiles.keys()))
            if p in profiles
        )
        t0 = time.perf_counter()
        preds = scorer.score_items(
            [r.item for r in eval_rows],
            profiles=active_profiles,
            allow_judge=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = elapsed_ms / max(1, len(eval_rows))

        gold = [list(r.labels) for r in eval_rows]
        profile_metrics: dict[str, dict[str, float]] = {}
        ev = None
        gzr = 0.0
        for p_name in active_profiles:
            p_ev = compute_eval_metrics(
                classifier=self.classifier_cfg.name,
                profile=p_name,
                labels=self.classifier_cfg.labels,
                predictions=preds,
                gold_labels=gold,
            )
            p_gzr = gray_zone_rate(preds, p_name)
            profile_metrics[p_name] = {
                "precision": float(p_ev.precision),
                "recall": float(p_ev.recall),
                "micro_f1": float(p_ev.micro_f1),
                "macro_f1": float(p_ev.macro_f1),
                "gray_zone_rate": float(p_gzr),
            }
            if p_name == profile_name:
                ev = p_ev
                gzr = p_gzr
        assert ev is not None
        judge_cost = gzr * self.judge_unit_cost
        outcomes = _per_item_f1(preds, gold, profile_name)
        cal_metrics = compute_calibration_metrics(
            [p.scores for p in preds],
            gold,
            method=calibrator.name,
            raw_scores=raw_scores,
            n_bins=self.calibration_bins,
        )
        err_sig = build_error_signature(
            eval_rows,
            preds,
            gold,
            profile_name=profile_name,
            labels=self.classifier_cfg.labels,
            split=eval_split,
        )

        item_ci = bootstrap_ci(
            outcomes,
            confidence_level=self.confidence_level,
            resamples=self.bootstrap_resamples,
            seed=spec.seed,
            metric="item_f1",
        )
        roc_auc = compute_roc_auc([p.scores for p in preds], gold, self.classifier_cfg.labels)
        full_recall_precision = compute_full_recall_precision(
            [p.scores for p in preds], gold, self.classifier_cfg.labels
        )
        # anchor primary metric CI around the evaluated point estimate using bootstrap half-width.
        metric_lookup = {
            "precision": float(ev.precision),
            "recall": float(ev.recall),
            "micro_f1": float(ev.micro_f1),
            "macro_f1": float(ev.macro_f1),
            "roc_auc": float(roc_auc),
            "full_recall_precision": float(full_recall_precision),
            "gray_zone_rate": float(gzr),
            "latency_ms": float(latency_ms),
            "judge_cost": float(judge_cost),
            "ece": float(cal_metrics.ece),
            "brier_score": float(cal_metrics.brier_score),
        }
        primary_val = float(metric_lookup.get(self.primary_metric, ev.micro_f1))
        half_lo = max(0.0, item_ci.estimate - item_ci.lower)
        half_hi = max(0.0, item_ci.upper - item_ci.estimate)
        primary_ci = replace(
            item_ci,
            metric=self.primary_metric,
            estimate=primary_val,
            lower=max(0.0, primary_val - half_lo),
            upper=min(1.0, primary_val + half_hi),
        )

        snap = asdict(
            self.monitor.snapshot(stage="search_trial", classifier=self.classifier_cfg.name)
        )
        metrics = {
            "precision": float(ev.precision),
            "recall": float(ev.recall),
            "micro_f1": float(ev.micro_f1),
            "macro_f1": float(ev.macro_f1),
            "item_f1": float(item_ci.estimate),
            "latency_ms": float(latency_ms),
            "gray_zone_rate": float(gzr),
            "judge_cost": float(judge_cost),
            "ece": float(cal_metrics.ece),
            "brier_score": float(cal_metrics.brier_score),
            "roc_auc": float(roc_auc),
            "full_recall_precision": float(full_recall_precision),
        }
        tuned_thresholds = _serialize_tuned_thresholds(profiles)
        cal_info = {
            **cal_metrics.to_dict(),
            "fit_split": fit_split,
            "params": calibrator.to_dict(),
            "tuned_thresholds": tuned_thresholds,
        }
        return TrialResult(
            trial_id=spec.trial_id,
            config_key=spec.config_key,
            env_id=self.env_id,
            host_class=self.host_class,
            rung=spec.rung,
            data_fraction=spec.data_fraction,
            status="ok",
            metrics=metrics,
            ci={"item_f1": item_ci, self.primary_metric: primary_ci},
            per_item_outcomes=outcomes,
            resource_snapshot=snap,
            spec=spec.to_dict(),
            error=None,
            calibration=cal_info,
            error_signature=err_sig,
            profile_metrics=profile_metrics,
        )

    def evaluate_selected(
        self,
        spec: TrialSpec,
        *,
        top_misses: int | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """evaluate the selected winner on untouched test (3-way) and collect top misses."""

        k = self.top_misses if top_misses is None else max(0, int(top_misses))
        if not self.split.has_val and k <= 0 and not self.slice_by:
            return None, None

        enc_key, head, profiles, profile_name, calibrator, fit_split = self._fit_candidate(spec)
        cache = self._encoder_cache
        target_rows = list(self._adapted_heldout)
        raw_rows = list(self._raw_heldout)
        split_label = "test" if self.split.has_val else "heldout"

        vecs = cache.encode_items(enc_key, [r.item for r in target_rows])
        raw_scores = head.predict_scores(vecs)
        scorer = SinglePassScorer(
            classifier=self.classifier_cfg.name,
            encoder_key=enc_key,
            encoder_cache=cache,
            head=head,
            profiles=profiles,
            default_profile=profile_name,
            judge=None,
            escalation_mode="off",
            calibrator=calibrator if calibrator.name != "none" else None,
        )
        active_profiles = tuple(
            p
            for p in dict.fromkeys((profile_name, *self.classifier_cfg.active_profiles, *profiles.keys()))
            if p in profiles
        )
        preds = scorer.score_items(
            [r.item for r in target_rows],
            profiles=active_profiles,
            allow_judge=False,
        )
        gold = [list(r.labels) for r in target_rows]
        self.last_test_outcomes = ()

        error_analysis_dict: dict[str, Any] | None = None
        if k > 0:
            ea = collect_top_misses(
                raw_rows,
                preds,
                gold,
                profile_name=profile_name,
                operating_profile=profiles.get(profile_name),
                split=split_label,
                top_k=k,
                include_text=bool(self.classifier_cfg.features.include_text),
            )
            error_analysis_dict = ea.to_dict()

        self.last_slice_breakdown = None
        if self.slice_by:
            self.last_slice_breakdown = compute_slice_breakdown(
                classifier=self.classifier_cfg.name,
                profile=profile_name,
                labels=self.classifier_cfg.labels,
                items=[r.item for r in raw_rows],
                predictions=preds,
                gold_labels=gold,
                slice_by=self.slice_by,
                baseline_by_slice=self.baseline_by_slice,
                regression_margin=self.regression_margin,
            )

        if not self.split.has_val:
            return None, error_analysis_dict

        profile_metrics: dict[str, dict[str, float]] = {}
        ev = None
        gzr = 0.0
        for p_name in active_profiles:
            p_ev = compute_eval_metrics(
                classifier=self.classifier_cfg.name,
                profile=p_name,
                labels=self.classifier_cfg.labels,
                predictions=preds,
                gold_labels=gold,
            )
            p_gzr = gray_zone_rate(preds, p_name)
            profile_metrics[p_name] = {
                "precision": round(float(p_ev.precision), 6),
                "recall": round(float(p_ev.recall), 6),
                "micro_f1": round(float(p_ev.micro_f1), 6),
                "macro_f1": round(float(p_ev.macro_f1), 6),
                "gray_zone_rate": round(float(p_gzr), 6),
            }
            if p_name == profile_name:
                ev = p_ev
                gzr = p_gzr
        assert ev is not None
        self.last_test_outcomes = _per_item_f1(preds, gold, profile_name)
        cal_metrics = compute_calibration_metrics(
            [p.scores for p in preds],
            gold,
            method=calibrator.name,
            raw_scores=raw_scores,
            n_bins=self.calibration_bins,
        )
        tuned_thresholds = _serialize_tuned_thresholds(profiles)
        test_eval: dict[str, Any] = {
            "trial_id": spec.trial_id,
            "config_key": spec.config_key,
            "split": "test",
            "n_items": len(target_rows),
            "profile": profile_name,
            "thresholds": tuned_thresholds.get(profile_name, {}),
            "metrics": {
                "precision": round(float(ev.precision), 6),
                "recall": round(float(ev.recall), 6),
                "micro_f1": round(float(ev.micro_f1), 6),
                "macro_f1": round(float(ev.macro_f1), 6),
                "gray_zone_rate": round(float(gzr), 6),
                "ece": round(float(cal_metrics.ece), 6),
                "brier_score": round(float(cal_metrics.brier_score), 6),
                "roc_auc": round(
                    float(
                        compute_roc_auc([p.scores for p in preds], gold, self.classifier_cfg.labels)
                    ),
                    6,
                ),
                "full_recall_precision": round(
                    float(
                        compute_full_recall_precision(
                            [p.scores for p in preds], gold, self.classifier_cfg.labels
                        )
                    ),
                    6,
                ),
            },
            "profile_metrics": profile_metrics,
            "calibration": {
                **cal_metrics.to_dict(),
                "fit_split": fit_split,
                "params": calibrator.to_dict(),
                "tuned_thresholds": tuned_thresholds,
            },
        }
        if self.last_slice_breakdown is not None:
            test_eval["slice_breakdown"] = self.last_slice_breakdown.to_dict()
        return test_eval, error_analysis_dict


def _operating_preferred_error(evaluator: Any) -> str:
    """preferred_error of the classifier's configured operating (default) profile.

    recall profiles prefer false positives (recall-biased), precision profiles
    prefer false negatives (precision-biased), balanced profiles are equal.
    Evaluators without a classifier config keep the historical precision-biased gate.
    """

    cfg = getattr(evaluator, "classifier_cfg", None)
    if cfg is None:
        return "false_negative"
    prof = cfg.profiles.get(cfg.default_profile)
    if prof is None:
        return "false_negative"
    return str(prof.preferred_error)


def _heldout_gate_challenger(
    challenger: TrialResult,
    test_evaluation: Mapping[str, Any],
    test_outcomes: Sequence[float],
    *,
    metric: str,
    confidence_level: float,
    resamples: int,
    seed: int,
) -> TrialResult:
    """copy of the winning trial whose gate metric, CI, and outcomes come from held-out test.

    The CI is anchored on the held-out point estimate with the bootstrap
    half-width of the held-out per-item F1, the same construction trials use.
    """

    test_metrics = dict(test_evaluation.get("metrics", {}))
    value = float(test_metrics.get(metric, test_metrics.get("micro_f1", 0.0)))
    outcomes = tuple(float(x) for x in test_outcomes)
    metrics = dict(challenger.metrics)
    metrics[metric] = value
    ci = dict(challenger.ci)
    if outcomes:
        item_ci = bootstrap_ci(
            outcomes,
            confidence_level=confidence_level,
            resamples=resamples,
            seed=seed,
            metric="item_f1",
        )
        half_lo = max(0.0, item_ci.estimate - item_ci.lower)
        half_hi = max(0.0, item_ci.upper - item_ci.estimate)
        ci[metric] = replace(
            item_ci,
            metric=metric,
            estimate=value,
            lower=max(0.0, value - half_lo),
            upper=min(1.0, value + half_hi),
        )
    else:
        ci.pop(metric, None)
    return replace(challenger, metrics=metrics, ci=ci, per_item_outcomes=outcomes)


class ParallelSearchRunner:
    """executes search strategies in parallel under a strict max_workers cap."""

    def __init__(
        self,
        *,
        evaluator: TrialEvaluator,
        max_workers: int = 4,
        max_workers_cap: int = 4,
        env_id: str | None = None,
        host_class: str = "workstation",
        probe_gpu: bool = False,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if max_workers_cap < 1:
            raise ValueError("max_workers_cap must be >= 1")
        self.evaluator = evaluator
        self.effective_workers = min(max_workers, max_workers_cap)
        self.env_id = env_id or default_env_id()
        self.host_class = host_class
        self.monitor = SystemResourceMonitor(probe_gpu=probe_gpu)

    def _run_batch(
        self,
        specs: Sequence[TrialSpec],
        *,
        done_before: int = 0,
        planned_total: int | None = None,
    ) -> list[TrialResult]:
        if not specs:
            return []
        from hybrid_classifier.dashboard.recorder import report_progress

        results: list[TrialResult] = []
        with ThreadPoolExecutor(max_workers=self.effective_workers) as pool:
            future_map = {pool.submit(self.evaluator.evaluate, s): s for s in specs}
            for fut in as_completed(future_map):
                spec = future_map[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:  # pragma: no cover - defensive failure capture
                    results.append(
                        TrialResult(
                            trial_id=spec.trial_id,
                            config_key=spec.config_key,
                            env_id=self.env_id,
                            host_class=self.host_class,
                            rung=spec.rung,
                            data_fraction=spec.data_fraction,
                            status="failed",
                            spec=spec.to_dict(),
                            error=str(exc),
                        )
                    )
                done = done_before + len(results)
                total = max(planned_total or 0, done)
                report_progress(
                    stage=f"trial {done}/{total}",
                    progress_pct=round(100.0 * done / total, 3) if total else None,
                    stage_detail=f"rung {spec.rung} trial {spec.trial_id} finished",
                )
        results.sort(key=lambda r: (r.rung, r.trial_id))
        return results

    def run(
        self,
        space: SearchSpace,
        strategy: SearchStrategy,
        *,
        max_trials: int,
        seed: int = 0,
        incumbent: TrialResult | None = None,
        out_bundle: str | Path | None = None,
        artifact_dir: str | Path | None = None,
    ) -> SearchReport:
        all_results: list[TrialResult] = []
        specs_by_id: dict[str, TrialSpec] = {}
        batch = strategy.plan(space, max_trials=max_trials, seed=seed)
        while batch:
            for sp in batch:
                specs_by_id[sp.trial_id] = sp
            rung_results = self._run_batch(
                batch,
                done_before=len(all_results),
                planned_total=max(max_trials, len(all_results) + len(batch)),
            )
            all_results.extend(rung_results)
            batch = strategy.next_rung(space, all_results, seed=seed)

        all_results.sort(key=lambda r: (r.rung, r.trial_id))
        completed = [r for r in all_results if r.status == "ok"]
        failed = [r for r in all_results if r.status != "ok"]

        # evaluate pareto frontier on highest-fidelity rung achieved by completed trials.
        if completed:
            top_rung = max(r.rung for r in completed)
            final_pool = [r for r in completed if r.rung == top_rung]
        else:
            final_pool = []

        pareto_points = select_pareto_frontier(final_pool, space.objectives)
        frontier_only = [p for p in pareto_points if p.is_frontier]

        promotion = None
        best_challenger: TrialResult | None = None
        if completed:
            # the reported best trial is the completed trial with the best primary
            # objective at any rung (for halving, an earlier rung can score higher
            # than the final rung). gate that trial so the promotion delta matches it.
            primary = space.objectives[0]
            scored = [r for r in completed if primary.metric in r.metrics]

            def _best_key(r: TrialResult) -> tuple[float, int, str]:
                val = float(r.metrics[primary.metric])
                ordered = -val if primary.direction == "max" else val
                return (ordered, -r.rung, r.trial_id)

            if scored:
                best_challenger = min(scored, key=_best_key)
                preferred_error = _operating_preferred_error(self.evaluator)
                promotion = evaluate_promotion(
                    best_challenger,
                    incumbent,
                    metric=primary.metric,
                    margin=space.promotion_margin,
                    confidence_level=space.confidence_level,
                    resamples=space.bootstrap_resamples,
                    seed=seed,
                    preferred_error=preferred_error,
                )

        test_evaluation: dict[str, Any] | None = None
        error_analysis: dict[str, Any] | None = None
        winner_spec = (
            specs_by_id.get(best_challenger.trial_id) if best_challenger is not None else None
        )
        if (
            best_challenger is not None
            and best_challenger.trial_id in specs_by_id
            and hasattr(self.evaluator, "evaluate_selected")
        ):
            test_evaluation, error_analysis = self.evaluator.evaluate_selected(
                specs_by_id[best_challenger.trial_id]
            )

        promotion_split = "val" if str(getattr(self.evaluator, "split_mode", "")) == "train_val_test" else "heldout"
        if (
            promotion is not None
            and best_challenger is not None
            and test_evaluation is not None
            and promotion_split == "val"
        ):
            # 3-way split: trials rank on val, so gate promotion on the winner's
            # untouched held-out test metrics instead of its validation metrics.
            gate_challenger = _heldout_gate_challenger(
                best_challenger,
                test_evaluation,
                getattr(self.evaluator, "last_test_outcomes", ()),
                metric=space.objectives[0].metric,
                confidence_level=space.confidence_level,
                resamples=space.bootstrap_resamples,
                seed=seed,
            )
            gate_incumbent = incumbent
            if (
                incumbent is not None
                and incumbent.trial_id in specs_by_id
                and hasattr(self.evaluator, "evaluate_selected")
            ):
                # score the incumbent on the same held-out test rows as the winner.
                inc_test, _ = self.evaluator.evaluate_selected(
                    specs_by_id[incumbent.trial_id], top_misses=0
                )
                if inc_test is not None:
                    gate_incumbent = _heldout_gate_challenger(
                        incumbent,
                        inc_test,
                        getattr(self.evaluator, "last_test_outcomes", ()),
                        metric=space.objectives[0].metric,
                        confidence_level=space.confidence_level,
                        resamples=space.bootstrap_resamples,
                        seed=seed,
                    )
            heldout_decision = evaluate_promotion(
                gate_challenger,
                gate_incumbent,
                metric=space.objectives[0].metric,
                margin=space.promotion_margin,
                confidence_level=space.confidence_level,
                resamples=space.bootstrap_resamples,
                seed=seed,
                preferred_error=_operating_preferred_error(self.evaluator),
            )
            promotion = replace(
                heldout_decision,
                reason=f"{heldout_decision.reason} (gate split: held-out test)",
            )
            promotion_split = "test"

        champion: ChampionArtifact | None = None
        if (
            artifact_dir is not None
            and best_challenger is not None
            and winner_spec is not None
            and hasattr(self.evaluator, "fit_champion")
        ):
            champion = persist_champion(
                artifact_dir=artifact_dir,
                classifier=space.classifier,
                spec=winner_spec,
                fitted=self.evaluator.fit_champion(winner_spec),
                seed=seed,
            )

        split_mode = str(getattr(self.evaluator, "split_mode", "train_heldout"))
        cal_method = str(getattr(self.evaluator, "calibration_method", "none"))
        split_obj = getattr(self.evaluator, "split", None)
        n_train = len(split_obj.train) if split_obj is not None else None
        n_val = len(split_obj.val) if split_obj is not None else None
        n_test = len(split_obj.heldout) if split_obj is not None else None
        n_deduped = int(split_obj.dropped_duplicates) if split_obj is not None else None

        run_snap = asdict(
            self.monitor.snapshot(stage="search_complete", classifier=space.classifier)
        )
        report = SearchReport(
            strategy=strategy.name,
            classifier=space.classifier,
            env_id=self.env_id,
            host_class=self.host_class,
            seed=seed,
            total_trials=len(all_results),
            completed_trials=len(completed),
            failed_trials=len(failed),
            trials=tuple(all_results),
            pareto_frontier=tuple(frontier_only),
            promotion=promotion,
            resource_snapshot=run_snap,
            split_mode=split_mode,
            calibration_method=cal_method,
            test_evaluation=test_evaluation,
            error_analysis=error_analysis,
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
            n_deduped=n_deduped,
            champion_artifact=champion.to_dict() if champion is not None else None,
            promotion_split=promotion_split if promotion is not None else None,
            slice_breakdown=(
                self.evaluator.last_slice_breakdown.to_dict()
                if getattr(self.evaluator, "last_slice_breakdown", None) is not None
                else None
            ),
        )

        # shadow-only hc_warm_start_selector observation (on by default; HC_META_SHADOW_LOG=off opts out);
        # read-only, never raises, and never changes trial order or the report.
        try:
            from hybrid_classifier.meta.shadow import observe_warm_start_search, shadow_enabled

            if shadow_enabled():
                observe_warm_start_search(
                    space.classifier,
                    report.trials,
                    split_obj.train if split_obj is not None else None,
                    env_id=self.env_id,
                    task=getattr(getattr(self.evaluator, "classifier_cfg", None), "task", None),
                )
        except Exception:
            pass

        if out_bundle is not None:
            envelope = RunEnvelope(
                env_id=self.env_id,
                config_hash=space.canonical_hash(),
            )
            summary: dict[str, Any] = {
                "bundle_kind": "search_trials",
                "strategy": strategy.name,
                "classifier": space.classifier,
                "env_id": self.env_id,
                "host_class": self.host_class,
                "seed": seed,
                "split_mode": split_mode,
                "calibration_method": cal_method,
                "effective_workers": self.effective_workers,
                "total_trials": report.total_trials,
                "completed_trials": report.completed_trials,
                "failed_trials": report.failed_trials,
                "objectives": [o.to_dict() for o in space.objectives],
                "promotion_margin": space.promotion_margin,
                "pareto_frontier": [p.to_dict() for p in report.pareto_frontier],
                "promotion": report.promotion.to_dict() if report.promotion is not None else None,
                "resource_snapshot": run_snap,
                "protocol_violations": {},
            }
            if n_train is not None:
                summary["n_train"] = n_train
            if n_val is not None:
                summary["n_val"] = n_val
            if n_test is not None:
                summary["n_test"] = n_test
            if n_deduped is not None:
                summary["n_deduped"] = n_deduped
            if test_evaluation is not None:
                summary["test_evaluation"] = dict(test_evaluation)
            if champion is not None:
                summary["champion_artifact"] = champion.to_dict()
            if report.promotion_split is not None:
                summary["promotion_split"] = report.promotion_split
            if error_analysis is not None:
                # telemetry bundles never store raw text snippets.
                summary["error_analysis"] = strip_error_analysis_text(error_analysis)
            write_run_bundle(
                out_bundle,
                envelope=envelope,
                summary=summary,
                records=[t.to_telemetry_record() for t in all_results],
            )
        return report
