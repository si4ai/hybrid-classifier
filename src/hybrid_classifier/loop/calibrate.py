"""Stage 3: calibrate recall, balanced, and precision operating profiles on TRAIN rows only.

Calibration never reads held-out rows: when a trainer is supplied, bands are tuned on
group-aware out-of-fold (OOF) predictions over train_rows so thresholds reflect realistic
generalization scores rather than overfit in-sample training scores. On tiny datasets or when
no trainer is supplied, calibration falls back safely to in-sample scores.

Precision-vs-recall tradeoff (inherited from BandCalibrator and the built-in presets):
- recall: maximize recall subject to precision >= precision_floor. Prefers false positives
  over false negatives (discovery / agent context). Gray items fall back to accept.
- balanced: maximize F1, weighting false positives and false negatives equally. Gray items
  without a Judge are returned as undecided.
- precision: maximize precision subject to recall >= recall_floor. Prefers false negatives
  over false positives (triggers / wake filters). Gray items fall back to reject.
Floors are the preset floors (defaults precision_floor 0.45, recall_floor 0.60), placeholders
until train-only tuning sets them per classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator, apply_gray_controls, compute_oof_scores
from hybrid_classifier.calibration.protocol import CalibrationMetrics, ProbabilityCalibrator, compute_calibration_metrics
from hybrid_classifier.calibration.strategies import NoopCalibrator, make_calibrator
from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetDefinition
from hybrid_classifier.loop.curate import LabeledRow
from hybrid_classifier.loop.train import Trainer
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.protocols import HeadStrategy
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey


@dataclass(frozen=True)
class ProfileCalibration:
    """Calibrated band for one profile with its explicit FP/FN tradeoff metadata."""

    profile: str
    preset: str
    objective: str
    low: float
    high: float
    preferred_error: str
    gray_fallback: str
    precision_floor: float | None
    recall_floor: float | None
    rationale: str
    calibration_mode: str = "in_sample"
    oof_folds: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "preset": self.preset,
            "objective": self.objective,
            "low": self.low,
            "high": self.high,
            "preferred_error": self.preferred_error,
            "gray_fallback": self.gray_fallback,
            "precision_floor": self.precision_floor,
            "recall_floor": self.recall_floor,
            "rationale": self.rationale,
            "calibration_mode": self.calibration_mode,
            "oof_folds": self.oof_folds,
        }


class CalibrateStage:
    """Tunes each profile's threshold band on train-split OOF scores (with in-sample fallback)."""

    name = "calibrate"

    def __init__(
        self,
        *,
        encoder_key: EncoderKey,
        encoder_cache: EncoderCache,
        presets: Mapping[str, PresetDefinition] | None = None,
        calibrator: BandCalibrator | None = None,
        trainer: Trainer | None = None,
        labels: Sequence[str] | None = None,
        n_folds: int = 5,
        seed: int = 0,
        calibration_method: str = "none",
        calibration_bins: int = 10,
    ) -> None:
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.presets = dict(presets) if presets is not None else dict(BUILTIN_PRESETS)
        self.calibrator = calibrator
        self.trainer = trainer
        self.labels = tuple(labels) if labels is not None else None
        self.n_folds = n_folds
        self.seed = seed
        self.calibration_method = str(calibration_method)
        make_calibrator(self.calibration_method)
        self.calibration_bins = int(calibration_bins)
        self.last_prob_calibrator: ProbabilityCalibrator = NoopCalibrator()
        self.last_calibration_metrics: CalibrationMetrics | None = None

    def run(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        train_rows: Sequence[LabeledRow],
        val_rows: Sequence[LabeledRow] | None = None,
    ) -> tuple[dict[str, OperatingProfile], dict[str, ProfileCalibration]]:
        labels = self.labels or tuple(getattr(head, "labels", ()))

        calibration_mode = "in_sample"
        oof_folds = 0
        raw_scores: list[dict[str, float]] = []
        gold: list[list[str]] = []

        if val_rows:
            val_vecs = self.encoder_cache.encode_items(
                self.encoder_key, [r.item for r in val_rows]
            )
            raw_scores = head.predict_scores(val_vecs)
            gold = [list(r.labels) for r in val_rows]
            calibration_mode = "val"
        else:
            vectors = self.encoder_cache.encode_items(
                self.encoder_key, [r.item for r in train_rows]
            )
            gold = [list(r.labels) for r in train_rows]
            if self.trainer is not None and labels:
                groups = [r.group_key for r in train_rows]
                oof_scores, folds_used = compute_oof_scores(
                    vectors,
                    gold,
                    labels,
                    groups,
                    self.trainer,
                    n_splits=self.n_folds,
                    seed=self.seed,
                )
                if oof_scores and folds_used >= 2:
                    raw_scores = oof_scores
                    calibration_mode = "oof"
                    oof_folds = folds_used
            if not raw_scores:
                raw_scores = head.predict_scores(vectors)

        prob_calibrator: ProbabilityCalibrator = make_calibrator(self.calibration_method)
        if self.calibration_method != "none":
            if calibration_mode in ("val", "oof"):
                prob_calibrator.fit(raw_scores, gold)
            else:
                prob_calibrator = NoopCalibrator()
        scores = prob_calibrator.transform(raw_scores) if prob_calibrator.name != "none" else raw_scores
        self.last_prob_calibrator = prob_calibrator
        self.last_calibration_metrics = compute_calibration_metrics(
            scores,
            gold,
            method=prob_calibrator.name,
            raw_scores=raw_scores,
            n_bins=self.calibration_bins,
        )

        if calibration_mode == "val":
            source_prefix = "calibrated:val"
        elif calibration_mode == "oof":
            source_prefix = "calibrated:oof"
        else:
            source_prefix = "calibrated"

        tuned: dict[str, OperatingProfile] = {}
        report: dict[str, ProfileCalibration] = {}
        for name, prof in profiles.items():
            preset = self.presets.get(prof.preset, BUILTIN_PRESETS["balanced"])
            calibrator = self.calibrator or BandCalibrator(
                precision_floor=preset.precision_floor if preset.precision_floor is not None else 0.45,
                recall_floor=preset.recall_floor if preset.recall_floor is not None else 0.60,
            )
            band = calibrator.calibrate_band(scores, gold, prof, source_prefix=source_prefix)
            band, class_bands = apply_gray_controls(
                scores,
                gold,
                prof,
                band,
                calibrator,
                source_prefix=source_prefix,
            )
            tuned[name] = replace(prof, default_band=band, class_bands=class_bands)
            report[name] = ProfileCalibration(
                profile=name,
                preset=prof.preset,
                objective=preset.objective,
                low=band.low,
                high=band.high,
                preferred_error=prof.preferred_error,
                gray_fallback=prof.gray_fallback,
                precision_floor=preset.precision_floor,
                recall_floor=preset.recall_floor,
                rationale=prof.rationale or preset.rationale,
                calibration_mode=calibration_mode,
                oof_folds=oof_folds,
            )
        return tuned, report
