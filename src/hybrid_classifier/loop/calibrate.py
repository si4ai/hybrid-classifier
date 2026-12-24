"""Stage 4: calibrate recall, balanced, and precision operating profiles on TRAIN rows only.

Calibration never reads held-out rows: the candidate's bands are tuned on the candidate's
training scores, so the held-out gate in stage 5 stays an honest check.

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

from hybrid_classifier.calibration.bands import BandCalibrator
from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetDefinition
from hybrid_classifier.loop.curate import LabeledRow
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
        }


class CalibrateStage:
    """Tunes each profile's threshold band on the candidate head's train-split scores."""

    name = "calibrate"

    def __init__(
        self,
        *,
        encoder_key: EncoderKey,
        encoder_cache: EncoderCache,
        presets: Mapping[str, PresetDefinition] | None = None,
        calibrator: BandCalibrator | None = None,
    ) -> None:
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.presets = dict(presets) if presets is not None else dict(BUILTIN_PRESETS)
        self.calibrator = calibrator

    def run(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        train_rows: Sequence[LabeledRow],
    ) -> tuple[dict[str, OperatingProfile], dict[str, ProfileCalibration]]:
        vectors = self.encoder_cache.encode_items(
            self.encoder_key, [r.item for r in train_rows]
        )
        scores = head.predict_scores(vectors)
        gold = [list(r.labels) for r in train_rows]

        tuned: dict[str, OperatingProfile] = {}
        report: dict[str, ProfileCalibration] = {}
        for name, prof in profiles.items():
            preset = self.presets.get(prof.preset, BUILTIN_PRESETS["balanced"])
            calibrator = self.calibrator or BandCalibrator(
                precision_floor=preset.precision_floor if preset.precision_floor is not None else 0.45,
                recall_floor=preset.recall_floor if preset.recall_floor is not None else 0.60,
            )
            band = calibrator.calibrate_band(scores, gold, prof)
            tuned[name] = replace(prof, default_band=band)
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
            )
        return tuned, report
