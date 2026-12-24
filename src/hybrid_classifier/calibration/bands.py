"""Threshold band calibrator for recall, balanced, and precision profiles."""

from __future__ import annotations

from typing import Sequence

from hybrid_classifier.models import OperatingProfile, ThresholdBand


def _score_threshold(
    scores: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
    threshold: float,
) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for row_scores, gold in zip(scores, gold_labels):
        gold_set = set(gold)
        for label, prob in row_scores.items():
            pred = prob >= threshold
            actual = label in gold_set
            if pred and actual:
                tp += 1
            elif pred and not actual:
                fp += 1
            elif not pred and actual:
                fn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


class BandCalibrator:
    """Tunes dual-band (low, high) thresholds on train-only out-of-fold scores.

    Precision vs recall tradeoff policy:
    - recall: maximize recall subject to precision >= precision_floor (prefers FP over FN).
    - balanced: maximize F1 (weights FP and FN equally).
    - precision: maximize precision subject to recall >= recall_floor (prefers FN over FP).
    """

    def __init__(
        self,
        *,
        precision_floor: float = 0.45,
        recall_floor: float = 0.60,
        half_band_width: float = 0.10,
    ) -> None:
        self.precision_floor = precision_floor
        self.recall_floor = recall_floor
        self.half_band_width = half_band_width

    def calibrate_band(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
        profile: OperatingProfile,
    ) -> ThresholdBand:
        if len(scores) != len(gold_labels):
            raise ValueError("scores and gold_labels must have equal length")
        if not scores:
            return profile.default_band

        grid = [i / 20.0 for i in range(1, 20)]
        best_thr = 0.5
        best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)

        for thr in grid:
            prec, rec, f1 = _score_threshold(scores, gold_labels, thr)
            if profile.preset == "recall":
                meets = 1.0 if prec >= self.precision_floor else 0.0
                key = (meets, rec, prec)
            elif profile.preset == "precision":
                meets = 1.0 if rec >= self.recall_floor else 0.0
                key = (meets, prec, rec)
            else:
                key = (f1, rec, prec)
            if key > best_key:
                best_key = key
                best_thr = thr

        low = max(0.05, round(best_thr - self.half_band_width, 4))
        high = min(0.95, round(best_thr + self.half_band_width, 4))
        if low > high:
            low = high = best_thr
        return ThresholdBand(low=low, high=high, source=f"calibrated:{profile.preset}")
