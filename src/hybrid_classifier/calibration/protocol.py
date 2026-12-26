"""probability calibrator protocol and calibration quality metrics (ECE and brier score)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable


@runtime_checkable
class ProbabilityCalibrator(Protocol):
    """strategy interface for post-hoc probability calibration fitted on validation scores."""

    name: str

    def fit(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
    ) -> Any: ...

    def transform_row(self, row_scores: dict[str, float]) -> dict[str, float]: ...

    def transform(self, scores: Sequence[dict[str, float]]) -> list[dict[str, float]]: ...

    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class CalibrationMetrics:
    """summary of probability calibration quality measured on an evaluation split."""

    method: str
    ece: float
    brier_score: float
    n_pairs: int
    ece_before: float | None = None
    brier_before: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "method": self.method,
            "ece": round(float(self.ece), 6),
            "brier_score": round(float(self.brier_score), 6),
            "n_pairs": int(self.n_pairs),
        }
        if self.ece_before is not None:
            out["ece_before"] = round(float(self.ece_before), 6)
        if self.brier_before is not None:
            out["brier_before"] = round(float(self.brier_before), 6)
        return out


def _flatten_pairs(
    scores: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
) -> list[tuple[float, float]]:
    if len(scores) != len(gold_labels):
        raise ValueError("scores and gold_labels must have equal length")
    pairs: list[tuple[float, float]] = []
    for row_scores, gold in zip(scores, gold_labels):
        gold_set = set(gold)
        for label, prob in row_scores.items():
            p = min(max(float(prob), 0.0), 1.0)
            y = 1.0 if label in gold_set else 0.0
            pairs.append((p, y))
    return pairs


def compute_brier_score(
    scores: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
) -> float:
    """compute mean squared error between predicted probabilities and binary targets."""

    pairs = _flatten_pairs(scores, gold_labels)
    if not pairs:
        return 0.0
    total = sum((p - y) ** 2 for p, y in pairs)
    return round(total / len(pairs), 6)


def compute_ece(
    scores: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
    *,
    n_bins: int = 10,
) -> float:
    """compute expected calibration error across uniform probability bins."""

    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    pairs = _flatten_pairs(scores, gold_labels)
    if not pairs:
        return 0.0
    bin_counts = [0] * n_bins
    bin_conf = [0.0] * n_bins
    bin_acc = [0.0] * n_bins
    for p, y in pairs:
        idx = min(n_bins - 1, int(p * n_bins))
        bin_counts[idx] += 1
        bin_conf[idx] += p
        bin_acc[idx] += y
    total = len(pairs)
    ece = 0.0
    for count, conf_sum, acc_sum in zip(bin_counts, bin_conf, bin_acc):
        if count == 0:
            continue
        ece += (count / total) * abs((acc_sum / count) - (conf_sum / count))
    return round(ece, 6)


def compute_calibration_metrics(
    scores: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
    *,
    method: str,
    raw_scores: Sequence[dict[str, float]] | None = None,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """compute ECE and brier score for calibrated probabilities and optional raw baseline."""

    pairs = _flatten_pairs(scores, gold_labels)
    ece = compute_ece(scores, gold_labels, n_bins=n_bins)
    brier = compute_brier_score(scores, gold_labels)
    ece_before: float | None = None
    brier_before: float | None = None
    if raw_scores is not None:
        ece_before = compute_ece(raw_scores, gold_labels, n_bins=n_bins)
        brier_before = compute_brier_score(raw_scores, gold_labels)
    return CalibrationMetrics(
        method=method,
        ece=ece,
        brier_score=brier,
        n_pairs=len(pairs),
        ece_before=ece_before,
        brier_before=brier_before,
    )
