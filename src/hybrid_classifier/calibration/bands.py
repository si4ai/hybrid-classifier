"""Threshold band calibrator for recall, balanced, and precision profiles."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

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


def _stable_rank(key: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def group_kfold_indices(
    groups: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[list[int], list[int]]]:
    """Deterministic group-aware k-fold split of row indices.

    Rows sharing a group key are always assigned to the same validation fold so
    out-of-fold scores do not leak across related items (for example files from
    the same repository). When fewer than 2 distinct groups exist, falls back to
    an item-level split if at least 2 rows exist, or returns an empty list on
    single-row inputs.
    """

    n = len(groups)
    if n < 2 or n_splits < 2:
        return []

    by_group: dict[str, list[int]] = {}
    for idx, grp in enumerate(groups):
        key = grp if grp else f"__row_{idx}"
        by_group.setdefault(key, []).append(idx)

    if len(by_group) < 2:
        # Single-group fallback: split by row index so OOF calibration still works.
        k = min(n_splits, n)
        ordered = sorted(range(n), key=lambda i: _stable_rank(str(i), seed))
        buckets: list[list[int]] = [[] for _ in range(k)]
        for pos, idx in enumerate(ordered):
            buckets[pos % k].append(idx)
    else:
        k = min(n_splits, len(by_group))
        # Greedy bin-packing by descending group size keeps fold sizes balanced.
        ordered_groups = sorted(
            by_group.items(),
            key=lambda kv: (-len(kv[1]), _stable_rank(kv[0], seed)),
        )
        buckets = [[] for _ in range(k)]
        for _, idxs in ordered_groups:
            target = min(range(k), key=lambda b: (len(buckets[b]), b))
            buckets[target].extend(idxs)

    folds: list[tuple[list[int], list[int]]] = []
    all_indices = list(range(n))
    for val_idxs in buckets:
        if not val_idxs:
            continue
        val_set = set(val_idxs)
        train_idxs = [i for i in all_indices if i not in val_set]
        if not train_idxs:
            continue
        folds.append((train_idxs, sorted(val_idxs)))
    return folds


def compute_oof_scores(
    features: Sequence[Sequence[float]],
    label_sets: Sequence[Sequence[str]],
    labels: Sequence[str],
    groups: Sequence[str],
    trainer: Any,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[list[dict[str, float]], int]:
    """Fit trainer out-of-fold by group and return (oof_scores, folds_used).

    Returns ([], 0) when the dataset is too small to build at least 2 valid folds.
    """

    n = len(features)
    if n < 4 or len(label_sets) != n or len(groups) != n:
        return [], 0
    folds = group_kfold_indices(groups, n_splits=n_splits, seed=seed)
    if len(folds) < 2:
        return [], 0

    oof: list[dict[str, float] | None] = [None] * n
    for train_idxs, val_idxs in folds:
        fold_x = [features[i] for i in train_idxs]
        fold_y = [label_sets[i] for i in train_idxs]
        val_x = [features[i] for i in val_idxs]
        fold_head = trainer.fit(fold_x, fold_y, labels)
        val_scores = fold_head.predict_scores(val_x)
        for idx, sc in zip(val_idxs, val_scores):
            oof[idx] = sc

    if any(row is None for row in oof):
        return [], 0
    return [row for row in oof if row is not None], len(folds)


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
        *,
        source_prefix: str = "calibrated",
    ) -> ThresholdBand:
        if len(scores) != len(gold_labels):
            raise ValueError("scores and gold_labels must have equal length")
        if not scores:
            return profile.default_band

        grid = [i / 20.0 for i in range(1, 20)]
        best_thr = 0.5
        best_key: tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1.0)

        for thr in grid:
            prec, rec, f1 = _score_threshold(scores, gold_labels, thr)
            margin = -abs(thr - 0.5)
            if profile.preset == "recall":
                meets = 1.0 if prec >= self.precision_floor else 0.0
                key = (meets, rec, prec, margin)
            elif profile.preset == "precision":
                meets = 1.0 if rec >= self.recall_floor else 0.0
                key = (meets, prec, rec, margin)
            else:
                key = (f1, rec, prec, margin)
            if key > best_key:
                best_key = key
                best_thr = thr

        # Anchor the band so local-only fallback evaluates at best_thr:
        # - gray_fallback == "accept" (recall): local accepts >= low, so anchor low = best_thr.
        # - gray_fallback == "reject" (precision): local accepts >= high, so anchor high = best_thr.
        # - gray_fallback == "undecided" (balanced): local accepts >= high, so anchor high = best_thr.
        width = 2.0 * self.half_band_width
        if profile.gray_fallback == "accept":
            low = max(0.05, min(0.95, round(best_thr, 4)))
            high = min(0.95, round(low + width, 4))
        elif profile.gray_fallback == "reject":
            high = max(0.05, min(0.95, round(best_thr, 4)))
            low = max(0.05, round(high - width, 4))
        else:
            high = max(0.05, min(0.95, round(best_thr, 4)))
            low = max(0.05, round(high - self.half_band_width, 4))
        if low > high:
            low = high = best_thr
        return ThresholdBand(low=low, high=high, source=f"{source_prefix}:{profile.preset}")
