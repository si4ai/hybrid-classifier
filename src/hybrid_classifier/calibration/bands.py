"""Threshold band calibrator for recall, balanced, and precision profiles."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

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

    def _objective_key(
        self,
        preset: str,
        thr: float,
        prec: float,
        rec: float,
        f1: float,
    ) -> tuple[float, float, float, float]:
        margin = -abs(thr - 0.5)
        if preset == "recall":
            meets = 1.0 if prec >= self.precision_floor else 0.0
            return (meets, rec, prec, margin)
        if preset == "precision":
            meets = 1.0 if rec >= self.recall_floor else 0.0
            return (meets, prec, rec, margin)
        return (f1, rec, prec, margin)

    def _best_threshold(
        self,
        preset: str,
        candidates: Sequence[float],
        metrics: Mapping[float, tuple[float, float, float]],
    ) -> float:
        best_thr = 0.5
        best_key: tuple[float, float, float, float] = (-1.0, -1.0, -1.0, -1.0)
        for thr in candidates:
            prec, rec, f1 = metrics[thr]
            key = self._objective_key(preset, thr, prec, rec, f1)
            if key > best_key:
                best_key = key
                best_thr = thr
        return best_thr

    def _select_threshold(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
        preset: str,
    ) -> float:
        """pick the decision threshold for one preset, ordered against balanced.

        precision vs recall tradeoff:
        - balanced maximizes f1 and is the reference operating point.
        - recall maximizes recall subject to precision >= precision_floor, but only
          among thresholds at or below the balanced threshold. a precision floor that
          is reachable only at high thresholds would otherwise push the recall profile
          above balanced and crush recall (recall-biased profiles prefer false
          positives, so a missed item costs more than an extra candidate).
        - precision maximizes precision subject to recall >= recall_floor, but only
          among thresholds at or above the balanced threshold. a recall floor that is
          reachable only at low thresholds would otherwise push the precision profile
          below balanced and flood it with false positives (precision-biased profiles
          prefer false negatives).
        the side constraints keep recall <= balanced <= precision for every score set,
        while leaving each floor in force whenever it is feasible on the profile side.
        """
        grid_set = {0.01, 0.02, 0.03, 0.04} | {i / 20.0 for i in range(1, 20)}
        max_prob = max((prob for row in scores for prob in row.values()), default=0.0)
        if 0.0 < max_prob < 0.05:
            for frac in (0.25, 0.5, 0.75, 0.9):
                cand = round(max_prob * frac, 6)
                if cand > 0.0:
                    grid_set.add(cand)
        grid = sorted(grid_set)
        metrics = {thr: _score_threshold(scores, gold_labels, thr) for thr in grid}
        balanced = self._best_threshold("balanced", grid, metrics)
        if preset == "recall":
            return self._best_threshold("recall", [t for t in grid if t <= balanced], metrics)
        if preset == "precision":
            return self._best_threshold("precision", [t for t in grid if t >= balanced], metrics)
        return balanced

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

        best_thr = self._select_threshold(scores, gold_labels, profile.preset)

        # Anchor the band so local-only fallback evaluates at best_thr:
        # - gray_fallback == "accept" (recall): local accepts >= low, so anchor low = best_thr.
        # - gray_fallback == "reject" (precision): local accepts >= high, so anchor high = best_thr.
        # - gray_fallback == "undecided" (balanced): local accepts >= high, so anchor high = best_thr.
        floor_bound = 0.05 if best_thr >= 0.05 else max(0.001, round(best_thr, 4))
        width = 2.0 * self.half_band_width
        if profile.gray_fallback == "accept":
            low = max(floor_bound, min(0.95, round(best_thr, 4)))
            high = min(0.95, round(low + width, 4))
        elif profile.gray_fallback == "reject":
            high = max(floor_bound, min(0.95, round(best_thr, 4)))
            low = max(floor_bound, round(high - width, 4))
        else:
            high = max(floor_bound, min(0.95, round(best_thr, 4)))
            low = max(floor_bound, round(high - self.half_band_width, 4))
        if low > high:
            low = high = round(best_thr, 4)
        return ThresholdBand(low=low, high=high, source=f"{source_prefix}:{profile.preset}")


def _decision_threshold(band: ThresholdBand, profile: OperatingProfile) -> float:
    """local decision boundary that the band is anchored on.

    recall (gray_fallback accept) decides at low; precision and balanced decide at high.
    """
    if profile.gray_fallback == "accept":
        return band.low
    return band.high


def _point_band(threshold: float, source: str) -> ThresholdBand:
    """narrow fallback: gray only when the score equals the decision threshold."""
    thr = max(0.0, min(1.0, round(threshold, 4)))
    return ThresholdBand(low=thr, high=thr, source=source)


def _positive_support(gold_labels: Sequence[Sequence[str]], label: str) -> int:
    return sum(1 for gold in gold_labels if label in gold)


def item_gray_rate(
    scores: Sequence[dict[str, float]],
    profile: OperatingProfile,
) -> float:
    """fraction of items with at least one label inside its band (any-class-gray)."""
    if not scores:
        return 0.0
    gray_items = 0
    for row in scores:
        if any(profile.band_for(label).classify_score(score) == "gray" for label, score in row.items()):
            gray_items += 1
    return gray_items / len(scores)


def _shrink_toward_threshold(
    band: ThresholdBand,
    profile: OperatingProfile,
    step: float = 0.01,
) -> ThresholdBand:
    """narrow a band from the gray side toward its decision threshold.

    The local decision boundary stays fixed: recall keeps low, precision and
    balanced keep high. A point band is left unchanged.
    """
    if band.low >= band.high:
        return band
    if profile.gray_fallback == "accept":
        high = max(band.low, round(band.high - step, 4))
        return ThresholdBand(low=band.low, high=high, source=band.source)
    low = min(band.high, round(band.low + step, 4))
    return ThresholdBand(low=low, high=band.high, source=band.source)


def apply_gray_controls(
    scores: Sequence[dict[str, float]],
    gold_labels: Sequence[Sequence[str]],
    profile: OperatingProfile,
    global_band: ThresholdBand,
    calibrator: BandCalibrator,
    *,
    source_prefix: str = "calibrated",
) -> tuple[ThresholdBand, dict[str, ThresholdBand]]:
    """apply optional per-class support floor and item gray-rate cap.

    Both controls are tuned on the same train-only scores passed in (out-of-fold
    when the caller computed them). held-out rows are never read here.

    Precision vs recall tradeoff:
    - any-class-gray stays honest: an item is gray when any label is inside its
      band, so one uncertain label still escalates the item.
    - min_support_for_band: a class with fewer train positives than the floor
      cannot support a reliable band. A wide or degenerate band on that class
      would mark nearly every item gray and spend judge tokens without signal.
      The fallback is a point threshold at the profile decision boundary, which
      prefers a local decision. Recall-biased profiles may then accept a rare
      class locally (possible false positive); precision-biased profiles may
      reject it locally (possible false negative). That is preferred over
      escalating every item.
    - max_gray_rate: caps the train item-level any-class-gray rate by shrinking
      the widest bands toward the decision threshold. Shrinking reduces judge
      calls (more local resolution) and can increase local errors on the scores
      that leave the band. The cap is a ceiling, not a target to force gray.

    When both controls are None, class_bands are left as configured and the
    global band is unchanged, so existing configs keep historical behavior.
    Explicit config class overrides (source config_class) are never replaced.
    """
    class_bands = dict(profile.class_bands)
    if profile.min_support_for_band is None and profile.max_gray_rate is None:
        return global_band, class_bands

    labels = sorted({label for row in scores for label in row})
    threshold = _decision_threshold(global_band, profile)
    floor = profile.min_support_for_band

    if floor is not None or profile.max_gray_rate is not None:
        for label in labels:
            existing = class_bands.get(label)
            if existing is not None and existing.source == "config_class":
                continue
            support = _positive_support(gold_labels, label)
            if floor is not None and support < floor:
                class_bands[label] = _point_band(
                    threshold, f"{source_prefix}:low_support:{profile.preset}"
                )
                continue
            one_scores = [{label: row[label]} for row in scores if label in row]
            if not one_scores:
                continue
            band = calibrator.calibrate_band(
                one_scores, gold_labels, profile, source_prefix=source_prefix
            )
            class_bands[label] = ThresholdBand(
                low=band.low,
                high=band.high,
                source=f"{source_prefix}:class:{profile.preset}",
            )

    tuned = OperatingProfile(
        name=profile.name,
        preset=profile.preset,
        default_band=global_band,
        class_bands=class_bands,
        gray_fallback=profile.gray_fallback,
        preferred_error=profile.preferred_error,
        rationale=profile.rationale,
        min_support_for_band=profile.min_support_for_band,
        max_gray_rate=profile.max_gray_rate,
    )

    cap = profile.max_gray_rate
    if cap is not None:
        # shrink widest bands first. Bound iterations so a cap of 0 terminates.
        for _ in range(400):
            if item_gray_rate(scores, tuned) <= cap:
                break
            candidates: list[tuple[float, str]] = []
            for label, band in tuned.class_bands.items():
                if band.source == "config_class":
                    continue
                width = band.high - band.low
                if width > 0:
                    candidates.append((width, label))
            if not candidates:
                width = tuned.default_band.high - tuned.default_band.low
                if width <= 0:
                    break
                shrunk = _shrink_toward_threshold(tuned.default_band, tuned)
                tuned = OperatingProfile(
                    name=tuned.name,
                    preset=tuned.preset,
                    default_band=shrunk,
                    class_bands=dict(tuned.class_bands),
                    gray_fallback=tuned.gray_fallback,
                    preferred_error=tuned.preferred_error,
                    rationale=tuned.rationale,
                    min_support_for_band=tuned.min_support_for_band,
                    max_gray_rate=tuned.max_gray_rate,
                )
                continue
            candidates.sort(key=lambda item: (-item[0], item[1]))
            label = candidates[0][1]
            new_bands = dict(tuned.class_bands)
            new_bands[label] = _shrink_toward_threshold(new_bands[label], tuned)
            tuned = OperatingProfile(
                name=tuned.name,
                preset=tuned.preset,
                default_band=tuned.default_band,
                class_bands=new_bands,
                gray_fallback=tuned.gray_fallback,
                preferred_error=tuned.preferred_error,
                rationale=tuned.rationale,
                min_support_for_band=tuned.min_support_for_band,
                max_gray_rate=tuned.max_gray_rate,
            )
    return tuned.default_band, dict(tuned.class_bands)
