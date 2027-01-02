"""grouped K-fold OOF calibration (platt vs temperature) and fold-safe threshold locking."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from statistics import median
from typing import Any, Mapping, Sequence

from hybrid_classifier.calibration.bands import group_kfold_indices
from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.calibration.strategies import PlattCalibrator, TemperatureCalibrator
from hybrid_classifier.models import Item, OperatingProfile, ThresholdBand


@dataclass(frozen=True)
class OofCalibrationReport:
    group_by: str
    folds_used: int
    n_groups: int
    winner_calibrator: str
    platt_nll: float
    platt_brier: float
    temp_nll: float
    temp_brier: float
    thr_bal: float
    thr_rec: float
    thr_prec: float
    gray_band: tuple[float, float]
    oof_zero_llm_rate: float
    fold_thr_bal: tuple[float, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_by": self.group_by,
            "folds_used": self.folds_used,
            "n_groups": self.n_groups,
            "winner_calibrator": self.winner_calibrator,
            "platt_nll": round(self.platt_nll, 6),
            "platt_brier": round(self.platt_brier, 6),
            "temp_nll": round(self.temp_nll, 6),
            "temp_brier": round(self.temp_brier, 6),
            "thr_bal": round(self.thr_bal, 4),
            "thr_rec": round(self.thr_rec, 4),
            "thr_prec": round(self.thr_prec, 4),
            "gray_band": [round(self.gray_band[0], 4), round(self.gray_band[1], 4)],
            "oof_zero_llm_rate": round(self.oof_zero_llm_rate, 4),
            "fold_thr_bal": [round(x, 4) for x in self.fold_thr_bal],
        }


def extract_groups(
    items: Sequence[Item],
    raw_rows: Sequence[Mapping[str, Any]] | None,
    group_by: str | None,
) -> list[str]:
    """Extract per-row group identifier from metadata or top-level JSONL row."""
    if not group_by:
        return [str(it.metadata.get("group", "") or it.content_sha) for it in items]
    groups: list[str] = []
    for idx, it in enumerate(items):
        val = it.metadata.get(group_by)
        if val is None and raw_rows is not None and idx < len(raw_rows):
            val = raw_rows[idx].get(group_by)
        if val is None or str(val).strip() == "":
            val = it.content_sha
        groups.append(str(val))
    return groups


def _flatten_pairs(
    scores: Sequence[Mapping[str, float]],
    gold_labels: Sequence[Sequence[str]],
) -> tuple[list[float], list[float]]:
    ps: list[float] = []
    ys: list[float] = []
    for row_scores, gold in zip(scores, gold_labels):
        gold_set = set(gold)
        for label, prob in row_scores.items():
            ps.append(min(max(float(prob), 1e-9), 1.0 - 1e-9))
            ys.append(1.0 if label in gold_set else 0.0)
    return ps, ys


def binary_nll(probs: Sequence[float], ys: Sequence[float]) -> float:
    if not probs:
        return 0.0
    total = 0.0
    for p, y in zip(probs, ys):
        pc = min(max(float(p), 1e-9), 1.0 - 1e-9)
        total -= y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)
    return total / float(len(probs))


def brier_score(probs: Sequence[float], ys: Sequence[float]) -> float:
    if not probs:
        return 0.0
    return sum((float(p) - float(y)) ** 2 for p, y in zip(probs, ys)) / float(len(probs))


def _prf_at_threshold(
    probs: Sequence[float],
    ys: Sequence[float],
    thr: float,
) -> tuple[float, float, float]:
    tp = fp = fn = 0
    for p, y in zip(probs, ys):
        pred = 1 if p >= thr else 0
        true = 1 if y >= 0.5 else 0
        if pred == 1 and true == 1:
            tp += 1
        elif pred == 1 and true == 0:
            fp += 1
        elif pred == 0 and true == 1:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return prec, rec, f1


def _best_f1_threshold(probs: Sequence[float], ys: Sequence[float]) -> float:
    best_thr = 0.5
    best_key = (-1.0, -1.0)
    for step in range(5, 96):
        thr = step / 100.0
        _, _, f1 = _prf_at_threshold(probs, ys, thr)
        key = (f1, -abs(thr - 0.5))
        if key > best_key:
            best_key = key
            best_thr = thr
    return best_thr


def _worst_fold_recall_threshold(
    fold_pairs: Sequence[tuple[list[float], list[float]]],
    *,
    recall_floor: float = 0.90,
    precision_floor: float = 0.45,
) -> float:
    """Pick the highest threshold whose worst-fold recall meets floor (tie-break: min-fold recall)."""
    best_thr = 0.25
    best_ok: tuple[float, float] | None = None
    best_fallback: tuple[float, float] = (-1.0, -1.0)
    for step in range(5, 96):
        thr = step / 100.0
        min_rec = 1.0
        min_prec = 1.0
        for ps, ys in fold_pairs:
            if not any(y >= 0.5 for y in ys):
                continue
            prec, rec, _ = _prf_at_threshold(ps, ys, thr)
            min_rec = min(min_rec, rec)
            min_prec = min(min_prec, prec)
        if min_rec >= recall_floor and min_prec >= precision_floor:
            cand = (min_prec, thr)
            if best_ok is None or cand > best_ok:
                best_ok = cand
                best_thr = thr
        fb = (min_rec, min_prec)
        if fb > best_fallback:
            best_fallback = fb
            if best_ok is None:
                best_thr = thr
    return best_thr


def _worst_fold_precision_threshold(
    fold_pairs: Sequence[tuple[list[float], list[float]]],
    *,
    precision_floor: float = 0.85,
    recall_floor: float = 0.40,
) -> float:
    """Pick the lowest threshold whose worst-fold precision meets floor."""
    best_thr = 0.75
    best_ok: tuple[float, float] | None = None
    best_fallback: tuple[float, float] = (-1.0, -1.0)
    for step in range(5, 96):
        thr = step / 100.0
        min_prec = 1.0
        min_rec = 1.0
        for ps, ys in fold_pairs:
            if not any(y >= 0.5 for y in ys):
                continue
            prec, rec, _ = _prf_at_threshold(ps, ys, thr)
            min_prec = min(min_prec, prec)
            min_rec = min(min_rec, rec)
        if min_prec >= precision_floor and min_rec >= recall_floor:
            cand = (min_rec, -thr)
            if best_ok is None or cand > best_ok:
                best_ok = cand
                best_thr = thr
        fb = (min_prec, min_rec)
        if fb > best_fallback:
            best_fallback = fb
            if best_ok is None:
                best_thr = thr
    return best_thr


def _select_gray_band(
    probs: Sequence[float],
    thr_bal: float,
    *,
    max_gray_rate: float = 0.10,
) -> tuple[tuple[float, float], float]:
    """Select a symmetric fold-safe gray band around thr_bal respecting max_gray_rate."""
    if not probs:
        lo = max(0.01, thr_bal - 0.05)
        hi = min(0.99, thr_bal + 0.05)
        return (lo, hi), 1.0
    best_band = (max(0.01, thr_bal - 0.02), min(0.99, thr_bal + 0.02))
    best_zero_llm = 1.0
    for width_steps in (10, 8, 6, 5, 4, 3, 2, 1):
        half = width_steps / 100.0
        lo = max(0.01, thr_bal - half)
        hi = min(0.99, thr_bal + half)
        gray = sum(1 for p in probs if lo <= p <= hi) / float(len(probs))
        zero_llm = 1.0 - gray
        if gray <= max_gray_rate:
            return (lo, hi), zero_llm
        best_band = (lo, hi)
        best_zero_llm = zero_llm
    return best_band, best_zero_llm


def fit_grouped_oof_calibration(
    vectors: Sequence[Sequence[float]],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
    groups: Sequence[str],
    trainer: Any,
    profiles: Mapping[str, OperatingProfile],
    *,
    group_by: str = "group",
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[ProbabilityCalibrator, dict[str, OperatingProfile], OofCalibrationReport]:
    """fit grouped K-fold OOF platt vs temperature calibration and lock fold-safe thresholds."""
    folds = group_kfold_indices(groups, n_splits=n_splits, seed=seed)
    n = len(vectors)
    oof_raw: list[dict[str, float] | None] = [None] * n
    fold_val_indices: list[list[int]] = []

    if len(folds) >= 2:
        for tr_idx, va_idx in folds:
            tr_x = [vectors[i] for i in tr_idx]
            tr_y = [gold_labels[i] for i in tr_idx]
            va_x = [vectors[i] for i in va_idx]
            fold_head = trainer.fit(tr_x, tr_y, labels)
            va_scores = fold_head.predict_scores(va_x)
            for idx, sc in zip(va_idx, va_scores):
                oof_raw[idx] = sc
            fold_val_indices.append(list(va_idx))
        folds_used = len(folds)
    else:
        full_head = trainer.fit(vectors, gold_labels, labels)
        for idx, sc in enumerate(full_head.predict_scores(vectors)):
            oof_raw[idx] = sc
        fold_val_indices.append(list(range(n)))
        folds_used = 1

    raw_scores = [row for row in oof_raw if row is not None]

    # Compare Platt vs Temperature on OOF NLL (tie-break: Brier)
    platt = PlattCalibrator()
    platt.fit(raw_scores, gold_labels)
    platt_scores = [platt.transform_row(r) for r in raw_scores]
    p_ps, p_ys = _flatten_pairs(platt_scores, gold_labels)
    platt_nll = binary_nll(p_ps, p_ys)
    platt_brier = brier_score(p_ps, p_ys)

    temp = TemperatureCalibrator()
    temp.fit(raw_scores, gold_labels)
    temp_scores = [temp.transform_row(r) for r in raw_scores]
    t_ps, t_ys = _flatten_pairs(temp_scores, gold_labels)
    temp_nll = binary_nll(t_ps, t_ys)
    temp_brier = brier_score(t_ps, t_ys)

    if (platt_nll, platt_brier) <= (temp_nll, temp_brier):
        winner: ProbabilityCalibrator = platt
        winner_name = "platt"
        cal_scores = platt_scores
        all_ps = p_ps
    else:
        winner = temp
        winner_name = "temperature"
        cal_scores = temp_scores
        all_ps = t_ps

    # Per-fold balanced thresholds -> fold median
    fold_pairs: list[tuple[list[float], list[float]]] = []
    fold_thrs: list[float] = []
    for va_idx in fold_val_indices:
        f_scores = [cal_scores[i] for i in va_idx]
        f_gold = [gold_labels[i] for i in va_idx]
        fps, fys = _flatten_pairs(f_scores, f_gold)
        fold_pairs.append((fps, fys))
        fold_thrs.append(_best_f1_threshold(fps, fys))

    thr_bal = float(median(fold_thrs)) if fold_thrs else 0.5
    thr_rec = _worst_fold_recall_threshold(fold_pairs)
    thr_prec = _worst_fold_precision_threshold(fold_pairs)

    # Ensure sensible ordering: thr_rec <= thr_bal <= thr_prec
    thr_rec = min(thr_rec, thr_bal)
    thr_prec = max(thr_prec, thr_bal)

    max_gray = 0.10
    for prof in profiles.values():
        if prof.preset == "balanced" and prof.max_gray_rate is not None:
            max_gray = float(prof.max_gray_rate)
            break
    gray_band, oof_zero_llm = _select_gray_band(all_ps, thr_bal, max_gray_rate=max_gray)

    tuned: dict[str, OperatingProfile] = {}
    for p_name, prof in profiles.items():
        if prof.preset == "recall":
            lo = max(0.01, thr_rec)
            hi = min(0.99, max(lo, gray_band[1]))
            band = ThresholdBand(low=lo, high=hi, source="calibrated:grouped_oof:recall")
        elif prof.preset == "precision":
            hi = min(0.99, thr_prec)
            lo = max(0.01, min(hi, gray_band[0]))
            band = ThresholdBand(low=lo, high=hi, source="calibrated:grouped_oof:precision")
        else:
            band = ThresholdBand(
                low=gray_band[0],
                high=gray_band[1],
                source="calibrated:grouped_oof:balanced",
            )
        tuned[p_name] = OperatingProfile(
            name=prof.name,
            preset=prof.preset,
            default_band=band,
            class_bands=dict(prof.class_bands),
            gray_fallback=prof.gray_fallback,
            preferred_error=prof.preferred_error,
            rationale=prof.rationale,
            min_support_for_band=prof.min_support_for_band,
            max_gray_rate=prof.max_gray_rate,
            source_field=prof.source_field,
            source_bands=dict(prof.source_bands),
            source_oof_fallback_min_positives=prof.source_oof_fallback_min_positives,
            source_oof_percentile=prof.source_oof_percentile,
            tail_block_max_score=prof.tail_block_max_score,
        )

    report = OofCalibrationReport(
        group_by=group_by,
        folds_used=folds_used,
        n_groups=len(set(groups)),
        winner_calibrator=winner_name,
        platt_nll=platt_nll,
        platt_brier=platt_brier,
        temp_nll=temp_nll,
        temp_brier=temp_brier,
        thr_bal=thr_bal,
        thr_rec=thr_rec,
        thr_prec=thr_prec,
        gray_band=gray_band,
        oof_zero_llm_rate=oof_zero_llm,
        fold_thr_bal=tuple(fold_thrs),
    )
    return winner, tuned, report
