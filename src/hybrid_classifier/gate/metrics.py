"""pure-Python classification, calibration, and slicing metrics for hc gate and recipes."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def prob_to_logit(p: float, eps: float = 1e-6) -> float:
    clipped = max(eps, min(1.0 - eps, float(p)))
    return math.log(clipped / (1.0 - clipped))


def binary_log_loss(y: Sequence[int], probs: Sequence[float], eps: float = 1e-7) -> float:
    if not y:
        return 0.0
    total = 0.0
    for yi, pi in zip(y, probs):
        p = max(eps, min(1.0 - eps, float(pi)))
        total += -(math.log(p) if yi == 1 else math.log(1.0 - p))
    return total / len(y)


def roc_auc_score(y: Sequence[int], scores: Sequence[float]) -> float:
    """exact ROC-AUC via rank-sum U with midranks for ties."""
    n = len(y)
    if n == 0:
        return 0.0
    n_pos = sum(1 for yi in y if yi == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0 if n_pos == n else 0.5
    order = sorted(range(n), key=lambda i: float(scores[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        val = float(scores[order[i]])
        while j < n and float(scores[order[j]]) == val:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    pos_rank_sum = sum(ranks[idx] for idx in range(n) if y[idx] == 1)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def binary_metrics(
    y: Sequence[int],
    probs: Sequence[float],
    threshold: float,
    gray_band: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """compute micro_f1, binary f1, precision, recall, fpr, roc_auc, gray_pct, zero_llm_pct."""
    n = len(y)
    if n == 0:
        return {
            "n": 0,
            "threshold": float(threshold),
            "micro_f1": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "fpr": 0.0,
            "balanced_accuracy": 0.0,
            "roc_auc": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "gray_pct": 0.0,
            "zero_llm_pct": 100.0,
        }
    tp = fp = tn = fn = 0
    gray_count = 0
    lo, hi = gray_band if gray_band is not None else (threshold, threshold)
    for yi, pi in zip(y, probs):
        p = float(pi)
        pred = 1 if p >= threshold else 0
        if pred == 1 and yi == 1:
            tp += 1
        elif pred == 1 and yi == 0:
            fp += 1
        elif pred == 0 and yi == 0:
            tn += 1
        else:
            fn += 1
        if lo < p < hi:
            gray_count += 1
    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tnr = tn / (fp + tn) if (fp + tn) > 0 else 1.0
    bal_acc = 0.5 * (recall + tnr)
    gray_frac = gray_count / n
    return {
        "n": n,
        "threshold": round(float(threshold), 6),
        "micro_f1": round(accuracy, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "roc_auc": round(roc_auc_score(y, probs), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "gray_pct": round(100.0 * gray_frac, 2),
        "zero_llm_pct": round(100.0 * (1.0 - gray_frac), 2),
    }


def fold_recalls(
    y: Sequence[int],
    probs: Sequence[float],
    folds: Sequence[Any],
    threshold: float,
) -> dict[str, float]:
    """compute per-fold recall for every fold that has at least one positive label."""
    by_fold: dict[str, list[tuple[int, float]]] = {}
    for yi, pi, fi in zip(y, probs, folds):
        by_fold.setdefault(str(fi), []).append((int(yi), float(pi)))
    out: dict[str, float] = {}
    for fold_key in sorted(by_fold):
        rows = by_fold[fold_key]
        pos = [p for yi, p in rows if yi == 1]
        if not pos:
            continue
        tp = sum(1 for p in pos if p >= threshold)
        out[fold_key] = tp / len(pos)
    return out


def fit_platt(margins: Sequence[float], y: Sequence[int], *, l2: float = 1e-4, max_iter: int = 50) -> tuple[float, float]:
    """fit 2-parameter logistic scaling p = sigmoid(a * z + b) via damped second-order optimization."""
    n = len(margins)
    if n == 0:
        return 1.0, 0.0
    a = 1.0
    b = 0.0
    for _ in range(max_iter):
        ga = l2 * (a - 1.0)
        gb = l2 * b
        haa = l2
        hab = 0.0
        hbb = l2
        for z, yi in zip(margins, y):
            p = sigmoid(a * z + b)
            diff = p - yi
            w = max(p * (1.0 - p), 1e-9)
            ga += diff * z
            gb += diff
            haa += w * z * z
            hab += w * z
            hbb += w
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        step = 1.0
        while max(abs(step * da), abs(step * db)) > 2.0:
            step *= 0.5
        a -= step * da
        b -= step * db
        if abs(step * da) < 1e-7 and abs(step * db) < 1e-7:
            break
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1.0, 0.0
    return float(a), float(b)


def fit_temperature(margins: Sequence[float], y: Sequence[int]) -> float:
    """fit 1-parameter temperature scaling p = sigmoid(z / T) minimizing NLL on [0.1, 10.0]."""
    if not margins:
        return 1.0

    def _nll(temp: float) -> float:
        inv = 1.0 / temp
        probs = [sigmoid(z * inv) for z in margins]
        return binary_log_loss(y, probs)

    # Golden-section search in log-temperature space for smooth unimodal convergence
    lo = math.log(0.1)
    hi = math.log(10.0)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _nll(math.exp(c))
    fd = _nll(math.exp(d))
    for _ in range(40):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = _nll(math.exp(c))
        else:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = _nll(math.exp(d))
    return float(math.exp(0.5 * (lo + hi)))


def slice_metrics(
    y: Sequence[int],
    probs: Sequence[float],
    seen_mask: Sequence[bool],
    thr_bal: float,
    thr_hr: float,
    gb_bal: tuple[float, float],
    gb_hr: tuple[float, float],
) -> dict[str, Any]:
    """compute balanced and high_recall metrics across overall, seen, and unseen slices."""
    idx_all = list(range(len(y)))
    idx_seen = [i for i, s in enumerate(seen_mask) if s]
    idx_unseen = [i for i, s in enumerate(seen_mask) if not s]
    out: dict[str, Any] = {}
    for name, idxs in (("overall", idx_all), ("seen", idx_seen), ("unseen", idx_unseen)):
        ys = [y[i] for i in idxs]
        ps = [probs[i] for i in idxs]
        out[name] = {
            "balanced": binary_metrics(ys, ps, thr_bal, gb_bal),
            "high_recall": binary_metrics(ys, ps, thr_hr, gb_hr),
        }
    return out
