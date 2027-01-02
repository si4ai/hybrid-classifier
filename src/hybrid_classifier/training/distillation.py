"""CPU-from-GPU knowledge distillation (KL + CE grid search on grouped OOF / clean val)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_classifier.calibration.bands import group_kfold_indices
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.models import Item


@dataclass(frozen=True)
class DistillationReport:
    source_path: str
    selection_split: str
    best_alpha: float
    best_temperature: float
    best_c: float
    best_val_f1: float
    best_val_nll: float
    trials_evaluated: int
    grid_summary: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "selection_split": self.selection_split,
            "best_alpha": self.best_alpha,
            "best_temperature": self.best_temperature,
            "best_c": self.best_c,
            "best_val_f1": round(self.best_val_f1, 4),
            "best_val_nll": round(self.best_val_nll, 6),
            "trials_evaluated": self.trials_evaluated,
            "grid_summary": list(self.grid_summary),
        }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _coerce_prob_map(entry: Any, labels: Sequence[str]) -> dict[str, float]:
    if isinstance(entry, Mapping):
        if "probs" in entry and isinstance(entry["probs"], Mapping):
            entry = entry["probs"]
        elif "prob" in entry:
            p = float(entry["prob"])
            return {labels[0]: p} if labels else {}
        return {str(k): float(v) for k, v in entry.items() if str(k) in labels}
    p = float(entry)
    return {labels[0]: p} if labels else {}


def load_teacher_oof(
    path: str | Path,
    items: Sequence[Item],
    labels: Sequence[str],
) -> list[dict[str, float]]:
    """Load teacher OOF probabilities aligned to items.

    Supports:
    - {"oof": [...]} (list aligned with items, or dict keyed by item_id)
    - list of floats or {label: prob} dicts aligned with items
    - list of {"id" | "item_id": ..., "prob" | "probs": ...}
    - dict keyed by item_id -> float or {label: prob}
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "oof" in raw:
        raw = raw["oof"]

    if isinstance(raw, list):
        if raw and isinstance(raw[0], Mapping) and ("id" in raw[0] or "item_id" in raw[0]):
            by_id = {
                str(r.get("item_id", r.get("id"))): _coerce_prob_map(r, labels)
                for r in raw
            }
            return [by_id[it.id] for it in items]
        if len(raw) != len(items):
            raise ValueError(
                f"teacher OOF length ({len(raw)}) does not match training rows ({len(items)})"
            )
        return [_coerce_prob_map(entry, labels) for entry in raw]

    if isinstance(raw, Mapping):
        out: list[dict[str, float]] = []
        for it in items:
            if it.id not in raw:
                raise ValueError(f"teacher OOF missing item_id {it.id!r}")
            out.append(_coerce_prob_map(raw[it.id], labels))
        return out

    raise ValueError(f"unsupported teacher OOF JSON structure in {path}")


def fit_distilled_head(
    vectors: Sequence[Sequence[float]],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
    teacher_probs: Sequence[Mapping[str, float]],
    *,
    alpha: float = 0.3,
    temperature: float = 2.0,
    c_reg: float = 1.0,
    epochs: int = 80,
    learning_rate: float = 0.2,
) -> LinearLogisticHead:
    """Fit a LinearLogisticHead minimizing (1-alpha)*CE + alpha*T^2*KL + (1/(2*N*C))*||w||^2."""
    n = len(vectors)
    if n == 0:
        raise ValueError("cannot distill on empty training set")
    dims = len(vectors[0])
    lam = 1.0 / max(float(n) * max(float(c_reg), 1e-6), 1e-6)
    temp = max(float(temperature), 0.1)
    a = min(max(float(alpha), 0.0), 1.0)

    weights: dict[str, list[float]] = {}
    bias: dict[str, float] = {}

    for label in labels:
        w = [0.0] * dims
        b = 0.0
        ys = [1.0 if label in row else 0.0 for row in gold_labels]
        pt_t = [
            _sigmoid(_logit(teacher_probs[i].get(label, ys[i])) / temp)
            for i in range(n)
        ]

        for _ in range(max(1, int(epochs))):
            gw = [0.0] * dims
            gb = 0.0
            for i, x in enumerate(vectors):
                z = b
                for j, xj in enumerate(x):
                    z += w[j] * xj
                ps = _sigmoid(z)
                if a > 0.0:
                    ps_t = _sigmoid(z / temp)
                    dz = ((1.0 - a) * (ps - ys[i]) + a * temp * (ps_t - pt_t[i])) / float(n)
                else:
                    dz = (ps - ys[i]) / float(n)
                gb += dz
                for j, xj in enumerate(x):
                    gw[j] += dz * xj
            b -= learning_rate * gb
            for j in range(dims):
                w[j] -= learning_rate * (gw[j] + lam * w[j])

        weights[label] = w
        bias[label] = b

    head = LinearLogisticHead(learning_rate=learning_rate, epochs=epochs, l2=lam)
    head.labels = tuple(labels)
    head._dims = dims
    head._weights = weights
    head._biases = bias
    return head


def _eval_scores(
    scores: Sequence[Mapping[str, float]],
    gold_labels: Sequence[Sequence[str]],
) -> tuple[float, float]:
    tp = fp = fn = 0
    nll = 0.0
    total = 0
    for row_sc, gold in zip(scores, gold_labels):
        gset = set(gold)
        for lbl, prob in row_sc.items():
            p = min(max(float(prob), 1e-9), 1.0 - 1e-9)
            y = 1.0 if lbl in gset else 0.0
            nll -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            total += 1
            pred = 1 if p >= 0.5 else 0
            if pred == 1 and y >= 0.5:
                tp += 1
            elif pred == 1 and y < 0.5:
                fp += 1
            elif pred == 0 and y >= 0.5:
                fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return f1, (nll / float(total) if total else 0.0)


def select_distillation(
    train_vectors: Sequence[Sequence[float]],
    train_gold: Sequence[Sequence[str]],
    labels: Sequence[str],
    teacher_train: Sequence[Mapping[str, float]],
    *,
    source_path: str,
    val_vectors: Sequence[Sequence[float]] | None = None,
    val_gold: Sequence[Sequence[str]] | None = None,
    groups: Sequence[str] | None = None,
    alphas: Sequence[float] = (0.0, 0.2, 0.3, 0.5),
    temperatures: Sequence[float] = (1.5, 2.0, 3.0),
    c_values: Sequence[float] = (0.5, 1.0, 3.0, 10.0),
    epochs: int = 60,
    learning_rate: float = 0.2,
    n_splits: int = 5,
    seed: int = 0,
) -> tuple[LinearLogisticHead, DistillationReport]:
    """Select (alpha, T, C) strictly on clean val or grouped OOF, then fit final distilled head."""
    use_val = bool(val_vectors and val_gold)
    selection_split = "val" if use_val else "grouped_oof"
    folds = (
        []
        if use_val
        else group_kfold_indices(
            groups if groups is not None else [str(i) for i in range(len(train_vectors))],
            n_splits=n_splits,
            seed=seed,
        )
    )

    best_cfg = (0.0, 1.5, 1.0)
    best_key = (-1.0, -1e9)
    best_metrics = (0.0, 0.0)
    summary: list[dict[str, Any]] = []
    trials = 0

    for alpha in alphas:
        temps = (1.0,) if alpha == 0.0 else tuple(temperatures)
        for temp in temps:
            for c_reg in c_values:
                trials += 1
                if use_val and val_vectors is not None and val_gold is not None:
                    head = fit_distilled_head(
                        train_vectors,
                        train_gold,
                        labels,
                        teacher_train,
                        alpha=alpha,
                        temperature=temp,
                        c_reg=c_reg,
                        epochs=epochs,
                        learning_rate=learning_rate,
                    )
                    f1, nll = _eval_scores(head.predict_scores(val_vectors), val_gold)
                elif len(folds) >= 2:
                    oof_scores: list[dict[str, float]] = [{} for _ in range(len(train_vectors))]
                    for tr_idx, va_idx in folds:
                        fh = fit_distilled_head(
                            [train_vectors[i] for i in tr_idx],
                            [train_gold[i] for i in tr_idx],
                            labels,
                            [teacher_train[i] for i in tr_idx],
                            alpha=alpha,
                            temperature=temp,
                            c_reg=c_reg,
                            epochs=epochs,
                            learning_rate=learning_rate,
                        )
                        preds = fh.predict_scores([train_vectors[i] for i in va_idx])
                        for idx, sc in zip(va_idx, preds):
                            oof_scores[idx] = sc
                    f1, nll = _eval_scores(oof_scores, train_gold)
                else:
                    head = fit_distilled_head(
                        train_vectors,
                        train_gold,
                        labels,
                        teacher_train,
                        alpha=alpha,
                        temperature=temp,
                        c_reg=c_reg,
                        epochs=epochs,
                        learning_rate=learning_rate,
                    )
                    f1, nll = _eval_scores(head.predict_scores(train_vectors), train_gold)

                key = (round(f1, 6), -nll)
                if key > best_key:
                    best_key = key
                    best_cfg = (float(alpha), float(temp), float(c_reg))
                    best_metrics = (f1, nll)
                summary.append(
                    {
                        "alpha": float(alpha),
                        "T": float(temp),
                        "C": float(c_reg),
                        "f1": round(f1, 4),
                        "nll": round(nll, 6),
                    }
                )

    best_alpha, best_temp, best_c = best_cfg
    final_head = fit_distilled_head(
        train_vectors,
        train_gold,
        labels,
        teacher_train,
        alpha=best_alpha,
        temperature=best_temp,
        c_reg=best_c,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    summary.sort(key=lambda r: (-r["f1"], r["nll"]))
    report = DistillationReport(
        source_path=str(source_path),
        selection_split=selection_split,
        best_alpha=best_alpha,
        best_temperature=best_temp,
        best_c=best_c,
        best_val_f1=best_metrics[0],
        best_val_nll=best_metrics[1],
        trials_evaluated=trials,
        grid_summary=tuple(summary[:5]),
    )
    return final_head, report
