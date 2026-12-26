"""learning-curve diagnostics stored per classifier for the read-only dashboard.

A learning curve scores the same recipe at 25/50/75/100 percent of the labeled
training data. Records live as one JSON file per classifier under
<state_dir>/dashboard/learning_curves/. Writers call record_learning_curve;
the dashboard only reads.

Diagnosis rules (checked in order, on the points sorted by fraction):
- insufficient_data: fewer than two points carry both train_f1 and val_f1.
- data_limited: validation micro_f1 rose by at least 0.02 from the smallest to
  the largest fraction (more labels still help), or the train-minus-validation
  gap at the largest fraction is at least 0.10 while validation is flat.
- capacity_limited: validation is flat, the gap is under 0.05, and training
  micro_f1 at the largest fraction is below 0.70 (the model cannot fit even
  the data it has).
- balanced: validation is flat and high, with a small train-validation gap.
The thresholds favor calling a curve data_limited when the evidence is mixed,
because collecting more labels is the cheaper next step to test.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

LEARNING_DIR = "learning_curves"
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
VAL_GAIN_MIN = 0.02
GAP_DATA_MIN = 0.10
GAP_CLOSE_MAX = 0.05
TRAIN_FIT_MIN = 0.70

DIAGNOSIS_INSUFFICIENT = "insufficient_data"
DIAGNOSIS_DATA = "data_limited"
DIAGNOSIS_CAPACITY = "capacity_limited"
DIAGNOSIS_BALANCED = "balanced"


def learning_dir(state_dir: str | Path) -> Path:
    return Path(state_dir) / "dashboard" / LEARNING_DIR


def _safe_name(classifier: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", classifier) or "_"


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def normalize_points(points: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """keep the learning-curve point fields, sorted by fraction."""
    out: list[dict[str, Any]] = []
    for raw in points:
        if not isinstance(raw, Mapping):
            continue
        fraction = _num(raw.get("fraction"))
        if fraction is None:
            continue
        n_samples = raw.get("n_samples")
        out.append(
            {
                "fraction": fraction,
                "n_samples": int(n_samples) if isinstance(n_samples, (int, float)) and not isinstance(n_samples, bool) else None,
                "train_f1": _num(raw.get("train_f1")),
                "val_f1": _num(raw.get("val_f1")),
                "gray_zone_rate": _num(raw.get("gray_zone_rate")),
            }
        )
    out.sort(key=lambda p: p["fraction"])
    return out


def diagnose_learning_curve(points: Iterable[Mapping[str, Any]]) -> tuple[str, str]:
    """return (diagnosis, rationale) for learning-curve points."""
    usable = [
        p
        for p in normalize_points(points)
        if p["train_f1"] is not None and p["val_f1"] is not None
    ]
    if len(usable) < 2:
        return (
            DIAGNOSIS_INSUFFICIENT,
            "fewer than two learning-curve points carry both train_f1 and val_f1",
        )
    first, last = usable[0], usable[-1]
    val_gain = last["val_f1"] - first["val_f1"]
    gap = last["train_f1"] - last["val_f1"]
    span = f"fraction {first['fraction']:g} to {last['fraction']:g}"
    if val_gain >= VAL_GAIN_MIN:
        return (
            DIAGNOSIS_DATA,
            f"validation micro_f1 rose by {val_gain:.3f} from {span} "
            f"(threshold {VAL_GAIN_MIN:g}), so more labeled data still helps",
        )
    if gap >= GAP_DATA_MIN:
        return (
            DIAGNOSIS_DATA,
            f"validation micro_f1 changed by {val_gain:.3f} from {span}, but the "
            f"train-validation gap at the largest fraction is {gap:.3f} "
            f"(threshold {GAP_DATA_MIN:g}), so the model overfits the labels it has",
        )
    if gap < GAP_CLOSE_MAX and last["train_f1"] < TRAIN_FIT_MIN:
        return (
            DIAGNOSIS_CAPACITY,
            f"validation micro_f1 changed by {val_gain:.3f} from {span} and training "
            f"micro_f1 is {last['train_f1']:.3f} (below {TRAIN_FIT_MIN:g}) with a "
            f"train-validation gap of {gap:.3f}, so model capacity is the limit",
        )
    return (
        DIAGNOSIS_BALANCED,
        f"validation micro_f1 changed by {val_gain:.3f} from {span} and the "
        f"train-validation gap is {gap:.3f}, so neither more data nor more "
        "capacity is the clear limit",
    )


def record_learning_curve(
    state_dir: str | Path,
    classifier: str,
    points: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """compute the diagnosis for points and persist the learning-curve record."""
    rows = normalize_points(points)
    diagnosis, rationale = diagnose_learning_curve(rows)
    record = {
        "classifier": classifier,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnosis": diagnosis,
        "rationale": rationale,
        "points": rows,
    }
    path = learning_dir(state_dir) / f"{_safe_name(classifier)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return record


def read_learning_curves(state_dir: str | Path) -> dict[str, dict[str, Any]]:
    """all recorded learning curves keyed by classifier (read-only)."""
    base = learning_dir(state_dir)
    out: dict[str, dict[str, Any]] = {}
    if not base.is_dir():
        return out
    for path in sorted(base.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("classifier"), str):
            out[data["classifier"]] = data
    return out


def empty_learning_curve(classifier: str | None) -> dict[str, Any]:
    return {
        "classifier": classifier,
        "generated_at": None,
        "diagnosis": DIAGNOSIS_INSUFFICIENT,
        "rationale": "no learning-curve record has been recorded yet",
        "points": [],
    }


def append_learning_point(
    state_dir: str | Path,
    classifier: str,
    point: Mapping[str, Any],
) -> dict[str, Any] | None:
    """append one observed point (train, loop round, or search trial) to a classifier curve.

    the point keeps the learning-curve fields (fraction, n_samples, train_f1, val_f1,
    gray_zone_rate) plus optional provenance (source, round, trial). earlier points for
    the same classifier are kept, so repeated runs build a curve over training-set size.
    points that share a fraction are ordered by n_samples. recording never raises:
    a dashboard write failure must not fail training, the loop, or search.
    """
    try:
        path = learning_dir(state_dir) / f"{_safe_name(classifier)}.json"
        previous: list[dict[str, Any]] = []
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if isinstance(data, dict) and isinstance(data.get("points"), list):
                previous = [dict(p) for p in data["points"] if isinstance(p, Mapping)]
        row = _normalize_observed_point(point)
        if row is None:
            return None
        rows = previous + [row]
        _rescale_size_fractions(rows)
        rows.sort(key=lambda p: (float(p.get("fraction", 0.0)), p.get("n_samples") or 0))
        record = record_learning_curve(state_dir, classifier, rows)
        # record_learning_curve normalizes to the chart fields; restore provenance.
        record["points"] = _merge_provenance(record["points"], rows)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return record
    except Exception:
        return None


_PROVENANCE_KEYS = ("source", "round", "trial")


def _normalize_observed_point(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    rows = normalize_points([raw])
    if not rows:
        return None
    row = rows[0]
    for key in _PROVENANCE_KEYS:
        if key in raw and raw[key] is not None:
            row[key] = raw[key]
    return row


def _merge_provenance(
    normalized: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for base, src in zip(normalized, rows):
        merged = dict(base)
        for key in _PROVENANCE_KEYS:
            if key in src:
                merged[key] = src[key]
        out.append(merged)
    return out


def record_run_learning_point(
    state_dir: str | Path | None,
    classifier: str,
    *,
    source: str,
    n_samples: int | None,
    fraction: float | None = None,
    train_f1: float | None = None,
    val_f1: float | None = None,
    gray_zone_rate: float | None = None,
    round_index: int | None = None,
    trial: str | None = None,
) -> dict[str, Any] | None:
    """record one run observation; missing optional metrics are stored as null."""
    if state_dir is None:
        return None
    if fraction is None:
        fraction = 1.0
    point: dict[str, Any] = {
        "fraction": fraction,
        "n_samples": n_samples,
        "train_f1": train_f1,
        "val_f1": val_f1,
        "gray_zone_rate": gray_zone_rate,
        "source": source,
    }
    if round_index is not None:
        point["round"] = round_index
    if trial is not None:
        point["trial"] = trial
    return append_learning_point(state_dir, classifier, point)


def _rescale_size_fractions(rows: list[dict[str, Any]]) -> None:
    """set fraction = n_samples / largest n_samples for train and loop points.

    train and loop observations have no built-in data fraction, so their x position is
    the training-set size relative to the largest recorded size. search trials keep
    their own rung data_fraction.
    """
    sized = [
        r
        for r in rows
        if r.get("source") in ("train", "loop") and isinstance(r.get("n_samples"), int)
    ]
    largest = max((r["n_samples"] for r in sized), default=0)
    if largest <= 0:
        return
    for r in sized:
        r["fraction"] = round(r["n_samples"] / largest, 4)
