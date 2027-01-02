"""hc gate calibrate: grouped OOF-only threshold calibration and frozen selection.json."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_classifier.bundles.manifest import canonical_json_bytes
from hybrid_classifier.gate.labels import require_both_classes, resolve_labels
from hybrid_classifier.gate.metrics import binary_metrics, fold_recalls
from hybrid_classifier.gate.spec import GateSpec, GateSpecError


class CalibrationError(ValueError):
    """raised when OOF threshold calibration cannot satisfy declared floors or invariants."""


@dataclass(frozen=True)
class CalibratedSelection:
    classifier: str
    cycle: str
    seed: int
    recipe: str
    recipe_sha256: str
    selection_split: str
    winner: str
    thr_bal: float
    thr_hr: float
    gray_band: dict[str, list[float]]
    locked_test_sha256: str | None
    test_read_during_selection: bool
    allow_judge: bool
    metric: str
    oof_balanced: dict[str, Any]
    oof_high_recall: dict[str, Any]
    oof_fold_recalls: dict[str, float]
    worst_fold_recall: float
    fpr_guard: float | None
    selection_sha256: str = ""
    selection_path: Path | None = None
    label_mapping: dict[str, Any] | None = None

    def to_payload(self, *, include_sha: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "hc.selection.v1",
            "classifier": self.classifier,
            "cycle": self.cycle,
            "seed": self.seed,
            "recipe": self.recipe,
            "recipe_sha256": self.recipe_sha256,
            "selection_split": self.selection_split,
            "winner": self.winner,
            "thr_bal": self.thr_bal,
            "thr_hr": self.thr_hr,
            "gray_band": {k: list(v) for k, v in self.gray_band.items()},
            "locked_test_sha256": self.locked_test_sha256,
            "test_read_during_selection": False,
            "allow_judge": False,
            "metric": self.metric,
            "oof_metrics": {
                "balanced": dict(self.oof_balanced),
                "high_recall": dict(self.oof_high_recall),
                "fold_recalls": dict(self.oof_fold_recalls),
                "worst_fold_recall": self.worst_fold_recall,
            },
            "fpr_guard": self.fpr_guard,
        }
        if self.label_mapping is not None:
            payload["label_mapping"] = dict(self.label_mapping)
        if include_sha and self.selection_sha256:
            payload["selection_sha256"] = self.selection_sha256
        return payload

    def to_dict(self) -> dict[str, Any]:
        return self.to_payload(include_sha=True)


def _select_thr_bal(y: Sequence[int], probs: Sequence[float], metric: str) -> float:
    best_score = -1.0
    best_thr = 0.5
    for step in range(10, 191):  # 0.050 .. 0.950 step 0.005
        thr = round(step * 0.005, 4)
        m = binary_metrics(y, probs, thr)
        score = float(m[metric])
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and abs(thr - 0.5) < abs(best_thr - 0.5)
        ):
            best_score = score
            best_thr = thr
    return best_thr


def _select_thr_hr(
    y: Sequence[int],
    probs: Sequence[float],
    folds: Sequence[Any],
    thr_bal: float,
    spec: GateSpec,
    fpr_guard: float | None,
) -> float:
    """select highest threshold <= thr_bal meeting recall_floor, worst_fold_recall_floor, and fpr_guard."""
    max_step = max(1, int(round(thr_bal / 0.002)))
    grid = [
        round(step * 0.002, 4)
        for step in range(1, max_step + 1)
        if round(step * 0.002, 4) <= thr_bal + 1e-9
    ]
    if not grid:
        grid = [min(0.002, thr_bal)]

    def _eval(t: float) -> tuple[float, float, float]:
        m = binary_metrics(y, probs, t)
        recs = fold_recalls(y, probs, folds, t)
        wf = min(recs.values()) if recs else float(m["recall"])
        return float(m["recall"]), wf, float(m["fpr"])

    strict_candidates: list[float] = []
    recall_only_candidates: list[float] = []
    for t in grid:
        rec, wf, fpr = _eval(t)
        if rec + 1e-12 < spec.recall_floor:
            continue
        if fpr_guard is not None and fpr > fpr_guard + 1e-12:
            continue
        recall_only_candidates.append(t)
        if spec.worst_fold_recall_floor is None or wf + 1e-12 >= spec.worst_fold_recall_floor:
            strict_candidates.append(t)

    if strict_candidates:
        return max(strict_candidates)
    if recall_only_candidates and spec.recall_floor < 1.0:
        return max(recall_only_candidates)

    if spec.recall_floor >= 1.0:
        pos_probs = [float(p) for yi, p in zip(y, probs) if yi == 1]
        if pos_probs:
            t_veto = min(thr_bal, max(0.0, math.floor(min(pos_probs) * 1000.0) / 1000.0))
            rec, wf, fpr = _eval(t_veto)
            if rec >= 1.0 - 1e-12 and (fpr_guard is None or fpr <= fpr_guard + 1e-12):
                return round(t_veto, 6)

    raise CalibrationError(
        f"no threshold <= thr_bal ({thr_bal}) satisfies recall_floor={spec.recall_floor}"
        + (f", worst_fold_recall_floor={spec.worst_fold_recall_floor}" if spec.worst_fold_recall_floor is not None else "")
        + (f", fpr_guard={fpr_guard:.4f}" if fpr_guard is not None else "")
    )


def compute_selection_sha256(selection_obj: Mapping[str, Any]) -> str:
    """canonical SHA-256 of selection.json excluding the embedded selection_sha256 key."""
    base = {k: v for k, v in selection_obj.items() if k != "selection_sha256"}
    return hashlib.sha256(canonical_json_bytes(base)).hexdigest()


def calibrate_oof(
    *,
    y: Sequence[int],
    probs: Sequence[float],
    folds: Sequence[Any],
    spec: GateSpec,
    classifier: str | None = None,
    cycle: str = "cycle1",
    recipe: str = "cpu-fast",
    recipe_sha256: str = "",
    winner: str = "candidate",
    locked_test_sha256: str | None = None,
    champion_oof_probs: Sequence[float] | None = None,
    champion_thr_hr: float | None = None,
    output_dir: str | Path | None = None,
    label_mapping: Mapping[str, Any] | None = None,
) -> CalibratedSelection:
    """run grouped OOF-only calibration and optionally freeze selection.json + selection.sha256."""
    if len(y) == 0:
        raise CalibrationError(
            "OOF dataset is empty or unlabeled; provide 'y', 'label', or 'labels' with both positive and negative classes"
        )
    if len(y) != len(probs) or len(y) != len(folds):
        raise CalibrationError("y, probs, and folds must be non-empty sequences of equal length")
    try:
        require_both_classes(y, "OOF")
    except ValueError as exc:
        raise CalibrationError(str(exc)) from exc

    fpr_limits: list[float] = []
    if spec.fpr_guard is not None:
        fpr_limits.append(spec.fpr_guard)
    if champion_oof_probs is not None and champion_thr_hr is not None:
        champ_m = binary_metrics(y, champion_oof_probs, champion_thr_hr)
        fpr_limits.append(min(1.0, float(champ_m["fpr"]) + 0.05))
    fpr_guard = min(fpr_limits) if fpr_limits else None

    thr_bal = _select_thr_bal(y, probs, spec.metric)
    thr_hr = _select_thr_hr(y, probs, folds, thr_bal, spec, fpr_guard)
    if thr_hr > thr_bal + 1e-12:
        raise CalibrationError(f"invariant violated: thr_hr ({thr_hr}) > thr_bal ({thr_bal})")

    gm = spec.gray_margin
    gb_bal = [round(max(0.0, thr_bal - gm), 6), round(min(1.0, thr_bal + gm), 6)]
    gb_hr = [round(max(0.0, thr_hr - gm), 6), round(min(1.0, thr_hr + gm), 6)]

    oof_bal = binary_metrics(y, probs, thr_bal, (gb_bal[0], gb_bal[1]))
    oof_hr = binary_metrics(y, probs, thr_hr, (gb_hr[0], gb_hr[1]))
    f_recs = fold_recalls(y, probs, folds, thr_hr)
    wf_rec = round(min(f_recs.values()), 4) if f_recs else float(oof_hr["recall"])

    draft = CalibratedSelection(
        classifier=classifier or spec.classifier,
        cycle=cycle,
        seed=spec.seed,
        recipe=recipe,
        recipe_sha256=recipe_sha256,
        selection_split="grouped_oof",
        winner=winner,
        thr_bal=thr_bal,
        thr_hr=thr_hr,
        gray_band={"balanced": gb_bal, "high_recall": gb_hr},
        locked_test_sha256=locked_test_sha256 or spec.locked_test_sha256,
        test_read_during_selection=False,
        allow_judge=False,
        metric=spec.metric,
        oof_balanced=oof_bal,
        oof_high_recall=oof_hr,
        oof_fold_recalls={k: round(v, 4) for k, v in f_recs.items()},
        worst_fold_recall=wf_rec,
        fpr_guard=round(fpr_guard, 6) if fpr_guard is not None else None,
        label_mapping=dict(label_mapping) if label_mapping is not None else {"positive": 1, "negative": 0},
    )
    digest = compute_selection_sha256(draft.to_payload(include_sha=False))
    final = replace(draft, selection_sha256=digest, selection_path=None)

    sel_path: Path | None = None
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        sel_path = out / "selection.json"
        sel_path.write_bytes(canonical_json_bytes(final.to_dict()) + b"\n")
        (out / "selection.sha256").write_text(f"{digest}\n", encoding="utf-8")

    return replace(final, selection_path=sel_path)


def load_oof_table(path: str | Path, *, pos_label: str | None = None) -> dict[str, Any]:
    """load OOF labels, probabilities, and fold IDs from JSON or JSONL (never reads test splits)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise GateSpecError("OOF dataset is empty or unlabeled; provide rows with 'y', 'label', or 'labels'")
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise GateSpecError("OOF JSON must be an object with y, probs, folds")
        key = next((k for k in ("y", "label", "labels") if k in obj), None)
        if key is None:
            raise GateSpecError("OOF dataset is unlabeled; OOF JSON must contain 'y', 'label', or 'labels'")
        values = obj[key]
        if not isinstance(values, list):
            raise GateSpecError(f"OOF JSON '{key}' must be a list")
        stored = obj.get("label_mapping")
        try:
            y, mapping = resolve_labels(
                [{key: v} for v in values],
                pos_label,
                dataset="OOF",
                frozen=stored,
            )
        except ValueError as exc:
            raise GateSpecError(str(exc)) from exc
        probs = [float(v) for v in obj["probs"]]
        folds = list(obj["folds"])
        out: dict[str, Any] = {"y": y, "probs": probs, "folds": folds, "label_mapping": mapping}
        if "champion_oof_probs" in obj:
            out["champion_oof_probs"] = [float(v) for v in obj["champion_oof_probs"]]
        if "champion_thr_hr" in obj:
            out["champion_thr_hr"] = float(obj["champion_thr_hr"])
        return out

    label_rows: list[Any] = []
    line_numbers: list[int] = []
    p_list: list[float] = []
    f_list: list[Any] = []
    champ_list: list[float] = []
    for idx, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise GateSpecError(f"OOF JSONL line {idx} must be an object with 'y', 'label', or 'labels'")
        label_rows.append(row)
        line_numbers.append(idx)
        prob = float(row.get("prob", row.get("oof_prob")))
        fold = row.get("fold", row.get("group", 0))
        p_list.append(prob)
        f_list.append(fold)
        if "champion_prob" in row:
            champ_list.append(float(row["champion_prob"]))
    try:
        y_list, mapping = resolve_labels(label_rows, pos_label, dataset="OOF", line_numbers=line_numbers)
    except ValueError as exc:
        raise GateSpecError(str(exc)) from exc
    out = {"y": y_list, "probs": p_list, "folds": f_list, "label_mapping": mapping}
    if len(champ_list) == len(y_list) and champ_list:
        out["champion_oof_probs"] = champ_list
    return out
