"""strict declarative gate_spec.json parser and validator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping

GATE_SPEC_SCHEMA_VERSION = "hc.gate.v1"
ALLOWED_METRICS = ("micro_f1", "f1", "balanced_accuracy")
ALLOWED_GATE_SPEC_KEYS = frozenset(
    {
        "schema_version",
        "classifier",
        "metric",
        "recall_floor",
        "worst_fold_recall_floor",
        "fpr_guard",
        "champion",
        "locked_test_sha256",
        "seed",
        "gray_margin",
        "min_bal_f1_delta",
        "min_auc_delta",
        "min_unseen_f1_delta",
        "min_zero_llm_pct",
        "max_hr_misses",
        "require_zero_overlap",
        "require_onnx_parity",
        "require_hygiene",
    }
)


class GateSpecError(ValueError):
    """raised when gate_spec.json fails strict schema validation."""


@dataclass(frozen=True)
class GateSpec:
    schema_version: str = GATE_SPEC_SCHEMA_VERSION
    classifier: str = "classifier"
    metric: str = "micro_f1"
    recall_floor: float = 0.95
    worst_fold_recall_floor: float | None = 0.90
    fpr_guard: float | None = None
    champion: dict[str, Any] | None = None
    locked_test_sha256: str | None = None
    seed: int = 42
    gray_margin: float = 0.08
    min_bal_f1_delta: float = 0.0
    min_auc_delta: float = 0.0
    min_unseen_f1_delta: float = 0.0
    min_zero_llm_pct: float = 0.0
    max_hr_misses: int | None = None
    require_zero_overlap: bool = True
    require_onnx_parity: bool = True
    require_hygiene: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "classifier": self.classifier,
            "metric": self.metric,
            "recall_floor": self.recall_floor,
            "seed": self.seed,
            "gray_margin": self.gray_margin,
            "min_bal_f1_delta": self.min_bal_f1_delta,
            "min_auc_delta": self.min_auc_delta,
            "min_unseen_f1_delta": self.min_unseen_f1_delta,
            "min_zero_llm_pct": self.min_zero_llm_pct,
            "require_zero_overlap": self.require_zero_overlap,
            "require_onnx_parity": self.require_onnx_parity,
            "require_hygiene": self.require_hygiene,
        }
        if self.worst_fold_recall_floor is not None:
            out["worst_fold_recall_floor"] = self.worst_fold_recall_floor
        if self.fpr_guard is not None:
            out["fpr_guard"] = self.fpr_guard
        if self.champion is not None:
            out["champion"] = dict(self.champion)
        if self.locked_test_sha256 is not None:
            out["locked_test_sha256"] = self.locked_test_sha256
        if self.max_hr_misses is not None:
            out["max_hr_misses"] = self.max_hr_misses
        return out


def _check_float(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GateSpecError(f"{name} must be a number, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise GateSpecError(f"{name} must be finite, got {val!r}")
    if lo is not None and fval < lo:
        raise GateSpecError(f"{name} must be >= {lo}, got {fval}")
    if hi is not None and fval > hi:
        raise GateSpecError(f"{name} must be <= {hi}, got {fval}")
    return fval


def parse_gate_spec(raw: Mapping[str, Any]) -> GateSpec:
    """strictly validate gate_spec.json, rejecting unknown keys and bad types."""
    if not isinstance(raw, Mapping):
        raise GateSpecError("gate_spec must be a JSON object")
    unknown = sorted(set(raw.keys()) - ALLOWED_GATE_SPEC_KEYS)
    if unknown:
        raise GateSpecError(f"unknown gate_spec keys: {unknown}")

    schema_version = str(raw.get("schema_version", GATE_SPEC_SCHEMA_VERSION))
    if schema_version != GATE_SPEC_SCHEMA_VERSION:
        raise GateSpecError(
            f"gate_spec schema_version must be {GATE_SPEC_SCHEMA_VERSION!r}, got {schema_version!r}"
        )
    classifier = str(raw.get("classifier", "classifier")).strip()
    if not classifier:
        raise GateSpecError("classifier must be a non-empty string")
    metric = str(raw.get("metric", "micro_f1"))
    if metric not in ALLOWED_METRICS:
        raise GateSpecError(f"metric must be one of {ALLOWED_METRICS}, got {metric!r}")

    recall_floor = _check_float(raw.get("recall_floor", 0.95), "recall_floor", lo=0.0, hi=1.0)
    raw_wf = raw.get("worst_fold_recall_floor", 0.90)
    worst_fold_recall_floor = (
        None if raw_wf is None else _check_float(raw_wf, "worst_fold_recall_floor", lo=0.0, hi=1.0)
    )
    raw_fpr = raw.get("fpr_guard")
    fpr_guard = None if raw_fpr is None else _check_float(raw_fpr, "fpr_guard", lo=0.0, hi=1.0)

    raw_champ = raw.get("champion")
    if raw_champ is not None and not isinstance(raw_champ, Mapping):
        raise GateSpecError("champion must be a JSON object")
    champion = dict(raw_champ) if isinstance(raw_champ, Mapping) else None

    raw_sha = raw.get("locked_test_sha256")
    if raw_sha is None:
        locked_test_sha256 = None
    elif not isinstance(raw_sha, str) or len(raw_sha) != 64 or any(c not in "0123456789abcdef" for c in raw_sha):
        raise GateSpecError("locked_test_sha256 must be a 64-char lowercase hex SHA-256 digest")
    else:
        locked_test_sha256 = raw_sha

    raw_seed = raw.get("seed", 42)
    if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
        raise GateSpecError("seed must be an integer")

    gray_margin = _check_float(raw.get("gray_margin", 0.08), "gray_margin", lo=0.0, hi=0.5)
    min_bal_f1_delta = _check_float(raw.get("min_bal_f1_delta", 0.0), "min_bal_f1_delta", lo=-1.0, hi=1.0)
    min_auc_delta = _check_float(raw.get("min_auc_delta", 0.0), "min_auc_delta", lo=-1.0, hi=1.0)
    min_unseen_f1_delta = _check_float(raw.get("min_unseen_f1_delta", 0.0), "min_unseen_f1_delta", lo=-1.0, hi=1.0)
    min_zero_llm_pct = _check_float(raw.get("min_zero_llm_pct", 0.0), "min_zero_llm_pct", lo=0.0, hi=100.0)

    raw_misses = raw.get("max_hr_misses")
    if raw_misses is None:
        max_hr_misses = None
    elif isinstance(raw_misses, bool) or not isinstance(raw_misses, int) or raw_misses < 0:
        raise GateSpecError("max_hr_misses must be a non-negative integer")
    else:
        max_hr_misses = int(raw_misses)

    for bkey in ("require_zero_overlap", "require_onnx_parity", "require_hygiene"):
        val = raw.get(bkey, True)
        if not isinstance(val, bool):
            raise GateSpecError(f"{bkey} must be a boolean")

    return GateSpec(
        schema_version=schema_version,
        classifier=classifier,
        metric=metric,
        recall_floor=recall_floor,
        worst_fold_recall_floor=worst_fold_recall_floor,
        fpr_guard=fpr_guard,
        champion=champion,
        locked_test_sha256=locked_test_sha256,
        seed=int(raw_seed),
        gray_margin=gray_margin,
        min_bal_f1_delta=min_bal_f1_delta,
        min_auc_delta=min_auc_delta,
        min_unseen_f1_delta=min_unseen_f1_delta,
        min_zero_llm_pct=min_zero_llm_pct,
        max_hr_misses=max_hr_misses,
        require_zero_overlap=bool(raw.get("require_zero_overlap", True)),
        require_onnx_parity=bool(raw.get("require_onnx_parity", True)),
        require_hygiene=bool(raw.get("require_hygiene", True)),
    )


def load_gate_spec(path: str | Path) -> GateSpec:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return parse_gate_spec(raw)
