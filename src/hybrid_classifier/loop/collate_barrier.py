"""collate barrier: quorum, quarantine, frozen-validation recalibration, drift gates."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator
from hybrid_classifier.calibration.strategies import NoopCalibrator, PlattCalibrator
from hybrid_classifier.calibration.temperature import TemperatureCalibrator
from hybrid_classifier.config.presets import BUILTIN_PRESETS
from hybrid_classifier.loop.drift_gates import DriftGateConfig, DriftGateReport, evaluate_drift_gates
from hybrid_classifier.loop.manifests import (
    ArtifactFileRef,
    LineageEnvelope,
    ShardManifest,
    WaveManifest,
    sha256_file,
)
from hybrid_classifier.models import OperatingProfile, ThresholdBand

CalibrationMethod = Literal["none", "temperature", "platt"]
CALIBRATION_METHODS: tuple[str, ...] = ("none", "temperature", "platt")
Precedence = Literal["source_overrides_class", "class_overrides_source", "most_conservative"]
PRECEDENCE_MODES: tuple[str, ...] = (
    "source_overrides_class",
    "class_overrides_source",
    "most_conservative",
)
CollateVerdict = Literal["promote", "shadow_only", "paused_for_debug", "rejected"]
PROFILE_NAMES: tuple[str, ...] = ("recall", "balanced", "precision")

_POSITIVE = "1"


@dataclass(frozen=True)
class CollateBarrierConfig:
    """collate barrier settings.

    source_vs_class_precedence decides which threshold band wins when a row has
    both a per-source band and a per-class band:
    - source_overrides_class (default): the per-source band wins. This matches
      hc 0.2.4, where source_bands overrides class_bands.
    - class_overrides_source: the per-class band wins.
    - most_conservative: the band with the higher accept edge (high) wins, so a
      row is accepted only if the stricter band accepts it.
    Quorum stance: strict_quorum defaults to true, so a missing shard is an
    explicit failure rather than "zero errors".
    """

    strict_quorum: bool = True
    shadow_only: bool = False
    require_reload_zero: bool = False
    reload_tolerance: float = 0.0
    calibration_method: CalibrationMethod = "temperature"
    source_vs_class_precedence: Precedence = "source_overrides_class"
    drift: DriftGateConfig = field(default_factory=DriftGateConfig)

    def __post_init__(self) -> None:
        if self.calibration_method not in CALIBRATION_METHODS:
            raise ValueError(
                f"calibration_method must be one of {CALIBRATION_METHODS}, got {self.calibration_method!r}"
            )
        if self.source_vs_class_precedence not in PRECEDENCE_MODES:
            raise ValueError(
                f"source_vs_class_precedence must be one of {PRECEDENCE_MODES}"
            )
        if not math.isfinite(self.reload_tolerance) or self.reload_tolerance < 0.0:
            raise ValueError("reload_tolerance must be finite and >= 0")


@dataclass
class CollateSummary:
    """structured collate result, serializable to --json-out."""

    wave_id: str
    quorum_passed: bool
    admitted_shards: list[str]
    quarantined_shards: dict[str, str]
    missing_shards: list[str]
    winner_shard_id: str | None
    calibration_method: str
    recalibrated_profiles: dict[str, dict[str, Any]]
    drift_gate_report: dict[str, Any]
    verdict: CollateVerdict
    lineage: dict[str, Any]
    test_metrics: dict[str, float] = field(default_factory=dict)
    routing_rates: dict[str, float] = field(default_factory=dict)
    reload_diff: float | None = None
    source_vs_class_precedence: str = "source_overrides_class"
    fit_split: str = "frozen_val"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_id": self.wave_id,
            "quorum_passed": self.quorum_passed,
            "admitted_shards": list(self.admitted_shards),
            "quarantined_shards": dict(self.quarantined_shards),
            "missing_shards": list(self.missing_shards),
            "winner_shard_id": self.winner_shard_id,
            "calibration_method": self.calibration_method,
            "recalibrated_profiles": {k: dict(v) for k, v in self.recalibrated_profiles.items()},
            "drift_gate_report": dict(self.drift_gate_report),
            "verdict": self.verdict,
            "lineage": dict(self.lineage),
            "test_metrics": dict(self.test_metrics),
            "routing_rates": dict(self.routing_rates),
            "reload_diff": self.reload_diff,
            "source_vs_class_precedence": self.source_vs_class_precedence,
            "fit_split": self.fit_split,
            "reasons": list(self.reasons),
        }


def resolve_band(
    *,
    source_band: ThresholdBand | None,
    class_band: ThresholdBand | None,
    default_band: ThresholdBand,
    precedence: Precedence = "source_overrides_class",
) -> ThresholdBand:
    """pick the band for a row that may carry a source band and a class band."""

    if precedence not in PRECEDENCE_MODES:
        raise ValueError(f"unknown precedence {precedence!r}")
    if source_band is None and class_band is None:
        return default_band
    if source_band is None:
        return class_band  # type: ignore[return-value]
    if class_band is None:
        return source_band
    if precedence == "source_overrides_class":
        return source_band
    if precedence == "class_overrides_source":
        return class_band
    return source_band if source_band.high >= class_band.high else class_band


def _safe_path(root: Path, ref: ArtifactFileRef) -> Path:
    return root / Path(*ref.rel_path.split("/"))


def verify_ref(root: Path, ref: ArtifactFileRef) -> str | None:
    """return None when the ref exists and matches its digest, else a reason."""

    path = _safe_path(root, ref)
    if not path.is_file():
        return f"missing file {ref.rel_path}"
    digest, size = sha256_file(path)
    if digest != ref.sha256:
        return f"sha256 mismatch for {ref.rel_path}"
    if size != ref.size_bytes:
        return f"size mismatch for {ref.rel_path}"
    return None


def load_probability_rows(path: Path) -> list[dict[str, Any]]:
    """load JSONL or JSON probability rows.

    Each row carries scores (dict label -> probability, or a single "score"),
    gold labels ("labels" list or "label"), and optional "slice" and "source".
    """

    text = path.read_text(encoding="utf-8")
    rows: list[Any]
    if path.suffix == ".json":
        raw = json.loads(text)
        rows = raw["rows"] if isinstance(raw, dict) else raw
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"probability row must be an object in {path.name}")
        if "scores" in row:
            scores = {str(k): float(v) for k, v in dict(row["scores"]).items()}
        elif "score" in row:
            scores = {_POSITIVE: float(row["score"])}
        else:
            raise ValueError(f"probability row lacks scores in {path.name}")
        for value in scores.values():
            if not math.isfinite(value):
                raise ValueError(f"non-finite score in {path.name}")
        if "labels" in row:
            labels = [str(x) for x in row["labels"]]
        elif "label" in row:
            labels = [_POSITIVE] if row["label"] in (1, "1", True, "pos", "positive") else []
        else:
            labels = []
        out.append(
            {
                "scores": scores,
                "labels": labels,
                "slice": row.get("slice"),
                "source": row.get("source"),
            }
        )
    return out


def _make_calibrator(method: str) -> Any:
    if method == "none":
        return NoopCalibrator()
    if method == "temperature":
        return TemperatureCalibrator()
    if method == "platt":
        return PlattCalibrator()
    raise ValueError(f"calibration_method must be one of {CALIBRATION_METHODS}")


def _profile(name: str) -> OperatingProfile:
    preset = BUILTIN_PRESETS[name]  # type: ignore[index]
    return OperatingProfile(
        name=name,
        preset=name,  # type: ignore[arg-type]
        default_band=preset.default_band,
        gray_fallback=preset.gray_fallback,
        preferred_error=preset.preferred_error,
    )


def _positive_score(scores: Mapping[str, float]) -> float:
    if _POSITIVE in scores:
        return float(scores[_POSITIVE])
    return max((float(v) for v in scores.values()), default=0.0)


def _binary_metrics(rows: Sequence[Mapping[str, Any]], calibrated: Sequence[Mapping[str, float]], band: ThresholdBand) -> tuple[dict[str, float], dict[str, float]]:
    tp = fp = fn = 0
    counts = {"accept": 0, "gray": 0, "reject": 0}
    for row, scores in zip(rows, calibrated):
        route = band.classify_score(_positive_score(scores))
        counts[route] += 1
        predicted = route == "accept" or (route == "gray" and False)
        gold = _POSITIVE in row["labels"] or any(lbl in scores and lbl in row["labels"] for lbl in row["labels"])
        if _POSITIVE not in scores:
            gold = bool(row["labels"])
        if predicted and gold:
            tp += 1
        elif predicted and not gold:
            fp += 1
        elif not predicted and gold:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = max(1, len(rows))
    metrics = {"micro_f1": f1, "precision": precision, "recall": recall}
    rates = {k: v / n for k, v in counts.items()}
    return metrics, rates


def _score_rows_for_bands(rows: Sequence[Mapping[str, Any]], calibrated: Sequence[Mapping[str, float]]) -> tuple[list[dict[str, float]], list[list[str]]]:
    scores = [{k: float(v) for k, v in s.items()} for s in calibrated]
    labels = [list(r["labels"]) for r in rows]
    return scores, labels


class CollateBarrier:
    """outer-loop barrier that decides a wave verdict without letting shards self-promote."""

    def __init__(self, config: CollateBarrierConfig | None = None) -> None:
        self.config = config or CollateBarrierConfig()

    def _quarantine_reason(self, root: Path, shard: ShardManifest) -> str | None:
        if shard.status in ("failed", "quarantined"):
            return f"status {shard.status}"
        if shard.label_coverage <= 0.0 or shard.n_samples <= 0:
            return "zero label coverage"
        refs: list[ArtifactFileRef] = list(shard.artifact_refs)
        if shard.prob_files is not None:
            refs.extend(
                r for r in (shard.prob_files.oof, shard.prob_files.val, shard.prob_files.test) if r is not None
            )
        for ref in refs:
            problem = verify_ref(root, ref)
            if problem is not None:
                return problem
        return None

    def run(
        self,
        wave_manifest_path: str | Path,
        *,
        history: Sequence[float] | None = None,
        slice_metrics: Mapping[str, Mapping[str, float]] | None = None,
        baseline_slice_metrics: Mapping[str, Mapping[str, float]] | None = None,
        reload_scores_path: str | Path | None = None,
        champion_metric: float | None = None,
    ) -> CollateSummary:
        cfg = self.config
        path = Path(wave_manifest_path)
        root = path.parent
        wave = WaveManifest.load(path)
        strict = cfg.strict_quorum

        missing = list(wave.missing_shard_ids())
        admitted: list[str] = []
        quarantined: dict[str, str] = {}
        paused = False
        shadow_shards = False
        for shard_id in wave.expected_shard_ids:
            shard = wave.shards.get(shard_id)
            if shard is None:
                quarantined[shard_id] = "missing shard"
                continue
            reason = self._quarantine_reason(root, shard)
            if reason is not None:
                quarantined[shard_id] = reason
                continue
            if shard.status == "paused_for_debug":
                paused = True
            if shard.status == "shadow_only":
                shadow_shards = True
            admitted.append(shard_id)

        quorum_min = wave.quorum_min_shards or len(wave.expected_shard_ids)
        reasons: list[str] = []
        if strict and missing:
            quorum_passed = False
            reasons.append(f"missing shards under strict quorum: {', '.join(missing)}")
        else:
            quorum_passed = len(admitted) >= quorum_min
            if not quorum_passed:
                reasons.append(f"admitted {len(admitted)} shards < quorum_min_shards {quorum_min}")

        winner: str | None = None
        best = -math.inf
        for shard_id in admitted:
            shard = wave.shards[shard_id]
            if shard.status != "completed":
                continue
            value = shard.metrics.get("micro_f1")
            if value is None and shard.metrics:
                value = next(iter(shard.metrics.values()))
            score = float(value) if value is not None else 0.0
            if winner is None or score > best:
                winner = shard_id
                best = score

        recalibrated: dict[str, dict[str, Any]] = {}
        test_metrics: dict[str, float] = {}
        routing: dict[str, float] = {}
        reload_diff: float | None = None
        fit_ok = True

        val_rows: list[dict[str, Any]] | None = None
        if wave.frozen_val_ref is None:
            fit_ok = False
            reasons.append("missing frozen_val_ref: recalibration requires the frozen validation split")
        else:
            problem = verify_ref(root, wave.frozen_val_ref)
            if problem is not None:
                fit_ok = False
                reasons.append(f"frozen validation split unusable: {problem}")
            else:
                val_rows = load_probability_rows(_safe_path(root, wave.frozen_val_ref))

        if fit_ok and val_rows is not None:
            calibrator = _make_calibrator(cfg.calibration_method)
            val_scores = [r["scores"] for r in val_rows]
            val_labels = [r["labels"] for r in val_rows]
            calibrator.fit(val_scores, val_labels)
            calibrated_val = calibrator.transform(val_scores)
            band_scores, band_labels = _score_rows_for_bands(val_rows, calibrated_val)
            calibrator_bands = BandCalibrator()
            bands: dict[str, ThresholdBand] = {}
            for name in PROFILE_NAMES:
                band = calibrator_bands.calibrate_band(
                    band_scores, band_labels, _profile(name), source_prefix="frozen_val"
                )
                bands[name] = band
                recalibrated[name] = {
                    "low": band.low,
                    "high": band.high,
                    "source": band.source,
                    "calibrator": calibrator.to_dict(),
                    "fit_split": "frozen_val",
                    "fit_rows": len(val_rows),
                }

            if wave.frozen_test_ref is not None:
                problem = verify_ref(root, wave.frozen_test_ref)
                if problem is not None:
                    reasons.append(f"frozen test split unusable: {problem}")
                    fit_ok = False
                else:
                    test_rows = load_probability_rows(_safe_path(root, wave.frozen_test_ref))
                    calibrated_test = calibrator.transform([r["scores"] for r in test_rows])
                    test_metrics, routing = _binary_metrics(test_rows, calibrated_test, bands["balanced"])
                    if slice_metrics is None:
                        slice_metrics = _slice_metrics(test_rows, calibrated_test, bands["balanced"])

        if cfg.require_reload_zero:
            reload_path = Path(reload_scores_path) if reload_scores_path is not None else root / "reload_scores.jsonl"
            recorded_ref = wave.frozen_val_ref
            if recorded_ref is None or not reload_path.is_file():
                fit_ok = False
                reasons.append("reload check failed closed: recorded or reloaded scores missing")
            else:
                recorded = load_probability_rows(_safe_path(root, recorded_ref))
                reloaded = load_probability_rows(reload_path)
                if len(recorded) != len(reloaded):
                    reload_diff = math.inf
                else:
                    reload_diff = 0.0
                    for a, b in zip(recorded, reloaded):
                        keys = set(a["scores"]) | set(b["scores"])
                        for key in keys:
                            diff = abs(float(a["scores"].get(key, 0.0)) - float(b["scores"].get(key, 0.0)))
                            reload_diff = max(reload_diff, diff)
                if not math.isfinite(reload_diff) or reload_diff > cfg.reload_tolerance:
                    fit_ok = False
                    reasons.append(f"reload_diff={reload_diff} exceeds tolerance {cfg.reload_tolerance}")

        drift: DriftGateReport = evaluate_drift_gates(
            cfg.drift,
            holdout_metrics=test_metrics or None,
            history=history,
            routing_rates=routing or None,
            slice_metrics=slice_metrics,
            baseline_slice_metrics=baseline_slice_metrics,
            wave=wave,
            admitted_shard_ids=tuple(admitted),
        )

        shadow = cfg.shadow_only or wave.shadow_only or shadow_shards
        verdict: CollateVerdict
        if not quorum_passed or not fit_ok:
            verdict = "rejected"
        elif shadow:
            verdict = "shadow_only"
        elif paused:
            verdict = "paused_for_debug"
        elif not drift.passed:
            verdict = "paused_for_debug"
            reasons.append("drift gates failed: " + ", ".join(drift.failed_checks()))
        elif champion_metric is not None and test_metrics.get("micro_f1", 0.0) - champion_metric <= 0.0:
            verdict = "paused_for_debug"
            reasons.append("delta versus champion is not positive")
        elif winner is None:
            verdict = "paused_for_debug"
            reasons.append("no completed shard eligible to win")
        else:
            verdict = "promote"

        lineage: LineageEnvelope = wave.lineage
        return CollateSummary(
            wave_id=wave.wave_id,
            quorum_passed=quorum_passed,
            admitted_shards=admitted,
            quarantined_shards=quarantined,
            missing_shards=missing,
            winner_shard_id=winner,
            calibration_method=cfg.calibration_method,
            recalibrated_profiles=recalibrated,
            drift_gate_report=drift.to_dict(),
            verdict=verdict,
            lineage=lineage.to_dict(),
            test_metrics=test_metrics,
            routing_rates=routing,
            reload_diff=None if reload_diff is None or not math.isfinite(reload_diff) else reload_diff,
            source_vs_class_precedence=cfg.source_vs_class_precedence,
            reasons=reasons,
        )


def _slice_metrics(
    rows: Sequence[Mapping[str, Any]],
    calibrated: Sequence[Mapping[str, float]],
    band: ThresholdBand,
) -> dict[str, dict[str, float]]:
    groups: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        name = row.get("slice")
        if isinstance(name, str) and name:
            groups.setdefault(name, []).append(idx)
    out: dict[str, dict[str, float]] = {}
    for name, idxs in groups.items():
        metrics, _ = _binary_metrics([rows[i] for i in idxs], [calibrated[i] for i in idxs], band)
        out[name] = metrics
    return out
