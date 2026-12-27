"""native 1st/2nd cycle derivatives, readiness gates, and simultaneous multi-profile scoring."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from hybrid_classifier.config.presets import BUILTIN_PRESETS, PresetKind
from hybrid_classifier.models import ThresholdBand

LoopGateAction = Literal[
    "promote_shadow",
    "promote_live",
    "needs_more_data",
    "paused_for_debug",
    "continue",
]
PROFILE_ORDER: tuple[PresetKind, ...] = ("recall", "balanced", "precision")


@dataclass(frozen=True)
class CycleMetricPoint:
    """one completed training cycle measurement for derivative and gate calculation."""

    cycle: int
    metric_name: str
    metric_value: float
    compute_hours: float
    dataset_version: int
    eval_hash: str
    train_metric: float | None = None
    gray_zone_rate: float | None = None
    min_class_support: int | None = None

    def __post_init__(self) -> None:
        if self.cycle < 1:
            raise ValueError("cycle must be >= 1")
        if self.compute_hours < 0.0:
            raise ValueError("compute_hours must be >= 0.0")
        if self.dataset_version < 0:
            raise ValueError("dataset_version must be >= 0")
        if not self.eval_hash or not str(self.eval_hash).strip():
            raise ValueError("eval_hash must be non-empty")
        if self.gray_zone_rate is not None and not (0.0 <= self.gray_zone_rate <= 1.0):
            raise ValueError(
                f"gray_zone_rate must be in [0.0, 1.0], got {self.gray_zone_rate}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CycleMetricPoint:
        """deserialize one cycle metric point from a JSON object."""
        required = (
            "cycle",
            "metric_name",
            "metric_value",
            "compute_hours",
            "dataset_version",
            "eval_hash",
        )
        missing = [k for k in required if k not in data or data[k] is None]
        if missing:
            raise ValueError(f"cycle metric point missing required field(s): {missing}")
        return cls(
            cycle=int(data["cycle"]),
            metric_name=str(data["metric_name"]),
            metric_value=float(data["metric_value"]),
            compute_hours=float(data["compute_hours"]),
            dataset_version=int(data["dataset_version"]),
            eval_hash=str(data["eval_hash"]),
            train_metric=(
                float(data["train_metric"])
                if data.get("train_metric") is not None
                else None
            ),
            gray_zone_rate=(
                float(data["gray_zone_rate"])
                if data.get("gray_zone_rate") is not None
                else None
            ),
            min_class_support=(
                int(data["min_class_support"])
                if data.get("min_class_support") is not None
                else None
            ),
        )


def load_cycle_history(path: str | Path) -> list[CycleMetricPoint]:
    """load cycle metric points from a JSON list, JSON object, or JSONL file."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"cycle history file not found: {file_path}")
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    records: list[Mapping[str, Any]]
    try:
        parsed = json.loads(raw)
    except ValueError:
        records = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"invalid JSON in {file_path} at line {idx}: {exc}"
                ) from exc
            if not isinstance(obj, Mapping):
                raise ValueError(
                    f"expected JSON object in {file_path} at line {idx}"
                )
            records.append(obj)
    else:
        if isinstance(parsed, list):
            if not all(isinstance(item, Mapping) for item in parsed):
                raise ValueError(f"every entry in {file_path} must be a JSON object")
            records = list(parsed)
        elif isinstance(parsed, Mapping):
            container = parsed.get("history")
            if container is None:
                container = parsed.get("cycles")
            if not isinstance(container, list) or not all(
                isinstance(item, Mapping) for item in container
            ):
                raise ValueError(
                    f"JSON object in {file_path} must contain a list under 'history' or 'cycles'"
                )
            records = list(container)
        else:
            raise ValueError(
                f"expected JSON list, JSON object with 'history'/'cycles', or JSONL in {file_path}"
            )
    return [CycleMetricPoint.from_dict(rec) for rec in records]


@dataclass(frozen=True)
class CycleProgress:
    """1st derivative, rate per compute-hour, and 2nd derivative for one cycle."""

    cycle: int
    metric_name: str
    metric_value: float
    delta_metric: float | None
    rate_per_hour: float | None
    acceleration: float | None
    train_eval_gap: float | None
    compute_hours: float
    dataset_version: int
    eval_hash: str
    gray_zone_rate: float | None = None
    delta_gray_zone_rate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "delta_metric": self.delta_metric,
            "rate_per_hour": self.rate_per_hour,
            "acceleration": self.acceleration,
            "train_eval_gap": self.train_eval_gap,
            "compute_hours": self.compute_hours,
            "dataset_version": self.dataset_version,
            "eval_hash": self.eval_hash,
            "gray_zone_rate": self.gray_zone_rate,
            "delta_gray_zone_rate": self.delta_gray_zone_rate,
        }


@dataclass(frozen=True)
class LoopGateDecision:
    """structured readiness gate outcome with human-readable reasons."""

    action: LoopGateAction
    reasons: tuple[str, ...]
    progress: CycleProgress
    target_metric: float
    gap_to_target: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reasons": list(self.reasons),
            "progress": self.progress.to_dict(),
            "target_metric": self.target_metric,
            "gap_to_target": self.gap_to_target,
        }


def _validate_and_order_history(
    history: Sequence[CycleMetricPoint],
    *,
    allow_split_drift: bool = False,
    sort_by_cycle: bool = True,
) -> list[CycleMetricPoint]:
    """validate cycle uniqueness, ordering, and split consistency across history."""

    if not history:
        return []

    seen_cycles: set[int] = set()
    for pt in history:
        if pt.cycle in seen_cycles:
            raise ValueError(f"duplicate cycle number {pt.cycle} in cycle history")
        seen_cycles.add(pt.cycle)

    if sort_by_cycle:
        ordered = sorted(history, key=lambda pt: pt.cycle)
    else:
        ordered = list(history)
        for prev, curr in zip(ordered, ordered[1:]):
            if curr.cycle <= prev.cycle:
                raise ValueError(
                    f"cycle history is not strictly ordered by ascending cycle number "
                    f"(saw cycle {prev.cycle} before cycle {curr.cycle})"
                )

    first = ordered[0]
    for pt in ordered[1:]:
        if pt.metric_name != first.metric_name:
            raise ValueError(
                f"inconsistent metric_name across cycles: cycle {first.cycle} has "
                f"{first.metric_name!r}, cycle {pt.cycle} has {pt.metric_name!r}"
            )
        if not allow_split_drift:
            if pt.eval_hash != first.eval_hash:
                raise ValueError(
                    f"inconsistent eval_hash across cycles: cycle {first.cycle} has "
                    f"{first.eval_hash!r}, cycle {pt.cycle} has {pt.eval_hash!r}; "
                    "pass allow_split_drift=True to compare across splits"
                )
            if pt.dataset_version != first.dataset_version:
                raise ValueError(
                    f"inconsistent dataset_version across cycles: cycle {first.cycle} has "
                    f"{first.dataset_version}, cycle {pt.cycle} has {pt.dataset_version}; "
                    "pass allow_split_drift=True to compare across dataset versions"
                )
    return ordered


def compute_cycle_progress(
    history: Sequence[CycleMetricPoint],
    *,
    eps_hours: float = 1e-6,
    allow_split_drift: bool = False,
    sort_by_cycle: bool = True,
) -> list[CycleProgress]:
    """compute 1st derivative, gain per compute-hour, and 2nd derivative across cycles."""

    if eps_hours <= 0.0:
        raise ValueError("eps_hours must be > 0.0")
    ordered = _validate_and_order_history(
        history,
        allow_split_drift=allow_split_drift,
        sort_by_cycle=sort_by_cycle,
    )
    out: list[CycleProgress] = []
    prev_metric: float | None = None
    prev_delta: float | None = None
    prev_gray: float | None = None
    for pt in ordered:
        delta: float | None = None
        rate: float | None = None
        accel: float | None = None
        if prev_metric is not None:
            delta = round(pt.metric_value - prev_metric, 6)
            dt = max(float(pt.compute_hours), eps_hours)
            rate = round(delta / dt, 6)
            if prev_delta is not None:
                accel = round(delta - prev_delta, 6)
        gap = (
            round(pt.train_metric - pt.metric_value, 6)
            if pt.train_metric is not None
            else None
        )
        gray_val = round(pt.gray_zone_rate, 6) if pt.gray_zone_rate is not None else None
        delta_gray = (
            round(pt.gray_zone_rate - prev_gray, 6)
            if pt.gray_zone_rate is not None and prev_gray is not None
            else None
        )
        out.append(
            CycleProgress(
                cycle=pt.cycle,
                metric_name=pt.metric_name,
                metric_value=round(pt.metric_value, 6),
                delta_metric=delta,
                rate_per_hour=rate,
                acceleration=accel,
                train_eval_gap=gap,
                compute_hours=pt.compute_hours,
                dataset_version=pt.dataset_version,
                eval_hash=pt.eval_hash,
                gray_zone_rate=gray_val,
                delta_gray_zone_rate=delta_gray,
            )
        )
        prev_metric = pt.metric_value
        prev_delta = delta
        if pt.gray_zone_rate is not None:
            prev_gray = pt.gray_zone_rate
    return out


def evaluate_cycle_gate(
    history: Sequence[CycleMetricPoint],
    *,
    target_metric: float,
    min_delta: float = 0.0,
    min_class_support: int = 5,
    max_flat_cycles: int = 1,
    max_gray_zone_rate: float | None = None,
    shadow_verified: bool = False,
    diverse_exploration_exhausted: bool = True,
    eps_hours: float = 1e-6,
    allow_split_drift: bool = False,
    sort_by_cycle: bool = True,
) -> LoopGateDecision:
    """evaluate cycle derivatives and data health to emit a structured gate decision.

    max_flat_cycles defaults to 1 to match the single-flat-cycle (delta <= min_delta)
    stop-and-debug policy once exploration is exhausted; callers may configure a higher
    window when multi-cycle patience is desired.
    """

    if not history:
        raise ValueError("history must contain at least one CycleMetricPoint")
    if max_flat_cycles < 1:
        raise ValueError("max_flat_cycles must be >= 1")
    if max_gray_zone_rate is not None and not (0.0 <= max_gray_zone_rate <= 1.0):
        raise ValueError(
            f"max_gray_zone_rate must be in [0.0, 1.0], got {max_gray_zone_rate}"
        )
    ordered = _validate_and_order_history(
        history,
        allow_split_drift=allow_split_drift,
        sort_by_cycle=sort_by_cycle,
    )
    series = compute_cycle_progress(
        ordered,
        eps_hours=eps_hours,
        allow_split_drift=allow_split_drift,
        sort_by_cycle=False,
    )
    latest_pt = ordered[-1]
    latest = series[-1]
    gap = round(target_metric - latest.metric_value, 6)
    reasons: list[str] = []

    # 1. data health gate: flag data-starved weak classes before cycling further.
    if (
        latest_pt.min_class_support is not None
        and latest_pt.min_class_support < min_class_support
    ):
        reasons.append(
            f"min_class_support={latest_pt.min_class_support} below floor {min_class_support}"
        )
        return LoopGateDecision(
            action="needs_more_data",
            reasons=tuple(reasons),
            progress=latest,
            target_metric=target_metric,
            gap_to_target=gap,
        )

    # 2. gray-zone ceiling gate: surface excessive unresolved gray-zone rate before promotion.
    if (
        max_gray_zone_rate is not None
        and latest_pt.gray_zone_rate is not None
        and latest_pt.gray_zone_rate > max_gray_zone_rate
    ):
        reasons.append(
            f"gray_zone_rate={latest_pt.gray_zone_rate:.4f} exceeds ceiling {max_gray_zone_rate:.4f}"
        )
        return LoopGateDecision(
            action="paused_for_debug",
            reasons=tuple(reasons),
            progress=latest,
            target_metric=target_metric,
            gap_to_target=gap,
        )

    # 3. promotion gates: live promotion once shadow is verified, else shadow promotion.
    clears_target = latest.metric_value >= target_metric
    positive_gain = latest.delta_metric is not None and latest.delta_metric > min_delta
    if shadow_verified and (clears_target or positive_gain):
        reasons.append(
            f"shadow verified with {latest.metric_name}={latest.metric_value:.4f} "
            f"(target={target_metric:.4f})"
        )
        return LoopGateDecision(
            action="promote_live",
            reasons=tuple(reasons),
            progress=latest,
            target_metric=target_metric,
            gap_to_target=gap,
        )
    if clears_target and (latest.delta_metric is None or latest.delta_metric >= min_delta):
        reasons.append(
            f"metric {latest.metric_name}={latest.metric_value:.4f} clears target "
            f"{target_metric:.4f}"
        )
        return LoopGateDecision(
            action="promote_shadow",
            reasons=tuple(reasons),
            progress=latest,
            target_metric=target_metric,
            gap_to_target=gap,
        )

    # 4. stop-and-debug gate: pause track c when flat/regressed after exploration.
    recent_deltas = [p.delta_metric for p in series[-max_flat_cycles:] if p.delta_metric is not None]
    regressed = latest.delta_metric is not None and latest.delta_metric < -abs(min_delta)
    flat_streak = (
        len(recent_deltas) >= max_flat_cycles
        and all(d <= min_delta for d in recent_deltas)
    )
    if diverse_exploration_exhausted and (regressed or flat_streak):
        if regressed:
            reasons.append(
                f"metric regressed by {latest.delta_metric:+.4f} on cycle {latest.cycle}"
            )
        if flat_streak:
            cycle_word = "cycle" if max_flat_cycles == 1 else "cycles"
            reasons.append(
                f"metric flat for {max_flat_cycles} consecutive {cycle_word} "
                f"(min_delta={min_delta})"
            )
        if latest.acceleration is not None and latest.acceleration < 0.0:
            reasons.append(f"negative acceleration ({latest.acceleration:+.4f})")
        return LoopGateDecision(
            action="paused_for_debug",
            reasons=tuple(reasons),
            progress=latest,
            target_metric=target_metric,
            gap_to_target=gap,
        )

    if positive_gain:
        reasons.append(
            f"improving ({latest.delta_metric:+.4f}, rate={latest.rate_per_hour}/hr); "
            f"remaining gap={gap:.4f}"
        )
    else:
        reasons.append(
            f"continuing exploration (cycle={latest.cycle}, gap={gap:.4f})"
        )
    return LoopGateDecision(
        action="continue",
        reasons=tuple(reasons),
        progress=latest,
        target_metric=target_metric,
        gap_to_target=gap,
    )


@dataclass(frozen=True)
class ProfileScoreSummary:
    """metrics for one threshold profile computed from a single calibrated score pass."""

    profile: str
    band_low: float
    band_high: float
    precision: float
    recall: float
    f1: float
    gray_zone_rate: float
    accepted_count: int
    rejected_count: int
    gray_count: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "band_low": self.band_low,
            "band_high": self.band_high,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "gray_zone_rate": self.gray_zone_rate,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "gray_count": self.gray_count,
            "source": self.source,
        }


@dataclass(frozen=True)
class ParetoProfileSummary:
    """simultaneous evaluation of recall, balanced, and precision profiles in one pass."""

    active_profile: str
    profiles: dict[str, ProfileScoreSummary]
    pareto_profiles: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_profile": self.active_profile,
            "profiles": {k: v.to_dict() for k, v in self.profiles.items()},
            "pareto_profiles": list(self.pareto_profiles),
        }


def resolve_profile_thresholds(
    *,
    config_profile: str = "balanced",
    cli_profile: str | None = None,
    profile_bands: Mapping[str, ThresholdBand] | None = None,
    per_class_overrides: Mapping[str, Mapping[str, ThresholdBand]] | None = None,
) -> tuple[str, dict[str, ThresholdBand], dict[str, dict[str, ThresholdBand]]]:
    """resolve active profile (CLI overrides TOML) and threshold bands for all three profiles."""

    active = cli_profile if cli_profile else config_profile
    if active not in PROFILE_ORDER:
        raise ValueError(f"unsupported profile {active!r}; expected one of {PROFILE_ORDER}")

    bands: dict[str, ThresholdBand] = {
        name: BUILTIN_PRESETS[name].default_band for name in PROFILE_ORDER
    }
    if profile_bands:
        for name, band in profile_bands.items():
            if name in PROFILE_ORDER:
                bands[name] = band

    overrides: dict[str, dict[str, ThresholdBand]] = {name: {} for name in PROFILE_ORDER}
    if per_class_overrides:
        for name, class_map in per_class_overrides.items():
            if name in PROFILE_ORDER:
                overrides[name] = {str(lbl): b for lbl, b in class_map.items()}
    return active, bands, overrides


def _score_one_profile(
    profile: PresetKind,
    calibrated_scores: Sequence[Mapping[str, float]],
    gold_labels: Sequence[Sequence[str]],
    labels: Sequence[str],
    default_band: ThresholdBand,
    class_overrides: Mapping[str, ThresholdBand],
) -> ProfileScoreSummary:
    fallback = BUILTIN_PRESETS[profile].gray_fallback
    tp = fp = fn = 0
    accepted = rejected = gray = 0
    total_decisions = 0

    for score_map, gold in zip(calibrated_scores, gold_labels):
        gold_set = set(gold)
        for lbl in labels:
            prob = float(score_map.get(lbl, 0.0))
            band = class_overrides.get(lbl, default_band)
            total_decisions += 1
            if prob >= band.high:
                pred_pos = True
                accepted += 1
            elif prob <= band.low:
                pred_pos = False
                rejected += 1
            else:
                gray += 1
                pred_pos = fallback == "accept"
            is_pos = lbl in gold_set
            if pred_pos and is_pos:
                tp += 1
            elif pred_pos and not is_pos:
                fp += 1
            elif not pred_pos and is_pos:
                fn += 1

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    gz_rate = (gray / total_decisions) if total_decisions > 0 else 0.0
    return ProfileScoreSummary(
        profile=profile,
        band_low=default_band.low,
        band_high=default_band.high,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        gray_zone_rate=round(gz_rate, 6),
        accepted_count=accepted,
        rejected_count=rejected,
        gray_count=gray,
        source=default_band.source,
    )


def evaluate_profiles_single_pass(
    calibrated_scores: Sequence[float] | Sequence[Mapping[str, float]],
    gold_labels: Sequence[bool | int] | Sequence[Sequence[str]],
    *,
    labels: Sequence[str] | None = None,
    config_profile: str = "balanced",
    cli_profile: str | None = None,
    profile_bands: Mapping[str, ThresholdBand] | None = None,
    per_class_overrides: Mapping[str, Mapping[str, ThresholdBand]] | None = None,
) -> ParetoProfileSummary:
    """evaluate recall, balanced, and precision simultaneously from one calibrated score pass."""

    if len(calibrated_scores) != len(gold_labels):
        raise ValueError("calibrated_scores and gold_labels must have equal length")

    active, bands, overrides = resolve_profile_thresholds(
        config_profile=config_profile,
        cli_profile=cli_profile,
        profile_bands=profile_bands,
        per_class_overrides=per_class_overrides,
    )

    if not calibrated_scores:
        empty = {
            p: ProfileScoreSummary(
                profile=p,
                band_low=bands[p].low,
                band_high=bands[p].high,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                gray_zone_rate=0.0,
                accepted_count=0,
                rejected_count=0,
                gray_count=0,
                source=bands[p].source,
            )
            for p in PROFILE_ORDER
        }
        return ParetoProfileSummary(
            active_profile=active,
            profiles=empty,
            pareto_profiles=PROFILE_ORDER,
        )

    first = calibrated_scores[0]
    if isinstance(first, Mapping):
        score_maps: list[Mapping[str, float]] = [dict(s) for s in calibrated_scores]  # type: ignore[arg-type]
        gold_seqs: list[Sequence[str]] = [list(g) for g in gold_labels]  # type: ignore[arg-type]
        if labels is None:
            inferred: set[str] = set()
            for sm in score_maps:
                inferred.update(str(k) for k in sm.keys())
            for gs in gold_seqs:
                inferred.update(str(k) for k in gs)
            resolved_labels = tuple(sorted(inferred))
        else:
            resolved_labels = tuple(str(lbl) for lbl in labels)
    else:
        resolved_labels = ("positive",)
        score_maps = [{"positive": float(s)} for s in calibrated_scores]  # type: ignore[arg-type]
        gold_seqs = [
            (["positive"] if bool(g) else []) for g in gold_labels  # type: ignore[arg-type]
        ]

    summaries: dict[str, ProfileScoreSummary] = {}
    for pname in PROFILE_ORDER:
        summaries[pname] = _score_one_profile(
            pname,
            score_maps,
            gold_seqs,
            resolved_labels,
            bands[pname],
            overrides[pname],
        )

    # pareto frontier over (precision max, recall max).
    pareto: list[str] = []
    for pname in PROFILE_ORDER:
        cand = summaries[pname]
        dominated = False
        for other_name in PROFILE_ORDER:
            if other_name == pname:
                continue
            other = summaries[other_name]
            if (
                other.precision >= cand.precision
                and other.recall >= cand.recall
                and (other.precision > cand.precision or other.recall > cand.recall)
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(pname)

    return ParetoProfileSummary(
        active_profile=active,
        profiles=summaries,
        pareto_profiles=tuple(pareto),
    )
