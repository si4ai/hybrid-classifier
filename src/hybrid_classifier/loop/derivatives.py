"""native 1st/2nd cycle derivatives, readiness gates, and simultaneous multi-profile scoring."""

from __future__ import annotations

from dataclasses import dataclass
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


def compute_cycle_progress(
    history: Sequence[CycleMetricPoint],
    *,
    eps_hours: float = 1e-6,
) -> list[CycleProgress]:
    """compute 1st derivative, gain per compute-hour, and 2nd derivative across cycles."""

    if eps_hours <= 0.0:
        raise ValueError("eps_hours must be > 0.0")
    out: list[CycleProgress] = []
    prev_metric: float | None = None
    prev_delta: float | None = None
    for pt in history:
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
            )
        )
        prev_metric = pt.metric_value
        prev_delta = delta
    return out


def evaluate_cycle_gate(
    history: Sequence[CycleMetricPoint],
    *,
    target_metric: float,
    min_delta: float = 0.0,
    min_class_support: int = 5,
    max_flat_cycles: int = 2,
    shadow_verified: bool = False,
    diverse_exploration_exhausted: bool = True,
    eps_hours: float = 1e-6,
) -> LoopGateDecision:
    """evaluate cycle derivatives and data health to emit a structured gate decision."""

    if not history:
        raise ValueError("history must contain at least one CycleMetricPoint")
    if max_flat_cycles < 1:
        raise ValueError("max_flat_cycles must be >= 1")
    series = compute_cycle_progress(history, eps_hours=eps_hours)
    latest_pt = history[-1]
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

    # 2. promotion gates: live promotion once shadow is verified, else shadow promotion.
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

    # 3. stop-and-debug gate: pause track c only when flat/regressed after exploration.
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
            reasons.append(
                f"metric flat for {max_flat_cycles} consecutive cycles (min_delta={min_delta})"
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
