"""Per-source operating thresholds with grouped-OOF percentile fallback.

Precision-vs-recall tradeoff and threshold rationale:
- precision preset: prefers false negatives over false positives (higher operating
  threshold; default OOF fallback percentile 0.85) so trigger/action pipelines avoid
  spurious alerts or noisy escalations.
- recall preset: prefers false positives over false negatives (lower operating
  threshold; default OOF fallback percentile 0.25) so discovery/context pipelines keep
  coverage high.
- balanced preset: targets equal false-positive and false-negative cost (default OOF
  fallback percentile 0.50, or F1-optimal threshold on the validation slice).

When a source's validation slice has fewer than min_positives positive examples
(default 10), fitting a per-source threshold directly on that tiny validation slice
overfits heavily. In that regime this module falls back to a grouped out-of-fold
(OOF) score percentile computed from pooled OOF scores (or pooled validation scores
when OOF scores are unavailable), and records source='oof_percentile_fallback'
on the resulting ThresholdBand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from hybrid_classifier.models import OperatingProfile, PresetKind, ThresholdBand

DEFAULT_MIN_SOURCE_POSITIVES = 10

PRESET_OOF_PERCENTILE: dict[PresetKind, float] = {
    "precision": 0.85,
    "balanced": 0.50,
    "recall": 0.25,
}

PRESET_TRADEOFF_RATIONALE: dict[PresetKind, str] = {
    "precision": (
        "precision-biased: prefers false negatives over false positives "
        "to suppress spurious triggers or actions"
    ),
    "balanced": (
        "balanced: targets equal false-positive and false-negative cost "
        "by maximizing F1 around the operating threshold"
    ),
    "recall": (
        "recall-biased: prefers false positives over false negatives "
        "to maximize discovery coverage"
    ),
}


@dataclass(frozen=True)
class SourceThresholdDiagnostic:
    """Audit record for one source operating threshold."""

    source: str
    total: int
    positives: int
    strategy: str
    low: float
    high: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total": self.total,
            "positives": self.positives,
            "strategy": self.strategy,
            "low": self.low,
            "high": self.high,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class SourceThresholdReport:
    """fitted per-source threshold bands and rationale metadata."""

    profile: str
    preset: PresetKind
    min_positives: int
    oof_percentile: float
    tradeoff_rationale: str
    bands: dict[str, ThresholdBand]
    diagnostics: tuple[SourceThresholdDiagnostic, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "preset": self.preset,
            "min_positives": self.min_positives,
            "oof_percentile": self.oof_percentile,
            "tradeoff_rationale": self.tradeoff_rationale,
            "bands": {
                k: {"low": b.low, "high": b.high, "source": b.source}
                for k, b in sorted(self.bands.items())
            },
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.5
    ordered = sorted(float(v) for v in values)
    clamped = max(0.0, min(1.0, float(q)))
    pos = clamped * (len(ordered) - 1)
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _tune_single_threshold(
    scores: Sequence[float],
    positives: Sequence[bool],
    *,
    preset: PresetKind,
    tail_block_max_score: float | None = None,
) -> float:
    """Pick a deterministic decision threshold on a validation slice."""
    if not scores:
        return 0.5
    floor = float(tail_block_max_score) if tail_block_max_score is not None else 0.0
    candidates = sorted({round(max(floor, min(1.0, float(s))), 6) for s in scores})
    if not candidates:
        return max(floor, 0.5)

    best_thr = candidates[0]
    best_obj = -1.0
    beta = 0.5 if preset == "precision" else (2.0 if preset == "recall" else 1.0)
    beta2 = beta * beta

    for thr in candidates:
        tp = fp = fn = 0
        for sc, is_pos in zip(scores, positives):
            pred = sc > thr and (tail_block_max_score is None or sc > tail_block_max_score)
            if pred and is_pos:
                tp += 1
            elif pred and not is_pos:
                fp += 1
            elif not pred and is_pos:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        denom = beta2 * prec + rec
        f_beta = (1.0 + beta2) * prec * rec / denom if denom > 0.0 else 0.0
        if f_beta > best_obj + 1e-12:
            best_obj = f_beta
            best_thr = thr
    return max(0.0, min(1.0, round(best_thr, 4)))


def _band_around_threshold(
    threshold: float,
    *,
    base_band: ThresholdBand,
    source_tag: str,
    tail_block_max_score: float | None = None,
) -> ThresholdBand:
    half_width = max(0.0, (base_band.high - base_band.low) / 2.0)
    low = max(0.0, min(1.0, round(threshold - half_width, 4)))
    high = max(low, min(1.0, round(threshold + half_width, 4)))
    if tail_block_max_score is not None:
        tb = max(0.0, min(1.0, round(float(tail_block_max_score), 4)))
        low = max(low, tb)
        high = max(high, low)
    return ThresholdBand(low=low, high=high, source=source_tag)


def fit_per_source_bands(
    *,
    scores: Sequence[Mapping[str, float]],
    gold_labels: Sequence[Sequence[str]],
    sources: Sequence[str],
    profile: OperatingProfile,
    oof_scores: Sequence[Mapping[str, float]] | None = None,
    oof_sources: Sequence[str] | None = None,
    min_positives: int | None = None,
    oof_percentile: float | None = None,
) -> SourceThresholdReport:
    """Fit per-source ThresholdBands with grouped-OOF percentile fallback for sparse sources."""
    if len(scores) != len(gold_labels) or len(scores) != len(sources):
        raise ValueError("scores, gold_labels, and sources must have the same length")

    min_pos = (
        int(min_positives)
        if min_positives is not None
        else int(profile.source_oof_fallback_min_positives)
    )
    pct = (
        float(oof_percentile)
        if oof_percentile is not None
        else (
            float(profile.source_oof_percentile)
            if profile.source_oof_percentile is not None
            else PRESET_OOF_PERCENTILE[profile.preset]
        )
    )
    if not (0.0 < pct < 1.0):
        raise ValueError(f"oof_percentile must be in (0, 1), got {pct}")

    oof_pool = list(oof_scores) if oof_scores is not None else list(scores)
    oof_groups = list(oof_sources) if oof_sources is not None else list(sources)
    if len(oof_pool) != len(oof_groups):
        oof_groups = ["_all"] * len(oof_pool)

    grouped_vals: dict[str, list[float]] = {}
    for row_scores, grp in zip(oof_pool, oof_groups):
        if not row_scores:
            continue
        grouped_vals.setdefault(str(grp), []).append(max(float(v) for v in row_scores.values()))

    if grouped_vals:
        per_group_q = [_quantile(vals, pct) for _, vals in sorted(grouped_vals.items())]
        oof_fallback_thr = round(sum(per_group_q) / len(per_group_q), 4)
    else:
        oof_fallback_thr = round((profile.default_band.low + profile.default_band.high) / 2.0, 4)

    by_source: dict[str, list[tuple[float, bool]]] = {}
    for row_scores, g_labels, src in zip(scores, gold_labels, sources):
        s_key = str(src) if src is not None and str(src) != "" else "<missing>"
        row_max = max((float(v) for v in row_scores.values()), default=0.0)
        is_pos = len(g_labels) > 0
        by_source.setdefault(s_key, []).append((row_max, is_pos))

    bands: dict[str, ThresholdBand] = {}
    diagnostics: list[SourceThresholdDiagnostic] = []
    tradeoff = PRESET_TRADEOFF_RATIONALE[profile.preset]

    for s_key in sorted(by_source):
        pairs = by_source[s_key]
        total = len(pairs)
        pos_count = sum(1 for _, is_pos in pairs if is_pos)
        if pos_count >= min_pos:
            thr = _tune_single_threshold(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                preset=profile.preset,
                tail_block_max_score=profile.tail_block_max_score,
            )
            band = _band_around_threshold(
                thr,
                base_band=profile.default_band,
                source_tag="val_source",
                tail_block_max_score=profile.tail_block_max_score,
            )
            strategy = "val_source"
            rationale = (
                f"tuned on {pos_count} val positives (>= {min_pos}); {tradeoff}"
            )
        else:
            band = _band_around_threshold(
                oof_fallback_thr,
                base_band=profile.default_band,
                source_tag="oof_percentile_fallback",
                tail_block_max_score=profile.tail_block_max_score,
            )
            strategy = "oof_percentile_fallback"
            rationale = (
                f"val positives {pos_count} < {min_pos}; fell back to grouped-OOF "
                f"p{int(round(pct * 100))} ({oof_fallback_thr:.4f}); {tradeoff}"
            )
        bands[s_key] = band
        diagnostics.append(
            SourceThresholdDiagnostic(
                source=s_key,
                total=total,
                positives=pos_count,
                strategy=strategy,
                low=band.low,
                high=band.high,
                rationale=rationale,
            )
        )

    return SourceThresholdReport(
        profile=profile.name,
        preset=profile.preset,
        min_positives=min_pos,
        oof_percentile=pct,
        tradeoff_rationale=tradeoff,
        bands=bands,
        diagnostics=tuple(diagnostics),
    )


def apply_per_source_bands(
    profile: OperatingProfile,
    report: SourceThresholdReport,
    *,
    override_config: bool = False,
) -> OperatingProfile:
    """Return a copy of profile with fitted per-source bands applied."""
    merged = dict(profile.source_bands)
    for src, band in report.bands.items():
        if override_config or src not in merged:
            merged[src] = band
    return replace(profile, source_bands=merged)
