"""additive fail-open shadow-mode telemetry triage classifier hook."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from hybrid_classifier.bundles.signing import SignaturePolicy, TrustKeyring
from hybrid_classifier.bundles.transposition import BundleScorer, ConsumerPolicy

SHADOW_FEATURE_ORDER: tuple[str, ...] = (
    "accept_rate_delta",
    "gray_rate_delta",
    "reject_rate_delta",
    "p95_latency_ratio",
    "error_rate",
    "volume_ratio",
)

ShadowScorerFn = Callable[[list[float], Mapping[str, float]], Mapping[str, Any]]


@dataclass(frozen=True)
class ShadowTriageResult:
    """advisory shadow-only triage output; never overrides deterministic alerts."""

    label: str | None
    score: float | None
    band: str | None
    shadow_only: bool = True
    shadow_error: str | None = None
    features: dict[str, float] = field(default_factory=dict)
    artifact_digest: str | None = None

    def __post_init__(self) -> None:
        # shadow triage is strictly advisory and may never act as a hard gate.
        object.__setattr__(self, "shadow_only", True)
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
                raise ValueError("shadow score must be a finite float or None")
            num = float(self.score)
            if not math.isfinite(num):
                raise ValueError("shadow score must be finite")
            object.__setattr__(self, "score", num)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "score": self.score,
            "band": self.band,
            "shadow_only": True,
            "shadow_error": self.shadow_error,
            "features": dict(self.features),
        }
        if self.artifact_digest is not None:
            payload["artifact_digest"] = self.artifact_digest
        return payload


class ShadowTelemetryTriager:
    """optional fail-open shadow classifier over compound telemetry feature vectors.

    The triager accepts either a verified standalone bundle path or an explicit
    callable scorer. Any missing bundle, verification error, or runtime scoring
    failure fails open with an explicit shadow_error field and never overrides
    hard deterministic telemetry alerts.
    """

    def __init__(
        self,
        *,
        bundle_path: str | Path | None = None,
        keyring_path: str | Path | None = None,
        allow_unsigned: bool = False,
        operating_profile: str = "balanced",
        label: str | None = None,
        scorer: ShadowScorerFn | None = None,
    ) -> None:
        self.bundle_path = Path(bundle_path) if bundle_path is not None else None
        self.keyring_path = Path(keyring_path) if keyring_path is not None else None
        self.allow_unsigned = bool(allow_unsigned)
        self.operating_profile = operating_profile
        self.label = label
        self.scorer = scorer

    def _ordered_features(self, features: Mapping[str, float]) -> tuple[list[float], dict[str, float]]:
        vector: list[float] = []
        clean_map: dict[str, float] = {}
        for key in SHADOW_FEATURE_ORDER:
            raw = features.get(key, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"shadow feature {key!r} must be a finite number")
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"shadow feature {key!r} must be finite")
            vector.append(val)
            clean_map[key] = val
        return vector, clean_map

    def _fail_open(self, error: str, features: Mapping[str, float]) -> ShadowTriageResult:
        safe_features: dict[str, float] = {}
        for key in SHADOW_FEATURE_ORDER:
            raw = features.get(key, 0.0)
            if not isinstance(raw, bool) and isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                safe_features[key] = float(raw)
        return ShadowTriageResult(
            label=None,
            score=None,
            band=None,
            shadow_only=True,
            shadow_error=error,
            features=safe_features,
        )

    def triage(self, features: Mapping[str, float]) -> ShadowTriageResult:
        try:
            vector, clean_map = self._ordered_features(features)
        except Exception as exc:  # noqa: BLE001
            return self._fail_open(str(exc), features)

        if self.scorer is not None:
            try:
                raw = self.scorer(vector, clean_map)
                if not isinstance(raw, Mapping):
                    raise ValueError("shadow scorer must return a mapping")
                label = raw.get("label")
                score = raw.get("score")
                band = raw.get("band")
                digest = raw.get("artifact_digest")
                return ShadowTriageResult(
                    label=str(label) if label is not None else None,
                    score=float(score) if score is not None else None,
                    band=str(band) if band is not None else None,
                    shadow_only=True,
                    shadow_error=None,
                    features=clean_map,
                    artifact_digest=str(digest) if digest is not None else None,
                )
            except Exception as exc:  # noqa: BLE001
                return self._fail_open(str(exc), clean_map)

        if self.bundle_path is None:
            return self._fail_open("no shadow bundle or scorer configured", clean_map)

        try:
            if not self.bundle_path.exists():
                return self._fail_open(f"shadow bundle not found: {self.bundle_path}", clean_map)
            if self.keyring_path is not None:
                keyring = TrustKeyring.from_file(self.keyring_path)
            else:
                if not self.allow_unsigned:
                    return self._fail_open(
                        "shadow bundle requires --shadow-keyring (or allow_unsigned=True)",
                        clean_map,
                    )
                keyring = TrustKeyring([])
            policy = SignaturePolicy(allow_unsigned=self.allow_unsigned)
            bundle_scorer = BundleScorer.open(
                self.bundle_path,
                keyring,
                policy=policy,
                consumer_policy=ConsumerPolicy(require_provider="cpu"),
            )
            decision = bundle_scorer.score(
                {"features": vector},
                operating_profile=self.operating_profile,
                label=self.label,
            )
            chosen_label = self.label
            if chosen_label is None and decision.calibrated_scores:
                chosen_label = max(
                    decision.calibrated_scores.items(),
                    key=lambda kv: (kv[1], kv[0]),
                )[0]
            chosen_score = (
                decision.calibrated_scores.get(chosen_label)
                if chosen_label is not None
                else None
            )
            return ShadowTriageResult(
                label=chosen_label,
                score=chosen_score,
                band=decision.decision,
                shadow_only=True,
                shadow_error=None,
                features=clean_map,
                artifact_digest=decision.artifact_digest,
            )
        except Exception as exc:  # noqa: BLE001
            return self._fail_open(str(exc), clean_map)
