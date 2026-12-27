"""bundled hc meta-classifier artifacts loaded read-only for shadow scoring.

The three bundled meta-classifiers (hc_judge_router, hc_label_noise_triage,
hc_warm_start_selector) are shadow-only: they are scored beside the live
decision and never decide routing, labeling, or search order.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.calibration.strategies import calibrator_from_dict
from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.runtime.artifacts import ArtifactStore

META_CLASSIFIERS: tuple[str, ...] = (
    "hc_judge_router",
    "hc_label_noise_triage",
    "hc_warm_start_selector",
)
BUNDLED_VERSION = "v0001"


class MetaArtifactError(RuntimeError):
    """a bundled meta-classifier artifact is missing or fails hash verification."""


@dataclass(frozen=True)
class BundledMetaModel:
    """one verified bundled meta-classifier ready for shadow scoring."""

    classifier: str
    version: str
    manifest: dict[str, Any]
    head: LinearLogisticHead
    calibrator: ProbabilityCalibrator | None
    profiles: dict[str, Any]
    encoder: HashProjectionEncoder
    per_source_policy: dict[str, Any] | None = None

    @property
    def label(self) -> str:
        return str(self.head.labels[0])

    def positive_score(self, feature_text: str) -> float:
        """calibrated probability of the positive label for one feature text."""

        vector = self.encoder.encode_texts([feature_text])[0]
        raw = self.head.predict_scores([vector])[0]
        if self.calibrator is not None:
            raw = self.calibrator.transform_row(dict(raw))
        return float(raw[self.label])

    def band_decision(self, score: float, profile: str = "balanced") -> str:
        """accept / gray / reject under a bundled profile band (score > high, score < low)."""

        prof = self.profiles.get(profile) or self.profiles["balanced"]
        band = prof["default_band"]
        if score > float(band["high"]):
            return "accept"
        if score < float(band["low"]):
            return "reject"
        return "gray"


def models_root() -> Path:
    return Path(__file__).resolve().parent.parent / "models"


def bundled_version_dir(classifier: str, version: str = BUNDLED_VERSION) -> Path:
    if classifier not in META_CLASSIFIERS:
        raise MetaArtifactError(f"unknown bundled meta-classifier {classifier!r}")
    return models_root() / classifier / version


_CACHE: dict[tuple[str, str], BundledMetaModel] = {}


def load_bundled_meta(
    classifier: str, version: str = BUNDLED_VERSION, *, use_cache: bool = True
) -> BundledMetaModel:
    """verify and load one bundled meta-classifier; raises MetaArtifactError on any problem."""

    key = (classifier, version)
    if use_cache and key in _CACHE:
        return _CACHE[key]
    v_dir = bundled_version_dir(classifier, version)
    if not v_dir.is_dir():
        raise MetaArtifactError(f"{classifier}/{version}: bundled artifact directory missing")
    store = ArtifactStore(models_root(), classifier)
    try:
        manifest = store.verify_version(version)
        if manifest.get("classifier") != classifier:
            raise MetaArtifactError(f"{classifier}/{version}: manifest names another classifier")
        head = LinearLogisticHead.load(v_dir)
        calibrator = store.load_calibrator(version)
        profiles = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        enc = manifest.get("encoder") or {}
        if enc.get("type") != "hash_projection":
            raise MetaArtifactError(f"{classifier}/{version}: unsupported encoder {enc.get('type')!r}")
        encoder = HashProjectionEncoder(
            encoder_id=str(enc.get("encoder_id", "hash-proj-v1")),
            revision=str(enc.get("revision", "1")),
            dims=int(enc["dims"]),
        )
        policy: dict[str, Any] | None = None
        policy_path = v_dir / "per_source_policy.json"
        if policy_path.is_file():
            loaded = json.loads(policy_path.read_text(encoding="utf-8"))
            policy = loaded if isinstance(loaded, dict) else None
    except MetaArtifactError:
        raise
    except Exception as exc:  # missing file, bad JSON, hash mismatch
        raise MetaArtifactError(f"{classifier}/{version}: {exc}") from exc
    model = BundledMetaModel(
        classifier=classifier,
        version=version,
        manifest=manifest,
        head=head,
        calibrator=calibrator,
        profiles=profiles,
        encoder=encoder,
        per_source_policy=policy,
    )
    if use_cache:
        _CACHE[key] = model
    return model
