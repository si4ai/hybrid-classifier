"""anomaly task strategy: local-first outlier and novelty detection.

The anomaly task fits a centroid on in-distribution (normal) embeddings and turns
the distance from that centroid into an anomaly score in [0, 1] with robust
median and median-absolute-deviation (MAD) normalization. Training accepts
one-class normal-only data (every row unlabeled or labeled normal) and labeled
normal/anomaly data (rows labeled "anomaly", "outlier", or "novelty" are held
out of the centroid fit and used for calibration and evaluation).

Decision per profile on the anomaly score s, with band (low, high):

- s < low: normal, resolved locally with zero judge calls.
- s > high: anomaly, flagged locally with zero judge calls.
- low <= s <= high: borderline (gray); escalated to the judge at most once per
  item when a judge is configured (judge.mode != "off") and allowed, otherwise
  the profile gray fallback applies.

Precision-vs-recall tradeoff (anomaly is the positive class):

- recall lowers both thresholds, so more items are flagged or sent to the gray
  band. It prefers false positives (extra alerts) over missed anomalies, which
  suits monitoring where a missed incident is costly.
- precision raises both thresholds, so only clear outliers are flagged. It
  prefers false negatives (missed anomalies) over noisy alerts, which suits
  alert streams where alert fatigue is costly.
- balanced sits between them and leaves unjudged gray items undecided.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import uuid
import json
import math
from pathlib import Path
from typing import Any, Sequence

from hybrid_classifier.config.presets import BUILTIN_PRESETS
from hybrid_classifier.models import (
    EvalMetrics,
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    ProfileDecision,
    ThresholdBand,
)
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy

ANOMALY_LABEL = "anomaly"
NORMAL_LABEL = "normal"
ANOMALY_MARKERS = frozenset({"anomaly", "outlier", "novelty", "anomalous"})
HEAD_TYPE = "anomaly_centroid"
MAD_SCALE = 1.4826
OOF_FOLDS = 5

# Quantiles of the normal calibration scores that bound the gray band per preset.
# Lower quantiles mean lower thresholds: recall flags more, precision flags less.
PRESET_NORMAL_QUANTILES: dict[str, tuple[float, float]] = {
    "recall": (0.85, 0.95),
    "balanced": (0.92, 0.98),
    "precision": (0.97, 0.995),
}
# Preset shift applied to labeled thresholds, in anomaly-score units.
PRESET_LABELED_SHIFT: dict[str, float] = {
    "recall": -0.10,
    "balanced": 0.0,
    "precision": 0.10,
}


def is_anomaly_labels(labels: Sequence[str]) -> bool:
    """true when a gold label set marks the row as an anomaly."""
    return any(str(x).strip().lower() in ANOMALY_MARKERS for x in labels)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return float(ordered[mid - 1] + ordered[mid]) / 2.0


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    pos = min(max(q, 0.0), 1.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _unit(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 0.0:
        return [float(x) for x in vec]
    return [float(x) / norm for x in vec]


def _centroid(vectors: Sequence[Sequence[float]]) -> list[float]:
    dims = len(vectors[0])
    acc = [0.0] * dims
    for vec in vectors:
        unit = _unit(vec)
        for j in range(dims):
            acc[j] += unit[j]
    return _unit([x / len(vectors) for x in acc])


def _cosine_distance(vec: Sequence[float], centroid: Sequence[float]) -> float:
    unit = _unit(vec)
    dot = sum(a * b for a, b in zip(unit, centroid))
    return max(0.0, min(2.0, 1.0 - dot))


class CentroidAnomalyModel:
    """centroid outlier detector with robust median/MAD score normalization.

    The raw distance is the cosine distance from the L2-normalized centroid of
    the normal training embeddings. The anomaly score maps the robust z-score
    z = (d - median) / (1.4826 * MAD) of the normal calibration distances
    through a logistic curve centered three robust deviations above the median,
    so typical normal items score near 0 and clear outliers approach 1.
    """

    name = HEAD_TYPE

    def __init__(self) -> None:
        self.labels: tuple[str, ...] = (ANOMALY_LABEL,)
        self.centroid: list[float] = []
        self.median: float = 0.0
        self.scale: float = 1.0
        self.center_z: float = 3.0
        self.metric: str = "cosine"
        self.train_mode: str = "normal_only"
        self.calibration_source: str = "quantile"
        self.normal_count: int = 0
        self.anomaly_count: int = 0

    def fit(self, normal_vectors: Sequence[Sequence[float]]) -> None:
        if len(normal_vectors) < 2:
            raise ValueError("anomaly training needs at least two normal examples")
        self.centroid = _centroid(normal_vectors)
        self.normal_count = len(normal_vectors)

    def distance(self, vec: Sequence[float]) -> float:
        return _cosine_distance(vec, self.centroid)

    def set_reference(self, distances: Sequence[float]) -> None:
        self.median = _median(distances)
        mad = _median([abs(d - self.median) for d in distances])
        scale = MAD_SCALE * mad
        if scale <= 1e-9:
            spread = _quantile(distances, 0.9) - self.median
            scale = spread / 1.2816 if spread > 1e-9 else 0.0
        if scale <= 1e-9:
            mean = sum(distances) / len(distances) if distances else 0.0
            var = sum((d - mean) ** 2 for d in distances) / len(distances) if distances else 0.0
            scale = math.sqrt(var)
        if scale <= 1e-9:
            scale = max(self.median, 1e-3) * 0.1
        self.scale = scale

    def score_distance(self, distance: float) -> float:
        z = (distance - self.median) / self.scale
        x = z - self.center_z
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-min(x, 60.0)))
        e = math.exp(max(x, -60.0))
        return e / (1.0 + e)

    def score(self, vec: Sequence[float]) -> float:
        return self.score_distance(self.distance(vec))

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.name,
            "task": "anomaly",
            "labels": list(self.labels),
            "metric": self.metric,
            "centroid": [float(x) for x in self.centroid],
            "median": self.median,
            "scale": self.scale,
            "center_z": self.center_z,
            "train_mode": self.train_mode,
            "calibration_source": self.calibration_source,
            "normal_count": self.normal_count,
            "anomaly_count": self.anomaly_count,
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "CentroidAnomalyModel":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        if payload.get("type") != HEAD_TYPE or payload.get("task") != "anomaly":
            raise ValueError("artifact is not an anomaly artifact")
        model = cls()
        model.labels = tuple(str(x) for x in payload.get("labels", [ANOMALY_LABEL]))
        model.metric = str(payload.get("metric", "cosine"))
        model.centroid = [float(x) for x in payload["centroid"]]
        model.median = float(payload["median"])
        model.scale = float(payload["scale"])
        model.center_z = float(payload.get("center_z", 3.0))
        model.train_mode = str(payload.get("train_mode", "normal_only"))
        model.calibration_source = str(payload.get("calibration_source", "quantile"))
        model.normal_count = int(payload.get("normal_count", 0))
        model.anomaly_count = int(payload.get("anomaly_count", 0))
        return model


def _oof_normal_distances(
    normal_vectors: Sequence[Sequence[float]], folds: int = OOF_FOLDS
) -> tuple[list[float], int]:
    """out-of-fold centroid distances for normal rows (deterministic index folds)."""
    n = len(normal_vectors)
    k = min(folds, n // 2)
    if k < 2:
        centroid = _centroid(normal_vectors)
        return [_cosine_distance(v, centroid) for v in normal_vectors], 1
    out = [0.0] * n
    for fold in range(k):
        train = [normal_vectors[i] for i in range(n) if i % k != fold]
        centroid = _centroid(train)
        for i in range(n):
            if i % k == fold:
                out[i] = _cosine_distance(normal_vectors[i], centroid)
    return out, k


def calibrate_anomaly_bands(
    normal_scores: Sequence[float],
    anomaly_scores: Sequence[float],
    profiles: dict[str, OperatingProfile],
    *,
    source_prefix: str,
) -> dict[str, OperatingProfile]:
    """set each profile's gray band (low, high) on the anomaly score.

    Normal-only data: low and high are preset-specific upper quantiles of the
    normal calibration scores, so the gray band covers the upper tail of normal
    items and clear outliers above high are flagged locally.

    Labeled data: the band is centered between the upper normal quantile and the
    lower anomaly quantile, then shifted by preset.

    Precision-vs-recall tradeoff: recall lowers the band (more anomalies caught,
    more false positives accepted), precision raises it (fewer alerts, more
    missed anomalies accepted), balanced sits between them. A band set
    explicitly in config (source "config") is kept unchanged.
    """
    tuned: dict[str, OperatingProfile] = {}
    for p_name, prof in profiles.items():
        if prof.default_band.source == "config":
            tuned[p_name] = prof
            continue
        preset = prof.preset if prof.preset in PRESET_NORMAL_QUANTILES else "balanced"
        q_low, q_high = PRESET_NORMAL_QUANTILES[preset]
        low = _quantile(normal_scores, q_low)
        high = _quantile(normal_scores, q_high)
        if anomaly_scores:
            n_edge = _quantile(normal_scores, 0.95)
            a_edge = _quantile(anomaly_scores, 0.10)
            if a_edge > n_edge:
                center = (n_edge + a_edge) / 2.0
                half = max((a_edge - n_edge) / 4.0, 0.02)
            else:
                # overlapping classes: fall back to the normal-tail band, nudged
                # toward the anomaly median so borderline anomalies stay gray.
                center = (low + high) / 2.0
                half = max((high - low) / 2.0, 0.02)
            shift = PRESET_LABELED_SHIFT[preset]
            low = center - half + shift
            high = center + half + shift
        low = min(max(low, 0.0), 1.0)
        high = min(max(high, low), 1.0)
        if high - low < 1e-6:
            low = max(0.0, high - 0.02)
            high = min(1.0, low + 0.02)
        band = ThresholdBand(low=round(low, 6), high=round(high, 6), source=f"{source_prefix}:{preset}")
        tuned[p_name] = OperatingProfile(
            name=prof.name,
            preset=prof.preset,
            default_band=band,
            class_bands=dict(prof.class_bands),
            gray_fallback=prof.gray_fallback,
            preferred_error=prof.preferred_error,
            rationale=prof.rationale,
            min_support_for_band=prof.min_support_for_band,
            max_gray_rate=prof.max_gray_rate,
        )
    return tuned


def serialize_anomaly_profiles(profiles: dict[str, OperatingProfile]) -> dict[str, Any]:
    return {
        "task": "anomaly",
        "profiles": {
            name: {
                "name": prof.name,
                "preset": prof.preset,
                "default_band": {
                    "low": prof.default_band.low,
                    "high": prof.default_band.high,
                    "source": prof.default_band.source,
                },
                "gray_fallback": prof.gray_fallback,
                "preferred_error": prof.preferred_error,
                "rationale": prof.rationale,
            }
            for name, prof in profiles.items()
        },
    }


def deserialize_anomaly_profiles(payload: dict[str, Any]) -> dict[str, OperatingProfile]:
    out: dict[str, OperatingProfile] = {}
    for name, raw in dict(payload.get("profiles", {})).items():
        band = raw["default_band"]
        preset = raw.get("preset", "balanced")
        builtin = BUILTIN_PRESETS.get(preset, BUILTIN_PRESETS["balanced"])
        out[name] = OperatingProfile(
            name=str(raw.get("name", name)),
            preset=preset,
            default_band=ThresholdBand(
                low=float(band["low"]), high=float(band["high"]), source=str(band.get("source", "preset"))
            ),
            gray_fallback=raw.get("gray_fallback", builtin.gray_fallback),
            preferred_error=raw.get("preferred_error", builtin.preferred_error),
            rationale=str(raw.get("rationale", builtin.rationale)),
        )
    return out


@dataclass(frozen=True)
class AnomalyPrediction:
    """anomaly prediction shaped like a classifier prediction, tagged task = "anomaly"."""

    classifier: str
    item_id: str
    scores: dict[str, float]
    by_profile: dict[str, ProfileDecision]
    artifact_version: str = "unversioned"
    distance: float = 0.0
    task: str = "anomaly"
    escalation_status: dict[str, str] = field(default_factory=dict)

    def for_profile(self, profile: str) -> ProfileDecision:
        if profile not in self.by_profile:
            raise KeyError(f"Profile {profile!r} not present in prediction for {self.classifier!r}")
        return self.by_profile[profile]


class AnomalyJudgeContract(JudgeContract):
    """anomaly judge contract: the verdict says whether the gray item is an anomaly.

    A verdict listing "anomaly" (or "outlier"/"novelty") in accepted_labels marks
    the item anomalous; a verdict that rejects it, or accepts "normal", marks it
    normal; any other verdict is treated as no answer.
    """

    def build_prompt(self, request: JudgeRequest) -> str:
        score = request.scores.get(ANOMALY_LABEL, 0.0)
        return (
            "decide whether this item is an anomaly (outlier or novel) relative to normal items. "
            'Return JSON {"anomaly": true} or {"anomaly": false}.\n'
            f"detector: {request.classifier}\n"
            f"anomaly_score: {score:.4f}\n"
            f"text: {request.text}"
        )

    def parse_verdict(self, verdict: JudgeVerdict) -> bool | None:
        accepted = {str(x).strip().lower() for x in verdict.accepted_labels}
        rejected = {str(x).strip().lower() for x in verdict.rejected_labels}
        if accepted & ANOMALY_MARKERS:
            return True
        if NORMAL_LABEL in accepted or rejected & ANOMALY_MARKERS:
            return False
        notes = verdict.notes.strip().lower()
        if '"anomaly": true' in notes or '"anomaly":true' in notes:
            return True
        if '"anomaly": false' in notes or '"anomaly":false' in notes:
            return False
        return None

    def merge_verdict(self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]) -> Any:
        judged = self.parse_verdict(verdict)
        return local if judged is None else judged


class AnomalyEvaluator:
    """held-out anomaly metrics: precision and recall with anomaly as the positive class."""

    @staticmethod
    def compute(
        *,
        classifier: str,
        profile: str,
        predictions: Sequence[AnomalyPrediction],
        gold_anomaly: Sequence[bool],
    ) -> EvalMetrics:
        tp = fp = fn = 0
        gray = 0
        escalated = 0
        for pred, gold in zip(predictions, gold_anomaly):
            dec = pred.for_profile(profile)
            flagged = ANOMALY_LABEL in dec.accepted_labels
            if dec.gray_labels:
                gray += 1
            if dec.escalated:
                escalated += 1
            if flagged and gold:
                tp += 1
            elif flagged and not gold:
                fp += 1
            elif gold:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        n = len(predictions)
        return EvalMetrics(
            classifier=classifier,
            profile=profile,
            precision=precision,
            recall=recall,
            micro_f1=f1,
            macro_f1=f1,
            zero_f1_count=0 if f1 > 0 else 1,
            per_label={
                ANOMALY_LABEL: {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "tp": float(tp),
                    "fp": float(fp),
                    "fn": float(fn),
                    "gray_rate": gray / n if n else 0.0,
                }
            },
            escalation_rate=escalated / n if n else 0.0,
            judge_calls=escalated,
            resolved_locally_pct=100.0 * (n - gray) / n if n else 0.0,
        )


@dataclass
class _AnomalySnapshot:
    version: str
    model: CentroidAnomalyModel
    profiles: dict[str, OperatingProfile]


class AnomalyHandle:
    """runtime handle for one named anomaly detector."""

    task = "anomaly"

    def __init__(
        self,
        *,
        config: Any,
        encoder_key: Any,
        encoder_cache: Any,
        artifacts: Any,
        lock: Any,
        judge: Any,
        budget: Any,
        ledger: Any,
        feature_adapter: Any,
        violations: Any = None,
    ) -> None:
        from hybrid_classifier.telemetry.violations import ViolationRegistry

        self.config = config
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.artifacts = artifacts
        self.lock = lock
        self.judge = judge
        self.budget = budget
        self.ledger = ledger
        self.feature_adapter = feature_adapter
        self.violations = violations or ViolationRegistry()
        self._snapshots: dict[str, _AnomalySnapshot] = {}
        self.run_id = uuid.uuid4().hex[:12]

    # -- persistence -------------------------------------------------------
    def _read_snapshot(self, version: str) -> _AnomalySnapshot:
        from hybrid_classifier.telemetry.violations import ManifestHashMismatchError

        try:
            self.artifacts.verify_version(version)
            v_dir = self.artifacts.root / version
            model = CentroidAnomalyModel.load(v_dir)
            payload = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        except ManifestHashMismatchError:
            self.violations.record("manifest_hash_mismatch")
            raise
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(
                f"{self.config.name!r}/{version}: anomaly artifact unreadable: {exc}"
            ) from exc
        if not isinstance(payload, dict) or payload.get("task") != "anomaly":
            raise ValueError(f"{self.config.name!r}/{version}: artifact is not an anomaly artifact")
        return _AnomalySnapshot(version, model, deserialize_anomaly_profiles(payload))

    def _current(self) -> _AnomalySnapshot | None:
        version = self.artifacts.read_current_target()
        if version is None:
            return None
        cached = self._snapshots.get(version)
        if cached is not None:
            from hybrid_classifier.telemetry.violations import ManifestHashMismatchError

            try:
                self.artifacts.verify_version(version)
            except ManifestHashMismatchError:
                self.violations.record("manifest_hash_mismatch")
                raise
            return cached
        snap = self._read_snapshot(version)
        self._snapshots[version] = snap
        return snap

    @property
    def artifact_version(self) -> str:
        return self.artifacts.read_current_target() or "unfitted"

    def save(self, model: CentroidAnomalyModel, profiles: dict[str, OperatingProfile], violations: Any) -> str:
        """publish a fitted model and its profile bands as a new promoted version."""
        from hybrid_classifier.loop.promote import PromotionStore

        prom = PromotionStore(self.artifacts, lock=self.lock, violations=violations)
        version = prom.train_publish(
            model,
            profiles,
            manifest_extra={
                "task": "anomaly",
                "train_mode": model.train_mode,
                "calibration_source": model.calibration_source,
                "encoder_id": self.config.encoder.encoder_id,
                "encoder_revision": self.config.encoder.revision,
                "train_items": model.normal_count + model.anomaly_count,
            },
            profiles_payload=serialize_anomaly_profiles(profiles),
        )
        self._snapshots.clear()
        return version

    def load(self) -> tuple[str, CentroidAnomalyModel, dict[str, OperatingProfile]]:
        """load the current promoted version after verifying its hashes."""
        snap = self._current()
        if snap is None:
            raise RuntimeError(f"anomaly detector {self.config.name!r} must be fitted before predict")
        return snap.version, snap.model, snap.profiles

    # -- training ----------------------------------------------------------
    def _encode(self, items: Sequence[Item]) -> list[list[float]]:
        adapted = self.feature_adapter.adapt_items(items) if self.feature_adapter is not None else list(items)
        return [list(v) for v in self.encoder_cache.encode_items(self.encoder_key, adapted)]

    def train(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        violations: Any,
        *,
        calibrate_bands: bool = False,
    ) -> str:
        if len(items) != len(gold_labels):
            raise ValueError("items and gold_labels must have equal length")
        flags = [is_anomaly_labels(g) for g in gold_labels]
        with self.lock.acquire():
            vectors = self._encode(items)
            normal_vectors = [v for v, a in zip(vectors, flags) if not a]
            anomaly_vectors = [v for v, a in zip(vectors, flags) if a]
            model = CentroidAnomalyModel()
            model.fit(normal_vectors)
            model.anomaly_count = len(anomaly_vectors)
            model.train_mode = "labeled" if anomaly_vectors else "normal_only"
            oof_distances, folds_used = _oof_normal_distances(normal_vectors)
            model.set_reference(oof_distances)
            model.calibration_source = "oof_quantile" if folds_used >= 2 else "quantile"
            profiles = dict(self.config.profiles)
            if calibrate_bands:
                normal_scores = [model.score_distance(d) for d in oof_distances]
                anomaly_scores = [model.score(v) for v in anomaly_vectors]
                prefix = "calibrated:oof" if folds_used >= 2 else "calibrated"
                profiles = calibrate_anomaly_bands(
                    normal_scores, anomaly_scores, profiles, source_prefix=prefix
                )
            version = self.save(model, profiles, violations)
        return version

    # -- prediction --------------------------------------------------------
    def _profiles_for(self, snap: _AnomalySnapshot) -> dict[str, OperatingProfile]:
        profiles = dict(snap.profiles)
        # bands set explicitly in config override the saved bands without retraining.
        for name, prof in self.config.profiles.items():
            if prof.default_band.source == "config":
                profiles[name] = prof
            elif name not in profiles:
                profiles[name] = prof
        return profiles

    def _judge_dispatch(self, request: JudgeRequest) -> tuple[JudgeVerdict | None, str]:
        from hybrid_classifier.judges.base import ManagedJudgeBase

        if isinstance(self.judge, ManagedJudgeBase):
            if self.ledger is None:
                return None, "unescalated:error"
            from hybrid_classifier.runtime.scorer import SinglePassScorer

            helper = SinglePassScorer(
                classifier=self.config.name,
                encoder_key=self.encoder_key,
                encoder_cache=self.encoder_cache,
                head=None,  # type: ignore[arg-type]
                profiles={},
                default_profile=self.config.default_profile,
                judge=self.judge,
                budget=self.budget,
                ledger=self.ledger,
                max_tokens=self.config.judge.max_tokens,
                max_retries=self.config.judge.max_retries,
                run_id=self.run_id,
            )
            _called, verdict, status = helper._dispatch_with_ledger(request, run_id=self.run_id)
            return verdict, status
        if self.budget is not None and not self.budget.try_consume(1):
            return None, "unescalated:budget"
        try:
            if self.budget is not None:
                with self.budget.semaphore:
                    verdicts = self.judge.judge([request])
            else:
                verdicts = self.judge.judge([request])
        except Exception:
            return None, "unescalated:error"
        if verdicts:
            return verdicts[0], "judged"
        return None, "unescalated:no_verdict"

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
        ledger: Any = None,
    ) -> list[AnomalyPrediction]:
        if not items:
            return []
        snap = self._current()
        if snap is None:
            raise RuntimeError(f"anomaly detector {self.config.name!r} must be fitted before predict")
        if ledger is not None:
            self.ledger = ledger
        profs = self._profiles_for(snap)
        requested = tuple(profiles) if profiles else (self.config.default_profile,)
        for p_name in requested:
            if p_name not in profs:
                raise KeyError(f"unknown profile {p_name!r} for anomaly detector {self.config.name!r}")
        vectors = self._encode(items)
        contract = AnomalyJudgeContract()
        judge_enabled = (
            allow_judge
            and self.config.judge.mode != "off"
            and self.judge is not None
            and getattr(self.judge, "judge_id", "") != "noop"
        )

        out: list[AnomalyPrediction] = []
        for idx, item in enumerate(items):
            distance = snap.model.distance(vectors[idx])
            score = snap.model.score_distance(distance)
            zones = {p: profs[p].default_band.classify_score(score) for p in requested}
            gray_profiles = [p for p in requested if zones[p] == "gray"]
            verdict: JudgeVerdict | None = None
            status = ""
            judged: bool | None = None
            called = False
            if gray_profiles:
                if not judge_enabled:
                    status = "unescalated:judge_off"
                else:
                    request = JudgeRequest(
                        classifier=self.config.name,
                        item_id=item.id,
                        text=item.text,
                        candidate_labels=(ANOMALY_LABEL, NORMAL_LABEL),
                        scores={ANOMALY_LABEL: score, "distance": distance},
                        profiles=tuple(gray_profiles),
                        metadata=dict(item.metadata),
                    )
                    verdict, status = self._judge_dispatch(request)
                    called = status != "unescalated:budget"
                    if verdict is not None:
                        judged = contract.parse_verdict(verdict)
            decisions: dict[str, ProfileDecision] = {}
            statuses: dict[str, str] = {}
            for p_name in requested:
                prof = profs[p_name]
                zone = zones[p_name]
                escalated = False
                if zone == "reject":
                    decision, accepted, gray = "reject", (), ()
                elif zone == "accept":
                    decision, accepted, gray = "accept", (ANOMALY_LABEL,), ()
                else:
                    gray = (ANOMALY_LABEL,)
                    if judged is not None:
                        escalated = True
                        decision = "accept" if judged else "reject"
                        accepted = (ANOMALY_LABEL,) if judged else ()
                        gray = ()
                    else:
                        escalated = called
                        fallback = prof.gray_fallback
                        if fallback == "accept":
                            decision, accepted = "accept", (ANOMALY_LABEL,)
                        elif fallback == "reject":
                            decision, accepted = "reject", ()
                        else:
                            decision, accepted = "undecided", ()
                    statuses[p_name] = status
                decisions[p_name] = ProfileDecision(
                    profile=p_name,
                    preset=prof.preset,
                    accepted_labels=accepted,
                    decisions={ANOMALY_LABEL: decision},
                    gray_labels=gray,
                    escalated=escalated,
                    verdict=verdict if zone == "gray" else None,
                )
            out.append(
                AnomalyPrediction(
                    classifier=self.config.name,
                    item_id=item.id,
                    scores={ANOMALY_LABEL: score, "distance": distance},
                    by_profile=decisions,
                    artifact_version=snap.version,
                    distance=distance,
                    escalation_status=statuses,
                )
            )
        return out

    def evaluate(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, EvalMetrics]:
        if len(items) != len(gold_labels):
            raise ValueError("items and gold_labels must have equal length")
        req = tuple(profiles) if profiles else tuple(self.config.active_profiles)
        preds = self.predict(items, profiles=req, allow_judge=False)
        gold = [is_anomaly_labels(g) for g in gold_labels]
        return {
            p: AnomalyEvaluator.compute(
                classifier=self.config.name, profile=p, predictions=preds, gold_anomaly=gold
            )
            for p in req
        }


class AnomalyTask(TaskStrategy):
    """registered strategy for task = "anomaly" (local-first outlier and novelty detection)."""

    name = "anomaly"
    aliases: tuple[str, ...] = ("outlier", "novelty")
    cli_catches_predict_errors = True

    def validate_config(self, spec: Any) -> None:
        if not spec.profiles:
            raise ValueError(f"anomaly detector {spec.name!r} must define at least one profile")
        if spec.default_profile not in spec.profiles:
            raise ValueError(
                f"anomaly detector {spec.name!r} default_profile {spec.default_profile!r} not in profiles"
            )
        for profile_name in spec.active_profiles:
            if profile_name not in spec.profiles:
                raise ValueError(
                    f"anomaly detector {spec.name!r} active_profile {profile_name!r} not in profiles"
                )
        if spec.encoder.dims <= 0:
            raise ValueError(f"anomaly detector {spec.name!r} encoder.dims must be positive")
        if spec.features.type not in {"text", "dict_signals"}:
            raise ValueError(
                f"anomaly detector {spec.name!r} unsupported features.type: {spec.features.type!r}"
            )
        if spec.judge.max_calls_per_run < 0:
            raise ValueError(f"anomaly detector {spec.name!r} judge.max_calls_per_run must be >= 0")

    @property
    def trainer(self) -> Any:
        return CentroidAnomalyModel

    @property
    def uncertainty(self) -> Any:
        return calibrate_anomaly_bands

    @property
    def judge_contract(self) -> JudgeContract:
        return AnomalyJudgeContract()

    @property
    def evaluator(self) -> Any:
        return AnomalyEvaluator

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        return AnomalyHandle(
            config=spec,
            encoder_key=parts.encoder_key,
            encoder_cache=catalog.encoder_cache,
            artifacts=parts.store,
            lock=parts.lock,
            judge=parts.judge,
            budget=parts.budget,
            ledger=parts.ledger,
            feature_adapter=parts.feature_adapter,
            violations=catalog.violations,
        )

    def train_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        handle = catalog.load(name)
        version = handle.train(items, gold_labels, catalog.violations, calibrate_bands=calibrate_bands)
        catalog.reload(name)
        return version

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(
            f"{name!r} is an anomaly task; train it with label sets through ClassifierCatalog.train"
        )

    def predict(
        self,
        handle: Any,
        items: Sequence[Any],
        *,
        profiles: Sequence[str] | None,
        allow_judge: bool,
        judge_all_labels: bool | None,
        ledger: Any,
    ) -> list[Any]:
        return handle.predict(
            items,
            profiles=profiles,
            allow_judge=allow_judge,
            judge_all_labels=judge_all_labels,
            ledger=ledger,
        )

    def evaluate_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        handle = catalog.load(name)
        return handle.evaluate(items, gold_labels, profiles=profiles)

    def evaluate_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        raise ValueError(f"{name!r} is an anomaly task; evaluate it with label sets")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        raise ValueError(f"{name!r} is an anomaly task; the self-improvement loop is not supported yet")

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        return {
            "task": "anomaly",
            "classifier": pred.classifier,
            "item_id": pred.item_id,
            "artifact_version": pred.artifact_version,
            "anomaly_score": round(float(pred.scores.get(ANOMALY_LABEL, 0.0)), 6),
            "distance": round(float(getattr(pred, "distance", pred.scores.get("distance", 0.0))), 6),
            "scores": {k: round(v, 6) for k, v in pred.scores.items()},
            "by_profile": {
                pname: {
                    "preset": pdec.preset,
                    "accepted_labels": list(pdec.accepted_labels),
                    "decisions": dict(pdec.decisions),
                    "gray_labels": list(pdec.gray_labels),
                    "escalated": pdec.escalated,
                }
                for pname, pdec in pred.by_profile.items()
            },
        }

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        return AnomalyPrediction(
            classifier=str(payload["classifier"]),
            item_id=str(payload["item_id"]),
            scores={k: float(v) for k, v in payload.get("scores", {}).items()},
            by_profile={
                pname: ProfileDecision(
                    profile=pname,
                    preset=p["preset"],
                    accepted_labels=tuple(p.get("accepted_labels", [])),
                    decisions=dict(p.get("decisions", {})),
                    gray_labels=tuple(p.get("gray_labels", [])),
                    escalated=bool(p.get("escalated", False)),
                )
                for pname, p in payload.get("by_profile", {}).items()
            },
            artifact_version=str(payload.get("artifact_version", "unversioned")),
            distance=float(payload.get("scores", {}).get("distance", 0.0)),
        )
