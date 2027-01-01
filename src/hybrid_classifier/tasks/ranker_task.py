"""ranker task strategy: candidate scoring and routing over named targets.

A ranker (alias "router") scores every declared label as a routing target, turns
the per-label scores into a normalized distribution, and returns the ranked
(label, score) order, the top-k candidates, and the top-1 versus top-2 margin.

Gray-zone gating uses the calibrated top-1 versus top-2 margin. When the margin
is below the profile's margin threshold the route is ambiguous and escalates to
the judge when one is configured (judge.mode is not "off").

Precision-vs-recall tradeoff across the three presets:
- recall: prefers false positives (a wrong local route costs less than a missed
  or delayed one). It accepts smaller margins before escalating and widens top-k,
  so the right target is more likely to be among the returned candidates.
- balanced: weighs a wrong local route and an escalation equally; an ambiguous
  route without a judge verdict is returned as undecided.
- precision: prefers false negatives (a wrong local route is costly, as in
  trigger or action routing). It requires a wider margin before routing locally,
  so more ambiguous routes escalate, and an ambiguous route without a judge
  verdict is rejected rather than routed.
"""

from __future__ import annotations

from hybrid_classifier.loop.manifests import ShardManifestEmitter

from dataclasses import asdict, dataclass, field, replace
import math
import threading
from typing import Any, Sequence, ClassVar

from hybrid_classifier.calibration.bands import compute_oof_scores
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.judges.base import ManagedJudgeBase
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.loop.train import LinearLogisticTrainer
from hybrid_classifier.models import (
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    ThresholdBand,
)
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy
from hybrid_classifier.telemetry.violations import ManifestHashMismatchError

RANKER_TASK_NAMES = ("ranker", "router")

# Default top-1 versus top-2 margin below which a route is ambiguous.
DEFAULT_MARGIN_THRESHOLDS: dict[str, float] = {
    "recall": 0.05,
    "balanced": 0.15,
    "precision": 0.30,
}

# Default number of ranked candidates returned per profile.
DEFAULT_TOP_K: dict[str, int] = {
    "recall": 5,
    "balanced": 3,
    "precision": 1,
}

# Local top-1 accuracy the calibrated margin threshold aims for on routed items.
CALIBRATION_ACCURACY_TARGETS: dict[str, float] = {
    "recall": 0.60,
    "balanced": 0.75,
    "precision": 0.90,
}

# Smallest calibrated margin threshold. A threshold of 0.0 would mark no route
# gray (gray means margin < threshold), so calibration never goes below this
# floor and --calibrate-bands cannot silently disable gray-zone escalation.
# The floor is one calibration grid step, below the recall preset default (0.05),
# and keeps precision >= balanced >= recall > 0.
MIN_CALIBRATED_MARGIN_THRESHOLD = 0.01

_GRAY_FALLBACK: dict[str, str] = {
    "recall": "accept",
    "balanced": "undecided",
    "precision": "reject",
}


def normalize_scores(scores: dict[str, float], labels: Sequence[str]) -> dict[str, float]:
    """turn independent per-label probabilities into one distribution over labels."""

    logits: dict[str, float] = {}
    for label in labels:
        p = min(max(float(scores.get(label, 0.0)), 1e-9), 1.0 - 1e-9)
        logits[label] = math.log(p / (1.0 - p))
    if not logits:
        return {}
    top = max(logits.values())
    exps = {label: math.exp(v - top) for label, v in logits.items()}
    total = sum(exps.values())
    return {label: v / total for label, v in exps.items()}


def rank_scores(normalized: dict[str, float]) -> list[tuple[str, float]]:
    """ranked (label, score) order, ties broken by label name for determinism."""

    return sorted(normalized.items(), key=lambda kv: (-kv[1], kv[0]))


def margin_of(ranked: Sequence[tuple[str, float]]) -> float:
    """top-1 versus top-2 margin; a single candidate has margin equal to its score."""

    if not ranked:
        return 0.0
    if len(ranked) == 1:
        return float(ranked[0][1])
    return float(ranked[0][1] - ranked[1][1])


def margin_threshold_for(profile: OperatingProfile) -> float:
    band = profile.default_band
    if band.source.startswith("ranker"):
        return float(band.low)
    return DEFAULT_MARGIN_THRESHOLDS.get(profile.preset, DEFAULT_MARGIN_THRESHOLDS["balanced"])


def top_k_for(profile: OperatingProfile, n_labels: int) -> int:
    k = DEFAULT_TOP_K.get(profile.preset, DEFAULT_TOP_K["balanced"])
    return max(1, min(k, n_labels))


def calibrate_margin_thresholds(
    oof_ranked: Sequence[Sequence[tuple[str, float]]],
    gold_labels: Sequence[Sequence[str]],
    presets: Sequence[str],
    *,
    source_prefix: str,
) -> dict[str, tuple[float, str]]:
    """pick a margin threshold per preset from out-of-fold rankings.

    For each preset, choose the smallest threshold on a 0.01 grid such that the
    local top-1 accuracy of items routed locally (margin >= threshold) reaches
    the preset's accuracy target. If no threshold reaches it, keep the default.
    The result is clamped so precision >= balanced >= recall thresholds, which
    keeps the documented tradeoff: precision needs a wider margin to route
    locally, recall accepts smaller margins.
    """

    margins = [margin_of(r) for r in oof_ranked]
    correct = [
        bool(r) and r[0][0] in set(gold) for r, gold in zip(oof_ranked, gold_labels)
    ]
    chosen: dict[str, tuple[float, str]] = {}
    for preset in presets:
        target = CALIBRATION_ACCURACY_TARGETS.get(preset, 0.75)
        default = DEFAULT_MARGIN_THRESHOLDS.get(preset, 0.15)
        picked: float | None = None
        for step in range(0, 101):
            thr = step / 100.0
            routed = [c for m, c in zip(margins, correct) if m >= thr]
            if routed and sum(routed) / len(routed) >= target:
                picked = thr
                break
        if picked is None:
            chosen[preset] = (default, "ranker:preset")
        elif picked < MIN_CALIBRATED_MARGIN_THRESHOLD:
            # local top-1 already meets the target at threshold 0.0; keep a
            # small gray zone instead of disabling escalation.
            chosen[preset] = (MIN_CALIBRATED_MARGIN_THRESHOLD, f"ranker:{source_prefix}:floor")
        else:
            chosen[preset] = (picked, f"ranker:{source_prefix}")
    order = ["recall", "balanced", "precision"]
    present = [p for p in order if p in chosen]
    for lower, upper in zip(present, present[1:]):
        if chosen[upper][0] < chosen[lower][0]:
            chosen[upper] = (chosen[lower][0], chosen[upper][1])
    return chosen


@dataclass(frozen=True)
class RankerProfileDecision:
    """routing decision for one profile on one item."""

    profile: str
    preset: str
    route: str | None
    accepted_labels: tuple[str, ...]
    decisions: dict[str, str]
    gray_labels: tuple[str, ...]
    escalated: bool
    gray: bool
    margin: float
    margin_threshold: float
    top_k: tuple[tuple[str, float], ...]
    source: str
    fallback_applied: bool = False
    verdict: JudgeVerdict | None = None


@dataclass(frozen=True)
class RankerPrediction:
    """one ranked routing result with shared scores and per-profile decisions."""

    classifier: str
    item_id: str
    scores: dict[str, float]
    ranked: tuple[tuple[str, float], ...]
    margin: float
    by_profile: dict[str, RankerProfileDecision]
    artifact_version: str = "unversioned"
    task: str = "ranker"
    escalation_status: str | None = None


@dataclass(frozen=True)
class RankerMetrics:
    """held-out ranking metrics for one profile."""

    classifier: str
    profile: str
    preset: str
    top1_accuracy: float
    mrr: float
    topk_recall: float
    top_k: int
    route_accuracy: float
    gray_rate: float
    escalation_rate: float
    judge_calls: int = 0
    items: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ranker_metrics(
    *,
    classifier: str,
    profile: str,
    preset: str,
    ranked: Sequence[Sequence[tuple[str, float]]],
    gold_labels: Sequence[Sequence[str]],
    routes: Sequence[str | None],
    gray: Sequence[bool],
    escalated: Sequence[bool],
    top_k: int,
) -> RankerMetrics:
    n = len(ranked)
    if n == 0:
        return RankerMetrics(classifier, profile, preset, 0.0, 0.0, 0.0, top_k, 0.0, 0.0, 0.0)
    top1 = 0
    rr = 0.0
    topk = 0
    routed = 0
    for order, gold, route in zip(ranked, gold_labels, routes):
        gold_set = set(gold)
        labels = [lbl for lbl, _ in order]
        if labels and labels[0] in gold_set:
            top1 += 1
        best = next((i for i, lbl in enumerate(labels) if lbl in gold_set), None)
        if best is not None:
            rr += 1.0 / (best + 1)
        if any(lbl in gold_set for lbl in labels[:top_k]):
            topk += 1
        if route is not None and route in gold_set:
            routed += 1
    return RankerMetrics(
        classifier=classifier,
        profile=profile,
        preset=preset,
        top1_accuracy=top1 / n,
        mrr=rr / n,
        topk_recall=topk / n,
        top_k=top_k,
        route_accuracy=routed / n,
        gray_rate=sum(1 for g in gray if g) / n,
        escalation_rate=sum(1 for e in escalated if e) / n,
        judge_calls=sum(1 for e in escalated if e),
        items=n,
    )


class RankerJudgeContract(JudgeContract):
    """ranker judge contract: the judge picks one route among the top candidates."""

    def build_prompt(self, request: JudgeRequest) -> str:
        candidates = ", ".join(request.candidate_labels)
        return (
            "choose the single best routing target for this item.\n"
            f"router: {request.classifier}\n"
            f"candidates: {candidates}\n"
            f"text: {request.text}\n"
            "return JSON with accepted_labels holding exactly one candidate."
        )

    def parse_verdict(self, verdict: JudgeVerdict) -> str | None:
        return verdict.accepted_labels[0] if verdict.accepted_labels else None

    def merge_verdict(self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]) -> Any:
        allowed = set(gray)
        for label in verdict.accepted_labels:
            if label in allowed:
                return label
        return local


@dataclass
class _RankerSnapshot:
    version: str
    head: LinearLogisticHead
    profiles: dict[str, OperatingProfile]


class RankerHandle:
    """runtime state for one named ranker, reading the current artifact per request."""

    task = "ranker"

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
        self._snapshot_lock = threading.Lock()
        self._snapshots: dict[str, _RankerSnapshot] = {}
        self.artifact_version = "unfitted"

    # -- artifacts ---------------------------------------------------------
    def _load(self, version: str) -> _RankerSnapshot:
        try:
            ver, head, profiles = self.artifacts.load_version_verified(version)
        except ManifestHashMismatchError:
            self.violations.record("manifest_hash_mismatch")
            raise
        if not isinstance(head, LinearLogisticHead):
            raise ValueError(f"{self.config.name!r}/{version}: artifact is not a ranker artifact")
        return _RankerSnapshot(version=ver, head=head, profiles=dict(profiles))

    def _resolve_snapshot(self) -> _RankerSnapshot | None:
        version = self.artifacts.read_current_target()
        if version is None:
            return None
        with self._snapshot_lock:
            cached = self._snapshots.get(version)
        if cached is not None:
            try:
                self.artifacts.verify_version(version)
            except ManifestHashMismatchError:
                self.violations.record("manifest_hash_mismatch")
                raise
            return cached
        snap = self._load(version)
        with self._snapshot_lock:
            self._snapshots[snap.version] = snap
            self.artifact_version = snap.version
        return snap

    def _profiles(self, snap: _RankerSnapshot) -> dict[str, OperatingProfile]:
        profiles = dict(snap.profiles)
        for name, prof in self.config.profiles.items():
            if prof.default_band.source == "config":
                base = profiles.get(name, prof)
                profiles[name] = replace(
                    base,
                    preset=prof.preset,
                    default_band=ThresholdBand(
                        low=prof.default_band.low,
                        high=max(prof.default_band.low, base.default_band.high),
                        source="ranker:config",
                    ),
                )
        for name, prof in self.config.profiles.items():
            profiles.setdefault(name, prof)
        return profiles

    # -- scoring -----------------------------------------------------------
    def _vectors(self, items: Sequence[Any]) -> list[Any]:
        adapted = self.feature_adapter.adapt_items(items)
        return self.encoder_cache.encode_items(self.encoder_key, adapted)

    def _rank_vectors(
        self, head: LinearLogisticHead, vectors: Sequence[Any]
    ) -> list[tuple[dict[str, float], list[tuple[str, float]]]]:
        labels = tuple(self.config.labels)
        out = []
        for raw in head.predict_scores(vectors):
            norm = normalize_scores(raw, labels)
            out.append((norm, rank_scores(norm)))
        return out

    def _gold(self, gold_labels: Sequence[Sequence[str]], n: int) -> list[tuple[str, ...]]:
        if len(gold_labels) != n:
            raise ValueError("items and gold labels must have equal length")
        known = set(self.config.labels)
        out: list[tuple[str, ...]] = []
        for idx, gold in enumerate(gold_labels, start=1):
            kept = tuple(g for g in gold if g in known)
            if not kept:
                raise ValueError(
                    f"row {idx} has no routing target among labels {list(self.config.labels)}"
                )
            out.append(kept)
        return out

    # -- train -------------------------------------------------------------
    def train(
        self,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        violations: Any,
        *,
        calibrate_bands: bool = False,
    ) -> str:
        if not items:
            raise ValueError(f"ranker {self.config.name!r} needs at least one training row")
        gold = self._gold(gold_labels, len(items))
        with self.lock.acquire():
            head, profiles = self.fit(items, gold, calibrate_bands=calibrate_bands)
            prom = PromotionStore(self.artifacts, lock=self.lock, violations=violations)
            version = prom.train_publish(
                head,
                profiles,
                manifest_extra={
                    "task": "ranker",
                    "encoder_id": self.config.encoder.encoder_id,
                    "encoder_revision": self.config.encoder.revision,
                    "train_items": len(items),
                    "calibrated": bool(calibrate_bands),
                },
            )
        return version

    def fit(
        self,
        items: Sequence[Any],
        gold: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> tuple[LinearLogisticHead, dict[str, OperatingProfile]]:
        """fit the ranker head and margin thresholds without publishing an artifact."""

        spec = self.config
        vectors = self._vectors(items)
        head = LinearLogisticHead(
            learning_rate=spec.head.learning_rate,
            epochs=spec.head.epochs,
            l2=spec.head.l2,
        )
        head.fit(vectors, gold, spec.labels)
        profiles: dict[str, OperatingProfile] = {}
        for name, prof in spec.profiles.items():
            profiles[name] = replace(
                prof,
                default_band=ThresholdBand(
                    low=DEFAULT_MARGIN_THRESHOLDS.get(prof.preset, 0.15),
                    high=1.0,
                    source="ranker:preset",
                ),
            )
        if calibrate_bands:
            groups = [str(it.metadata.get("group", "") or it.content_sha) for it in items]
            trainer = LinearLogisticTrainer(
                learning_rate=spec.head.learning_rate,
                epochs=spec.head.epochs,
                l2=spec.head.l2,
            )
            oof_scores, folds_used = compute_oof_scores(
                vectors, gold, spec.labels, groups, trainer
            )
            if oof_scores and folds_used >= 2:
                source_prefix = "calibrated:oof"
            else:
                oof_scores = head.predict_scores(vectors)
                source_prefix = "calibrated"
            oof_ranked = [
                rank_scores(normalize_scores(s, spec.labels)) for s in oof_scores
            ]
            presets = sorted({p.preset for p in profiles.values()})
            tuned = calibrate_margin_thresholds(
                oof_ranked, gold, presets, source_prefix=source_prefix
            )
            for name, prof in list(profiles.items()):
                thr, source = tuned[prof.preset]
                profiles[name] = replace(
                    prof,
                    default_band=ThresholdBand(low=thr, high=1.0, source=source),
                )
        return head, profiles

    # -- judge -------------------------------------------------------------
    def _judge_dispatch(self, request: JudgeRequest) -> tuple[JudgeVerdict | None, str]:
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
            )
            _called, verdict, status = helper._dispatch_with_ledger(request)
            return verdict, status
        if not self.budget.try_consume(1):
            return None, "unescalated:budget"
        try:
            with self.budget.semaphore:
                verdicts = self.judge.judge([request])
        except Exception:
            return None, "unescalated:error"
        if verdicts:
            return verdicts[0], "judged"
        return None, "unescalated:no_verdict"

    # -- predict -----------------------------------------------------------
    def predict(
        self,
        items: Sequence[Any],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        ledger: Any = None,
    ) -> list[RankerPrediction]:
        snap = self._resolve_snapshot()
        if snap is None:
            raise RuntimeError(f"ranker {self.config.name!r} must be fitted before predict")
        if ledger is not None:
            self.ledger = ledger
        all_profiles = self._profiles(snap)
        req = tuple(profiles) if profiles else (self.config.default_profile,)
        for p_name in req:
            if p_name not in all_profiles:
                raise KeyError(f"unknown profile {p_name!r} for ranker {self.config.name!r}")
        labels = tuple(self.config.labels)
        ranked_rows = self._rank_vectors(snap.head, self._vectors(items))
        judge_enabled = (
            allow_judge and self.config.judge.mode != "off" and self.judge is not None
        )
        contract = RankerJudgeContract()
        out: list[RankerPrediction] = []
        for item, (norm, ranked) in zip(items, ranked_rows):
            margin = margin_of(ranked)
            local_top = ranked[0][0] if ranked else None
            plan: dict[str, tuple[OperatingProfile, float, int, bool]] = {}
            for p_name in req:
                prof = all_profiles[p_name]
                thr = margin_threshold_for(prof)
                k = top_k_for(prof, len(labels))
                plan[p_name] = (prof, thr, k, margin < thr)
            gray_profiles = [p for p in req if plan[p][3]]
            verdict: JudgeVerdict | None = None
            status: str | None = None
            if gray_profiles:
                if not judge_enabled:
                    status = "unescalated:judge_off"
                else:
                    widest = max(plan[p][2] for p in gray_profiles)
                    candidates = tuple(lbl for lbl, _ in ranked[: max(widest, 2)])
                    request = JudgeRequest(
                        classifier=self.config.name,
                        item_id=item.id,
                        text=item.text,
                        candidate_labels=candidates,
                        scores=dict(norm),
                        profiles=tuple(gray_profiles),
                        metadata=dict(item.metadata),
                    )
                    verdict, status = self._judge_dispatch(request)
            judged_route = (
                contract.merge_verdict(None, verdict, [lbl for lbl, _ in ranked])
                if verdict is not None
                else None
            )
            decisions: dict[str, RankerProfileDecision] = {}
            for p_name in req:
                prof, thr, k, gray = plan[p_name]
                top_k = tuple((lbl, round(s, 6)) for lbl, s in ranked[:k])
                route: str | None = local_top
                source = "local"
                fallback = False
                escalated = False
                if gray:
                    escalated = status not in (None, "unescalated:judge_off")
                    if judged_route is not None:
                        route = judged_route
                        source = "judge"
                    else:
                        fallback = True
                        fb = _GRAY_FALLBACK.get(prof.preset, "undecided")
                        source = f"fallback:{fb}"
                        if fb != "accept":
                            route = None
                label_decisions = {
                    lbl: ("accept" if lbl == route else "reject") for lbl in labels
                }
                if gray and route is None and local_top is not None:
                    label_decisions[local_top] = "gray"
                decisions[p_name] = RankerProfileDecision(
                    profile=p_name,
                    preset=prof.preset,
                    route=route,
                    accepted_labels=(route,) if route is not None else (),
                    decisions=label_decisions,
                    gray_labels=(local_top,) if gray and local_top is not None else (),
                    escalated=escalated,
                    gray=gray,
                    margin=margin,
                    margin_threshold=thr,
                    top_k=top_k,
                    source=source,
                    fallback_applied=fallback,
                    verdict=verdict if gray else None,
                )
            out.append(
                RankerPrediction(
                    classifier=self.config.name,
                    item_id=item.id,
                    scores=norm,
                    ranked=tuple(ranked),
                    margin=margin,
                    by_profile=decisions,
                    artifact_version=snap.version,
                    escalation_status=status,
                )
            )
        return out

    # -- evaluate ----------------------------------------------------------
    def evaluate(
        self,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, RankerMetrics]:
        gold = self._gold(gold_labels, len(items))
        req = tuple(profiles) if profiles else tuple(self.config.active_profiles)
        preds = self.predict(items, profiles=req, allow_judge=False)
        out: dict[str, RankerMetrics] = {}
        for p_name in req:
            decs = [p.by_profile[p_name] for p in preds]
            out[p_name] = compute_ranker_metrics(
                classifier=self.config.name,
                profile=p_name,
                preset=decs[0].preset if decs else "",
                ranked=[p.ranked for p in preds],
                gold_labels=gold,
                routes=[d.route for d in decs],
                gray=[d.gray for d in decs],
                escalated=[d.escalated for d in decs],
                top_k=len(decs[0].top_k) if decs else DEFAULT_TOP_K.get("balanced", 3),
            )
        return out


@dataclass
class RankerLoopResult(ShardManifestEmitter):
    producer_loop: ClassVar[str] = "ranker"
    run_id: str
    classifier: str
    task: str
    decision: str
    candidate_version: str | None
    incumbent_version: str | None
    current_version: str | None
    profile: str
    split: dict[str, Any] = field(default_factory=dict)
    candidate_eval: dict[str, Any] | None = None
    incumbent_eval: dict[str, Any] | None = None
    gate: dict[str, Any] = field(default_factory=dict)
    protocol_violations: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RankerLoop:
    """ranker self-improvement loop: curate, train, calibrate, held-out eval, gate, promote.

    Matches the classifier and estimator loops: the candidate is staged with
    save_candidate and becomes current only when the held-out gate promotes it.
    A rejected candidate stays off current, and rollback returns to a previously
    promoted version through PromotionStore (gate-rejected versions are refused).

    Gate (held-out, default profile): with no incumbent the candidate is promoted.
    Otherwise it is promoted only when its held-out top-1 accuracy is not below the
    incumbent's by more than top1_tolerance, so a regressed candidate never becomes
    current.
    """

    def __init__(
        self,
        catalog: Any,
        name: str,
        *,
        heldout_fraction: float = 0.25,
        seed: int = 0,
        top1_tolerance: float = 0.0,
        **_options: Any,
    ) -> None:
        from hybrid_classifier.loop.curate import CurateStage

        self.catalog = catalog
        self.name = name
        self.curate = CurateStage(heldout_fraction=heldout_fraction, seed=seed)
        self.top1_tolerance = top1_tolerance

    def _evaluate(
        self,
        handle: Any,
        head: LinearLogisticHead,
        profiles: dict[str, OperatingProfile],
        rows: Sequence[Any],
        model: str,
    ) -> dict[str, Any]:
        gold = handle._gold([tuple(r.labels) for r in rows], len(rows))
        ranked_rows = handle._rank_vectors(head, handle._vectors([r.item for r in rows]))
        profile = handle.config.default_profile
        prof = profiles.get(profile) or handle.config.profiles[profile]
        thr = margin_threshold_for(prof)
        k = top_k_for(prof, len(handle.config.labels))
        ranked = [order for _, order in ranked_rows]
        gray = [margin_of(order) < thr for order in ranked]
        routes: list[str | None] = []
        for order, is_gray in zip(ranked, gray):
            top = order[0][0] if order else None
            if is_gray and _GRAY_FALLBACK.get(prof.preset, "undecided") != "accept":
                routes.append(None)
            else:
                routes.append(top)
        metrics = compute_ranker_metrics(
            classifier=self.name,
            profile=profile,
            preset=prof.preset,
            ranked=ranked,
            gold_labels=gold,
            routes=routes,
            gray=gray,
            escalated=[False] * len(ranked),
            top_k=k,
        )
        payload = metrics.to_dict()
        payload["model"] = model
        return payload

    def run(
        self, rows: Sequence[Any], heldout: Sequence[Any] | None = None, *, promote: bool = True
    ) -> RankerLoopResult:
        import uuid

        run_id = uuid.uuid4().hex[:12]
        handle = self.catalog.load(self.name)
        store = handle.artifacts
        promotions = PromotionStore(store, lock=handle.lock, violations=self.catalog.violations)
        baseline = store.read_current_target()
        split = self.curate.run(self.name, rows, heldout)
        train_items = [r.item for r in split.train]
        train_gold = handle._gold([tuple(r.labels) for r in split.train], len(split.train))
        head, profiles = handle.fit(train_items, train_gold, calibrate_bands=True)

        candidate_eval = self._evaluate(handle, head, profiles, split.heldout, "candidate")
        incumbent_eval: dict[str, Any] | None = None
        if baseline is not None:
            inc = handle._load(baseline)
            incumbent_eval = self._evaluate(
                handle, inc.head, handle._profiles(inc), split.heldout, "incumbent"
            )

        if incumbent_eval is None:
            gate_ok = True
            reason = "no incumbent"
        else:
            limit = incumbent_eval["top1_accuracy"] - self.top1_tolerance
            gate_ok = candidate_eval["top1_accuracy"] >= limit
            reason = (
                "held-out top-1 accuracy not worse than incumbent"
                if gate_ok
                else "held-out top-1 accuracy regressed beyond tolerance"
            )
        gate = {
            "promote": gate_ok,
            "reason": reason,
            "metric": "top1_accuracy",
            "top1_tolerance": self.top1_tolerance,
            "candidate_top1_accuracy": candidate_eval["top1_accuracy"],
            "incumbent_top1_accuracy": (
                incumbent_eval["top1_accuracy"] if incumbent_eval else None
            ),
        }
        version = promotions.save_candidate(
            head,
            profiles,
            manifest_extra={
                "task": "ranker",
                "encoder_id": handle.config.encoder.encoder_id,
                "encoder_revision": handle.config.encoder.revision,
                "loop_run_id": run_id,
                "split_manifest_hash": split.manifest_hash,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "calibrated": True,
                "gate": gate,
            },
        )
        if gate_ok and promote:
            promotions.promote(version, baseline_version=baseline)
        if not promote and gate_ok:
            gate["promotion_skipped"] = "inner shard in wave"
        self.catalog.reload(self.name)
        return RankerLoopResult(
            run_id=run_id,
            classifier=self.name,
            task="ranker",
            decision=("promote" if gate_ok else "reject") if promote else ("shadow" if gate_ok else "reject"),
            candidate_version=version,
            incumbent_version=baseline,
            current_version=store.current_version(),
            profile=handle.config.default_profile,
            split={
                "method": split.split_method,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "dropped_duplicates": split.dropped_duplicates,
                "manifest_hash": split.manifest_hash,
            },
            candidate_eval=candidate_eval,
            incumbent_eval=incumbent_eval,
            gate=gate,
            protocol_violations=promotions.violations.snapshot(),
        )

    def rollback(self, target_version: str | None = None) -> str:
        handle = self.catalog.load(self.name)
        promotions = PromotionStore(
            handle.artifacts, lock=handle.lock, violations=self.catalog.violations
        )
        target = promotions.rollback(target_version)
        self.catalog.reload(self.name)
        return target

    def lineage(self, result: Any, *, wave_id: str, parent_run_id: str | None = None) -> Any:
        """lineage envelope for a result produced by this loop."""

        return result.lineage(
            wave_id=wave_id, producer_loop="ranker", parent_run_id=parent_run_id
        )

    def to_shard_manifest(
        self,
        result: Any,
        *,
        wave_id: str,
        shard_id: str = "shard-000",
        **kwargs: Any,
    ) -> Any:
        """shard manifest for a result produced by this loop; never promotes."""

        kwargs.setdefault("task_type", "ranker")
        return result.to_shard_manifest(
            wave_id=wave_id, shard_id=shard_id, producer_loop="ranker", **kwargs
        )


class RankerTask(TaskStrategy):
    """registered strategy for task = "ranker" (alias "router")."""

    name = "ranker"
    aliases: tuple[str, ...] = ("router",)
    cli_catches_predict_errors = True

    def validate_config(self, spec: Any) -> None:
        spec._validate_classifier()
        if len(spec.labels) < 2:
            raise ValueError(
                f"ranker {spec.name!r} must declare at least two labels as routing targets"
            )

    @property
    def trainer(self) -> Any:
        return LinearLogisticTrainer

    @property
    def uncertainty(self) -> Any:
        return calibrate_margin_thresholds

    @property
    def judge_contract(self) -> JudgeContract:
        return RankerJudgeContract()

    @property
    def evaluator(self) -> Any:
        return compute_ranker_metrics

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        return RankerHandle(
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
        version = handle.train(
            items, gold_labels, catalog.violations, calibrate_bands=calibrate_bands
        )
        catalog.reload(name)
        return version

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(f"{name!r} is a ranker task; use ClassifierCatalog.train")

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
            items, profiles=profiles, allow_judge=allow_judge, ledger=ledger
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
        raise ValueError(f"{name!r} is a ranker task; use ClassifierCatalog.evaluate")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        return RankerLoop(catalog, name, **options)

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        return {
            "task": "ranker",
            "classifier": pred.classifier,
            "item_id": pred.item_id,
            "artifact_version": pred.artifact_version,
            "scores": {k: round(v, 6) for k, v in pred.scores.items()},
            "ranked": [[lbl, round(s, 6)] for lbl, s in pred.ranked],
            "margin": round(pred.margin, 6),
            "escalation_status": pred.escalation_status,
            "by_profile": {
                pname: {
                    "preset": d.preset,
                    "route": d.route,
                    "accepted_labels": list(d.accepted_labels),
                    "decisions": dict(d.decisions),
                    "gray_labels": list(d.gray_labels),
                    "escalated": d.escalated,
                    "gray": d.gray,
                    "margin": round(d.margin, 6),
                    "margin_threshold": round(d.margin_threshold, 6),
                    "top_k": [[lbl, round(s, 6)] for lbl, s in d.top_k],
                    "source": d.source,
                    "fallback_applied": d.fallback_applied,
                }
                for pname, d in pred.by_profile.items()
            },
        }

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        by_profile = {
            pname: RankerProfileDecision(
                profile=pname,
                preset=d["preset"],
                route=d.get("route"),
                accepted_labels=tuple(d.get("accepted_labels", ())),
                decisions=dict(d.get("decisions", {})),
                gray_labels=tuple(d.get("gray_labels", ())),
                escalated=bool(d.get("escalated", False)),
                gray=bool(d.get("gray", False)),
                margin=float(d.get("margin", 0.0)),
                margin_threshold=float(d.get("margin_threshold", 0.0)),
                top_k=tuple((lbl, float(s)) for lbl, s in d.get("top_k", ())),
                source=str(d.get("source", "local")),
                fallback_applied=bool(d.get("fallback_applied", False)),
            )
            for pname, d in payload.get("by_profile", {}).items()
        }
        return RankerPrediction(
            classifier=payload["classifier"],
            item_id=payload["item_id"],
            scores=dict(payload.get("scores", {})),
            ranked=tuple((lbl, float(s)) for lbl, s in payload.get("ranked", ())),
            margin=float(payload.get("margin", 0.0)),
            by_profile=by_profile,
            artifact_version=payload.get("artifact_version", "unversioned"),
            escalation_status=payload.get("escalation_status"),
        )
