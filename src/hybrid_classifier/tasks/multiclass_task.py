"""multiclass task strategy: mutually exclusive single-winner classifier over k >= 2 classes.

Each item gets exactly one winning class. A softmax (multinomial logistic) head
produces normalized class probabilities that sum to 1. An item is decided locally
only when both the top-1 probability and the top-1 minus top-2 margin clear the
profile gate; otherwise it is gray and escalates to the judge.

Precision-vs-recall tradeoff of the gray gate (see MulticlassGate):
- recall: accepts lower top-1 confidence and a smaller margin before escalating,
  so more items are decided locally. Preferred error: a wrong local winner
  (a false commitment) over an unnecessary judge call.
- balanced: middle thresholds; weights wrong local winners and judge calls equally.
- precision: requires higher top-1 confidence and a larger margin, so more items
  escalate to the judge. Preferred error: a judge call over a wrong local winner.
"""

from __future__ import annotations

from hybrid_classifier.loop.manifests import ShardManifestEmitter

from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import threading
from typing import Any, Sequence, ClassVar

from hybrid_classifier.models import (
    EvalMetrics,
    Item,
    JudgeRequest,
    JudgeVerdict,
    Prediction as BasePrediction,
    ProfileDecision,
)
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy

MULTICLASS_HEAD_TYPE = "multiclass_softmax"


# -- trainer / head ---------------------------------------------------------


def _softmax(logits: Sequence[float]) -> list[float]:
    top = max(logits)
    exps = [math.exp(z - top) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


class MulticlassSoftmaxHead:
    """softmax regression head: one weight vector per class, probabilities sum to 1."""

    name: str = MULTICLASS_HEAD_TYPE

    def __init__(
        self,
        *,
        learning_rate: float = 0.2,
        epochs: int = 80,
        l2: float = 0.01,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.labels: tuple[str, ...] = ()
        self._dims = 0
        self._weights: list[list[float]] = []
        self._biases: list[float] = []

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> None:
        if len(features) != len(label_sets):
            raise ValueError("features and label_sets must have equal length")
        if not features:
            raise ValueError("features must be non-empty")
        if len(labels) < 2:
            raise ValueError("multiclass task needs at least 2 classes")
        if len(set(labels)) != len(labels):
            raise ValueError("multiclass classes must be unique")
        dims = len(features[0])
        if dims == 0:
            raise ValueError("feature vectors must be non-empty")
        index = {label: k for k, label in enumerate(labels)}
        targets: list[int] = []
        for row, gold in zip(features, label_sets):
            if len(row) != dims:
                raise ValueError("feature vectors must have equal length")
            targets.append(_single_class_index(gold, index))
        k_count = len(labels)
        n = len(features)
        weights = [[0.0] * dims for _ in range(k_count)]
        biases = [0.0] * k_count
        for _ in range(self.epochs):
            grad_w = [[0.0] * dims for _ in range(k_count)]
            grad_b = [0.0] * k_count
            for x, y in zip(features, targets):
                probs = _softmax(
                    [biases[k] + sum(w * xi for w, xi in zip(weights[k], x)) for k in range(k_count)]
                )
                for k in range(k_count):
                    err = probs[k] - (1.0 if k == y else 0.0)
                    if err == 0.0:
                        continue
                    gk = grad_w[k]
                    for j in range(dims):
                        gk[j] += err * x[j]
                    grad_b[k] += err
            for k in range(k_count):
                wk = weights[k]
                gk = grad_w[k]
                for j in range(dims):
                    wk[j] -= self.learning_rate * (gk[j] / n + self.l2 * wk[j])
                biases[k] -= self.learning_rate * grad_b[k] / n
        self.labels = tuple(labels)
        self._dims = dims
        self._weights = weights
        self._biases = biases

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.labels:
            raise RuntimeError("multiclass head must be fitted or loaded before predict_scores")
        out: list[dict[str, float]] = []
        for x in features:
            if len(x) != self._dims:
                raise ValueError(f"Expected feature dim {self._dims}, got {len(x)}")
            probs = _softmax(
                [
                    self._biases[k] + sum(w * xi for w, xi in zip(self._weights[k], x))
                    for k in range(len(self.labels))
                ]
            )
            out.append({label: float(p) for label, p in zip(self.labels, probs)})
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.name,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "dims": self._dims,
            "labels": list(self.labels),
            "weights": self._weights,
            "biases": self._biases,
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "MulticlassSoftmaxHead":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        if payload.get("type") != MULTICLASS_HEAD_TYPE:
            raise ValueError(f"artifact head type {payload.get('type')!r} is not a multiclass head")
        head = cls(
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
            l2=float(payload["l2"]),
        )
        head.labels = tuple(payload["labels"])
        head._dims = int(payload["dims"])
        head._weights = [[float(v) for v in row] for row in payload["weights"]]
        head._biases = [float(v) for v in payload["biases"]]
        return head


class MulticlassTrainer:
    """trainer strategy that fits a MulticlassSoftmaxHead."""

    name = MULTICLASS_HEAD_TYPE

    def __init__(self, *, learning_rate: float = 0.2, epochs: int = 80, l2: float = 0.01) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> MulticlassSoftmaxHead:
        head = MulticlassSoftmaxHead(
            learning_rate=self.learning_rate, epochs=self.epochs, l2=self.l2
        )
        head.fit(features, label_sets, labels)
        return head


def _single_class_index(gold: Sequence[str], index: dict[str, int]) -> int:
    uniq = list(dict.fromkeys(str(g) for g in gold))
    if len(uniq) != 1:
        raise ValueError(
            f"multiclass rows need exactly one class, got {uniq!r}"
        )
    if uniq[0] not in index:
        raise ValueError(f"unknown multiclass class {uniq[0]!r}; classes: {list(index)}")
    return index[uniq[0]]


def single_class(gold: Sequence[str], labels: Sequence[str]) -> str:
    """validate and return the one class of a multiclass gold row."""
    return labels[_single_class_index(gold, {label: k for k, label in enumerate(labels)})]


# -- uncertainty: top-1 and margin gray gate ---------------------------------


@dataclass(frozen=True)
class MulticlassGate:
    """gray-zone gate for one profile: local winner needs top1 >= min_top1 and margin >= min_margin.

    margin is the top-1 probability minus the top-2 probability. An item that fails
    either test is gray and escalates to the judge.

    Precision-vs-recall tradeoff:
    - recall (preferred error: wrong local winner): lower min_top1 and min_margin,
      so lower-confidence items are still decided locally and fewer escalate.
    - balanced (preferred error: equal): middle thresholds.
    - precision (preferred error: judge call): higher min_top1 and min_margin, so
      only confident, well-separated winners are decided locally.
    """

    preset: str
    min_top1: float
    min_margin: float
    gray_fallback: str
    source: str = "preset"
    target_local_accuracy: float = 0.0

    def is_confident(self, top1: float, margin: float) -> bool:
        return top1 >= self.min_top1 and margin >= self.min_margin

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "min_top1": self.min_top1,
            "min_margin": self.min_margin,
            "gray_fallback": self.gray_fallback,
            "source": self.source,
            "target_local_accuracy": self.target_local_accuracy,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MulticlassGate":
        return cls(
            preset=str(raw["preset"]),
            min_top1=float(raw["min_top1"]),
            min_margin=float(raw["min_margin"]),
            gray_fallback=str(raw.get("gray_fallback", "undecided")),
            source=str(raw.get("source", "preset")),
            target_local_accuracy=float(raw.get("target_local_accuracy", 0.0)),
        )


# Defaults before calibration, and the local-accuracy floor each preset asks of
# out-of-fold calibration. Ordering: recall <= balanced <= precision on both gates.
DEFAULT_GATES: dict[str, MulticlassGate] = {
    "recall": MulticlassGate("recall", 0.40, 0.05, "accept", target_local_accuracy=0.70),
    "balanced": MulticlassGate("balanced", 0.55, 0.15, "undecided", target_local_accuracy=0.82),
    "precision": MulticlassGate("precision", 0.75, 0.30, "reject", target_local_accuracy=0.92),
}

_PRESET_RANK = {"recall": 0, "balanced": 1, "precision": 2}


def default_gate(preset: str) -> MulticlassGate:
    return DEFAULT_GATES.get(preset, DEFAULT_GATES["balanced"])


def top1_margin(scores: dict[str, float], labels: Sequence[str]) -> tuple[str, str, float, float]:
    """return (top-1 class, top-2 class, top-1 probability, margin); ties keep class order."""
    order = sorted(range(len(labels)), key=lambda k: (-scores[labels[k]], k))
    first, second = labels[order[0]], labels[order[1]]
    top1 = float(scores[first])
    return first, second, top1, top1 - float(scores[second])


class MulticlassGateCalibrator:
    """tune top-1 and margin gates per profile on out-of-fold probabilities.

    For each preset the calibrator searches a grid of (min_top1, min_margin) pairs
    and keeps pairs whose locally decided out-of-fold items reach the preset's
    local-accuracy floor; among those it maximizes local coverage, then prefers the
    lower thresholds. If no pair reaches the floor, it keeps the pair with the best
    local accuracy. Finally gates are made monotone across presets so precision is
    never looser than balanced, and balanced never looser than recall.
    """

    top1_grid = tuple(round(0.30 + 0.05 * i, 2) for i in range(14))
    margin_grid = tuple(round(0.0 + 0.05 * i, 2) for i in range(13))

    def calibrate(
        self,
        oof_scores: Sequence[dict[str, float]],
        gold: Sequence[str],
        labels: Sequence[str],
        preset: str,
        *,
        source: str,
    ) -> MulticlassGate:
        base = default_gate(preset)
        rows = []
        for scores, g in zip(oof_scores, gold):
            first, _, top1, margin = top1_margin(scores, labels)
            rows.append((top1, margin, first == g))
        if not rows:
            return base
        best_ok: tuple[float, float, float] | None = None
        best_any: tuple[float, float, float] | None = None
        for t in self.top1_grid:
            for m in self.margin_grid:
                local = [ok for top1, margin, ok in rows if top1 >= t and margin >= m]
                if not local:
                    continue
                acc = sum(local) / len(local)
                coverage = len(local) / len(rows)
                if acc >= base.target_local_accuracy:
                    key = (coverage, -t, -m)
                    if best_ok is None or key > best_ok:
                        best_ok = key
                key_any = (acc, coverage, -t, -m)
                if best_any is None or key_any > best_any:
                    best_any = key_any
        chosen = best_ok if best_ok is not None else best_any
        if chosen is None:
            return replace(base, source=source)
        return replace(base, min_top1=-chosen[1], min_margin=-chosen[2], source=source)


def enforce_gate_order(gates: dict[str, MulticlassGate], presets: dict[str, str]) -> dict[str, MulticlassGate]:
    """make gates monotone: a stricter preset never gets a looser top-1 or margin gate."""
    ranked = sorted(gates, key=lambda n: _PRESET_RANK.get(presets.get(n, "balanced"), 1))
    out: dict[str, MulticlassGate] = {}
    top1_floor = 0.0
    margin_floor = 0.0
    for name in ranked:
        gate = gates[name]
        new_top1 = max(gate.min_top1, top1_floor)
        new_margin = max(gate.min_margin, margin_floor)
        if new_top1 != gate.min_top1 or new_margin != gate.min_margin:
            gate = replace(gate, min_top1=new_top1, min_margin=new_margin)
        top1_floor, margin_floor = new_top1, new_margin
        out[name] = gate
    return out


# -- judge contract -----------------------------------------------------------


class MulticlassJudgeContract(JudgeContract):
    """multiclass judge contract: asks for exactly one class and replaces the local winner."""

    def build_prompt(self, request: JudgeRequest) -> str:
        return (
            "choose exactly one class for this item.\n"
            f"classifier: {request.classifier}\n"
            f"classes: {list(request.candidate_labels)}\n"
            f"text: {request.text}"
        )

    def parse_verdict(self, verdict: JudgeVerdict) -> str | None:
        accepted = list(dict.fromkeys(verdict.accepted_labels))
        return accepted[0] if len(accepted) == 1 else None

    def merge_verdict(self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]) -> Any:
        chosen = self.parse_verdict(verdict)
        return local if chosen is None else chosen


# -- evaluator ----------------------------------------------------------------


def compute_multiclass_metrics(
    *,
    classifier: str,
    profile: str,
    labels: Sequence[str],
    gold: Sequence[str],
    predicted: Sequence[str | None],
    gray: Sequence[bool],
    judge_calls: int,
) -> EvalMetrics:
    """single-winner metrics: precision over decided items, recall over all items, macro f1."""
    n = len(gold)
    decided = [(g, p) for g, p in zip(gold, predicted) if p is not None]
    correct = sum(1 for g, p in decided if g == p)
    precision = correct / len(decided) if decided else 0.0
    recall = correct / n if n else 0.0
    micro = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    per_label: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    zero = 0
    for label in labels:
        tp = sum(1 for g, p in zip(gold, predicted) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, predicted) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, predicted) if g == label and p != label)
        lp = tp / (tp + fp) if tp + fp else 0.0
        lr = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * lp * lr / (lp + lr) if lp + lr > 0 else 0.0
        if f1 == 0.0:
            zero += 1
        f1s.append(f1)
        per_label[label] = {"precision": lp, "recall": lr, "f1": f1, "support": float(tp + fn)}
    gray_count = sum(1 for g in gray if g)
    return EvalMetrics(
        classifier=classifier,
        profile=profile,
        precision=precision,
        recall=recall,
        micro_f1=micro,
        macro_f1=sum(f1s) / len(f1s) if f1s else 0.0,
        zero_f1_count=zero,
        per_label=per_label,
        escalation_rate=gray_count / n if n else 0.0,
        judge_calls=judge_calls,
        resolved_locally_pct=100.0 * (n - gray_count) / n if n else 0.0,
    )


class MulticlassEvaluator:
    """held-out evaluator for multiclass; promotion compares macro f1."""

    metrics = staticmethod(compute_multiclass_metrics)


# -- runtime handle -----------------------------------------------------------


@dataclass
class _MulticlassSnapshot:
    version: str
    head: MulticlassSoftmaxHead
    gates: dict[str, MulticlassGate] = field(default_factory=dict)


class MulticlassHandle:
    """runtime state for one multiclass task: artifact snapshot, gating, and judge escalation."""

    task = "multiclass"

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
        self.config = config
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.artifacts = artifacts
        self.lock = lock
        self.judge = judge
        self.budget = budget
        self.ledger = ledger
        self.feature_adapter = feature_adapter
        self.violations = violations
        self._lock = threading.Lock()
        self.snapshot: _MulticlassSnapshot | None = None
        version = artifacts.current_version()
        if version is not None:
            self.snapshot = self._load_snapshot(version)
        self.artifact_version = version if version is not None else "unfitted"

    def _load_snapshot(self, version: str) -> _MulticlassSnapshot:
        self.artifacts.verify_version(version)
        v_dir = Path(self.artifacts.root) / version
        head = MulticlassSoftmaxHead.load(v_dir)
        payload = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("task") != "multiclass":
            raise ValueError(f"{self.config.name}/{version}: artifact is not a multiclass artifact")
        gates = {name: MulticlassGate.from_dict(raw) for name, raw in payload.get("gates", {}).items()}
        return _MulticlassSnapshot(version=version, head=head, gates=gates)

    def _gates(self) -> dict[str, MulticlassGate]:
        gates: dict[str, MulticlassGate] = {}
        saved = self.snapshot.gates if self.snapshot is not None else {}
        for name, prof in self.config.profiles.items():
            gates[name] = saved.get(name) or replace(default_gate(prof.preset))
        return gates

    def _vectors(self, items: Sequence[Item]) -> list[list[float]]:
        adapted = self.feature_adapter.adapt_items(items)
        return self.encoder_cache.encode_items(self.encoder_key, adapted)

    def fit(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool,
    ) -> tuple[MulticlassSoftmaxHead, dict[str, Any]]:
        """fit a head and its gates without publishing; returns (head, profiles payload)."""
        from hybrid_classifier.calibration.bands import compute_oof_scores

        labels = tuple(self.config.labels)
        if len(items) != len(gold_labels):
            raise ValueError("items and gold_labels must have equal length")
        gold = [single_class(g, labels) for g in gold_labels]
        spec = self.config.head
        trainer = MulticlassTrainer(
            learning_rate=spec.learning_rate, epochs=spec.epochs, l2=spec.l2
        )
        with self.lock.acquire():
            vectors = self._vectors(items)
            head = trainer.fit(vectors, [[g] for g in gold], labels)
            presets = {name: prof.preset for name, prof in self.config.profiles.items()}
            gates = {name: default_gate(preset) for name, preset in presets.items()}
            source = "preset"
            if calibrate_bands:
                groups = [str(it.metadata.get("group", "") or it.content_sha) for it in items]
                oof, folds = compute_oof_scores(
                    vectors, [[g] for g in gold], labels, groups, trainer
                )
                if oof and folds >= 2:
                    source = "calibrated:oof"
                else:
                    oof = head.predict_scores(vectors)
                    source = "calibrated"
                calibrator = MulticlassGateCalibrator()
                gates = {
                    name: calibrator.calibrate(oof, gold, labels, preset, source=source)
                    for name, preset in presets.items()
                }
            gates = enforce_gate_order(gates, presets)
            payload = {
                "task": "multiclass",
                "calibration_source": source,
                "gates": {name: gate.to_dict() for name, gate in gates.items()},
            }
            return head, payload

    def train(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool,
    ) -> str:
        from hybrid_classifier.loop.promote import PromotionStore

        with self.lock.acquire():
            head, payload = self.fit(items, gold_labels, calibrate_bands=calibrate_bands)
            prom = PromotionStore(self.artifacts, lock=self.lock, violations=self.violations)
            version = prom.train_publish(
                head,
                {},
                manifest_extra={
                    "task": "multiclass",
                    "encoder_id": self.config.encoder.encoder_id,
                    "encoder_revision": self.config.encoder.revision,
                    "train_items": len(items),
                },
                profiles_payload=payload,
            )
        return version

    def _judge_dispatch(self, request: JudgeRequest, ledger: Any) -> JudgeVerdict | None:
        from hybrid_classifier.judges.base import ManagedJudgeBase

        if isinstance(self.judge, ManagedJudgeBase):
            if ledger is None:
                return None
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
                ledger=ledger,
                max_tokens=self.config.judge.max_tokens,
                max_retries=self.config.judge.max_retries,
            )
            _called, verdict, _status = helper._dispatch_with_ledger(request, run_id="multiclass")
            return verdict
        if not self.budget.try_consume(1):
            return None
        try:
            with self.budget.semaphore:
                verdicts = self.judge.judge([request])
        except Exception:
            return None
        return verdicts[0] if verdicts else None

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None,
        allow_judge: bool,
        ledger: Any,
    ) -> list[Any]:
        if self.snapshot is None:
            raise RuntimeError(f"multiclass {self.config.name!r} must be fitted before predict")
        head = self.snapshot.head
        labels = tuple(head.labels)
        gates = self._gates()
        names = tuple(profiles) if profiles else (self.config.default_profile,)
        for name in names:
            if name not in gates:
                raise KeyError(f"unknown profile {name!r} for multiclass {self.config.name!r}")
        vectors = self._vectors(items)
        scores = head.predict_scores(vectors)
        tops = [top1_margin(s, labels) for s in scores]
        gray_by_profile = {
            name: [not gates[name].is_confident(t[2], t[3]) for t in tops] for name in names
        }
        judge_enabled = (
            allow_judge and self.config.judge.mode != "off" and self.judge is not None
        )
        contract = MulticlassJudgeContract()
        verdicts: dict[int, str | None] = {}
        called: set[int] = set()
        for idx, item in enumerate(items):
            gray_names = [name for name in names if gray_by_profile[name][idx]]
            if not gray_names or not judge_enabled:
                continue
            request = JudgeRequest(
                classifier=self.config.name,
                item_id=item.id,
                text=item.text,
                candidate_labels=labels,
                scores=dict(scores[idx]),
                profiles=tuple(gray_names),
                metadata=dict(item.metadata),
            )
            verdict = self._judge_dispatch(request, ledger or self.ledger)
            called.add(idx)
            chosen = contract.parse_verdict(verdict) if verdict is not None else None
            verdicts[idx] = chosen if chosen in labels else None

        out: list[Any] = []
        for idx, item in enumerate(items):
            first, second, _top1, _margin = tops[idx]
            by_profile: dict[str, ProfileDecision] = {}
            for name in names:
                gate = gates[name]
                decisions: dict[str, str] = {label: "reject" for label in labels}
                if not gray_by_profile[name][idx]:
                    decisions[first] = "accept"
                    by_profile[name] = ProfileDecision(
                        profile=name,
                        preset=gate.preset,  # type: ignore[arg-type]
                        accepted_labels=(first,),
                        decisions=decisions,
                        gray_labels=(),
                        escalated=False,
                    )
                    continue
                judged = verdicts.get(idx)
                escalated = idx in called
                if judged is not None:
                    decisions[judged] = "accept"
                    accepted: tuple[str, ...] = (judged,)
                elif gate.gray_fallback == "accept":
                    decisions[first] = "accept"
                    accepted = (first,)
                else:
                    decisions[first] = "gray" if gate.gray_fallback == "undecided" else "reject"
                    decisions[second] = decisions[first] if second != first else decisions[second]
                    accepted = ()
                by_profile[name] = ProfileDecision(
                    profile=name,
                    preset=gate.preset,  # type: ignore[arg-type]
                    accepted_labels=accepted,
                    decisions=decisions,
                    gray_labels=(first, second),
                    escalated=escalated,
                )
            pred = BasePrediction(
                classifier=self.config.name,
                item_id=item.id,
                scores=dict(scores[idx]),
                by_profile=by_profile,
                artifact_version=self.snapshot.version,
            )
            object.__setattr__(pred, "task", "multiclass")
            out.append(pred)
        return out

    def evaluate(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None,
    ) -> dict[str, EvalMetrics]:
        labels = tuple(self.config.labels)
        gold = [single_class(g, labels) for g in gold_labels]
        names = tuple(profiles) if profiles else tuple(self.config.active_profiles)
        preds = self.predict(items, profiles=names, allow_judge=False, ledger=None)
        out: dict[str, EvalMetrics] = {}
        for name in names:
            decs = [p.for_profile(name) for p in preds]
            out[name] = compute_multiclass_metrics(
                classifier=self.config.name,
                profile=name,
                labels=labels,
                gold=gold,
                predicted=[d.accepted_labels[0] if d.accepted_labels else None for d in decs],
                gray=[bool(d.gray_labels) for d in decs],
                judge_calls=0,
            )
        return out


# -- loop ---------------------------------------------------------------------


@dataclass
class MulticlassLoopResult(ShardManifestEmitter):
    producer_loop: ClassVar[str] = "multiclass"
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
    heldout_eval: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


class MulticlassLoop:
    """multiclass self-improvement loop: curate, train, calibrate, held-out eval, gate, promote.

    Matches the classifier, estimator and ranker loops: the candidate is staged with
    save_candidate and becomes current only when the held-out gate promotes it.
    A rejected candidate stays off current, and rollback returns to a previously
    promoted version through PromotionStore (gate-rejected versions are refused).

    Gate (held-out, default profile): with no incumbent the candidate is promoted.
    Otherwise it is promoted only when its held-out macro F1 is not below the
    incumbent's by more than macro_f1_tolerance, so a regressed candidate never
    becomes current.
    """

    def __init__(
        self,
        catalog: Any,
        name: str,
        *,
        heldout_fraction: float = 0.25,
        seed: int = 0,
        macro_f1_tolerance: float = 0.0,
        **_options: Any,
    ) -> None:
        from hybrid_classifier.loop.curate import CurateStage

        self.catalog = catalog
        self.name = name
        self.curate = CurateStage(heldout_fraction=heldout_fraction, seed=seed)
        self.macro_f1_tolerance = macro_f1_tolerance

    def _decide(
        self,
        head: MulticlassSoftmaxHead,
        gates: dict[str, MulticlassGate],
        vectors: Sequence[Sequence[float]],
        profile: str,
    ) -> tuple[list[str | None], list[bool]]:
        labels = tuple(head.labels)
        gate = gates[profile]
        predicted: list[str | None] = []
        gray: list[bool] = []
        for scores in head.predict_scores(vectors):
            first, _second, top1, margin = top1_margin(scores, labels)
            is_gray = not gate.is_confident(top1, margin)
            gray.append(is_gray)
            if not is_gray or gate.gray_fallback == "accept":
                predicted.append(first)
            else:
                predicted.append(None)
        return predicted, gray

    def _evaluate(
        self,
        handle: Any,
        head: MulticlassSoftmaxHead,
        gates: dict[str, MulticlassGate],
        rows: Sequence[Any],
        model: str,
    ) -> dict[str, Any]:
        labels = tuple(handle.config.labels)
        gold = [single_class(tuple(r.labels), labels) for r in rows]
        vectors = handle._vectors([r.item for r in rows])
        out: dict[str, Any] = {}
        for name in handle.config.active_profiles:
            predicted, gray = self._decide(head, gates, vectors, name)
            out[name] = compute_multiclass_metrics(
                classifier=self.name,
                profile=name,
                labels=labels,
                gold=gold,
                predicted=predicted,
                gray=gray,
                judge_calls=0,
            ).__dict__
        profile = handle.config.default_profile
        if profile not in out:
            predicted, gray = self._decide(head, gates, vectors, profile)
            out[profile] = compute_multiclass_metrics(
                classifier=self.name,
                profile=profile,
                labels=labels,
                gold=gold,
                predicted=predicted,
                gray=gray,
                judge_calls=0,
            ).__dict__
        summary = dict(out[profile])
        summary["model"] = model
        summary["by_profile"] = out
        return summary

    def run(
        self, rows: Sequence[Any], heldout: Sequence[Any] | None = None, *, promote: bool = True
    ) -> MulticlassLoopResult:
        import uuid

        from hybrid_classifier.loop.promote import PromotionStore

        run_id = uuid.uuid4().hex[:12]
        handle = self.catalog.load(self.name)
        store = handle.artifacts
        promotions = PromotionStore(store, lock=handle.lock, violations=self.catalog.violations)
        baseline = store.read_current_target()
        split = self.curate.run(self.name, rows, heldout)
        train_items = [r.item for r in split.train]
        train_gold = [tuple(r.labels) for r in split.train]
        head, payload = handle.fit(train_items, train_gold, calibrate_bands=True)
        gates = handle._gates()
        saved = {name: MulticlassGate.from_dict(raw) for name, raw in payload.get("gates", {}).items()}
        gates = {name: saved.get(name, gate) for name, gate in gates.items()}

        candidate_eval = self._evaluate(handle, head, gates, split.heldout, "candidate")
        incumbent_eval: dict[str, Any] | None = None
        if baseline is not None:
            inc = handle._load_snapshot(baseline)
            inc_gates = handle._gates()
            inc_gates = {name: inc.gates.get(name, gate) for name, gate in inc_gates.items()}
            incumbent_eval = self._evaluate(handle, inc.head, inc_gates, split.heldout, "incumbent")

        if incumbent_eval is None:
            gate_ok = True
            reason = "no incumbent"
        else:
            limit = incumbent_eval["macro_f1"] - self.macro_f1_tolerance
            gate_ok = candidate_eval["macro_f1"] >= limit
            reason = (
                "held-out macro f1 not worse than incumbent"
                if gate_ok
                else "held-out macro f1 regressed beyond tolerance"
            )
        gate = {
            "promote": gate_ok,
            "reason": reason,
            "metric": "macro_f1",
            "macro_f1_tolerance": self.macro_f1_tolerance,
            "candidate_macro_f1": candidate_eval["macro_f1"],
            "incumbent_macro_f1": incumbent_eval["macro_f1"] if incumbent_eval else None,
        }
        version = promotions.save_candidate(
            head,
            {},
            manifest_extra={
                "task": "multiclass",
                "encoder_id": handle.config.encoder.encoder_id,
                "encoder_revision": handle.config.encoder.revision,
                "loop_run_id": run_id,
                "split_manifest_hash": split.manifest_hash,
                "train_items": len(split.train),
                "heldout_items": len(split.heldout),
                "calibrated": True,
                "gate": gate,
            },
            profiles_payload=payload,
        )
        if gate_ok and promote:
            promotions.promote(version, baseline_version=baseline)
        if not promote and gate_ok:
            gate["promotion_skipped"] = "inner shard in wave"
        self.catalog.reload(self.name)
        return MulticlassLoopResult(
            run_id=run_id,
            classifier=self.name,
            task="multiclass",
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
            heldout_eval=candidate_eval["by_profile"],
        )

    def rollback(self, target_version: str | None = None) -> str:
        from hybrid_classifier.loop.promote import PromotionStore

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
            wave_id=wave_id, producer_loop="multiclass", parent_run_id=parent_run_id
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

        kwargs.setdefault("task_type", "multiclass")
        return result.to_shard_manifest(
            wave_id=wave_id, shard_id=shard_id, producer_loop="multiclass", **kwargs
        )


# -- strategy -----------------------------------------------------------------

class MulticlassTask(TaskStrategy):
    """registered strategy for task = "multiclass" (mutually exclusive single winner)."""

    name = "multiclass"
    aliases: tuple[str, ...] = ("multi_class",)

    def validate_config(self, spec: Any) -> None:
        spec._validate_classifier()
        if len(spec.labels) < 2:
            raise ValueError(
                f"multiclass {spec.name!r} must declare at least 2 mutually exclusive classes"
            )

    @property
    def trainer(self) -> Any:
        return MulticlassTrainer

    @property
    def uncertainty(self) -> Any:
        return MulticlassGateCalibrator

    @property
    def judge_contract(self) -> JudgeContract:
        return MulticlassJudgeContract()

    @property
    def evaluator(self) -> Any:
        return MulticlassEvaluator

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        return MulticlassHandle(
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
        version = handle.train(items, gold_labels, calibrate_bands=calibrate_bands)
        catalog.reload(name)
        return version

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(f"{name!r} is a multiclass task; use ClassifierCatalog.train")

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
        raise ValueError(f"{name!r} is a multiclass task; use ClassifierCatalog.evaluate")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        return MulticlassLoop(catalog, name, **options)

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        # derive from the rounded wire scores so local and daemon CLI output agree
        wire_scores = {k: round(v, 4) for k, v in pred.scores.items()}
        ordered = sorted(wire_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ordered) >= 2:
            top1_label, _, top1_score, margin = top1_margin(wire_scores, list(wire_scores))
        elif ordered:
            top1_label, top1_score, margin = ordered[0][0], float(ordered[0][1]), float(ordered[0][1])
        else:
            top1_label, top1_score, margin = None, 0.0, 0.0
        payload = {
            "task": "multiclass",
            "top1_label": top1_label,
            "top1_score": round(float(top1_score), 4),
            "margin": round(float(margin), 4),
            "classifier": pred.classifier,
            "item_id": pred.item_id,
            "artifact_version": pred.artifact_version,
            "scores": {k: round(v, 4) for k, v in pred.scores.items()},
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
        return payload

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        from hybrid_classifier.daemon.client import _prediction_from_dict

        pred = _prediction_from_dict(payload)
        object.__setattr__(pred, "task", "multiclass")
        return pred
