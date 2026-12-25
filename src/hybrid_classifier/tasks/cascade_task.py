"""cascade task strategy: hierarchical coarse-to-fine staged classifier.

labels are hierarchical paths such as "coarse/fine" (or "coarse:fine") split on a
configurable delimiter (default "/"). stage 1 predicts the coarse bucket with a
calibrated one-vs-rest head; stage 2 predicts the fine label(s) with one head per
coarse bucket, trained only on the rows of that bucket.

gray-zone gating runs at both stages, per operating profile:

- stage 1 gray: the top coarse score is inside the profile band, or the margin
  between the top two coarse scores is below the preset margin. the item is marked
  gray for judge escalation with the top-2 coarse buckets as candidates. without a
  judge verdict the preset fallback applies; the recall preset may instead use the
  optional top-2 coarse fallback and keep fine labels accepted under either bucket.
- stage 2 gray: stage 1 was confident but a fine label inside the resolved coarse
  bucket is inside the fine band. the item is marked gray with the resolved coarse
  context, so the judge only disambiguates the fine label among that bucket.

precision-vs-recall tradeoff across the presets (stage 1 margin and fallback):

- recall: margin 0.20, so more items are gray and reach the judge; false negatives
  (a missed bucket or fine label) cost more than extra candidates. without a judge,
  gray fine labels are accepted and the top-2 coarse fallback is on by default.
- balanced: margin 0.10; false positives and false negatives weigh equally.
  without a judge, gray labels are returned as undecided.
- precision: margin 0.05 and a higher band, so only clearly separated coarse
  buckets resolve locally; false positives (a wrong emitted path) cost more than
  misses. without a judge, gray labels are rejected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

from hybrid_classifier.calibration.bands import BandCalibrator, compute_oof_scores
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.models import (
    EvalMetrics,
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    Prediction as BasePrediction,
    ProfileDecision,
    ThresholdBand,
)
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy

DEFAULT_DELIMITER = "/"
ALT_DELIMITER = ":"

# minimum gap between the top two coarse scores for stage 1 to count as confident.
STAGE1_MARGIN: dict[str, float] = {"recall": 0.20, "balanced": 0.10, "precision": 0.05}

CASCADE_TRADEOFF: dict[str, str] = {
    "recall": (
        "recall-biased: wider stage 1 margin sends more items to the judge; false negatives "
        "are preferred over misses; without a judge, gray labels are accepted and the top-2 "
        "coarse fallback keeps fine labels accepted under either of the top two buckets."
    ),
    "balanced": (
        "balanced: moderate stage 1 margin; false positives and false negatives weigh equally; "
        "without a judge, gray labels are undecided."
    ),
    "precision": (
        "precision-biased: narrow stage 1 margin and higher band; false positives are preferred "
        "over wrong emitted paths; without a judge, gray labels are rejected."
    ),
}


def split_label(label: str, delimiter: str) -> tuple[str, str]:
    """split "coarse<delimiter>fine" into (coarse, fine); fine is "" when absent."""
    if delimiter and delimiter in label:
        coarse, fine = label.split(delimiter, 1)
        return coarse, fine
    return label, ""


def join_label(coarse: str, fine: str, delimiter: str) -> str:
    return coarse if fine == "" else f"{coarse}{delimiter}{fine}"


def resolve_delimiter(labels: Sequence[str], configured: str | None) -> str:
    """configured delimiter wins; otherwise infer ":" when labels use it and not "/"."""
    if configured:
        return configured
    if any(DEFAULT_DELIMITER in lbl for lbl in labels):
        return DEFAULT_DELIMITER
    if any(ALT_DELIMITER in lbl for lbl in labels):
        return ALT_DELIMITER
    return DEFAULT_DELIMITER


def _head_payload(head: LinearLogisticHead) -> dict[str, Any]:
    return {
        "learning_rate": head.learning_rate,
        "epochs": head.epochs,
        "l2": head.l2,
        "dims": head._dims,
        "labels": list(head.labels),
        "weights": head._weights,
        "biases": head._biases,
    }


def _head_from_payload(payload: dict[str, Any]) -> LinearLogisticHead:
    head = LinearLogisticHead(
        learning_rate=float(payload["learning_rate"]),
        epochs=int(payload["epochs"]),
        l2=float(payload["l2"]),
    )
    head.labels = tuple(payload["labels"])
    head._dims = int(payload["dims"])
    head._weights = {k: [float(v) for v in vec] for k, vec in payload["weights"].items()}
    head._biases = {k: float(v) for k, v in payload["biases"].items()}
    return head


def _new_head(spec: Any) -> LinearLogisticHead:
    return LinearLogisticHead(
        learning_rate=spec.head.learning_rate,
        epochs=spec.head.epochs,
        l2=spec.head.l2,
    )


@dataclass
class CascadeModel:
    """stage 1 coarse head plus one stage 2 fine head per coarse bucket."""

    name: str = "cascade"
    delimiter: str = DEFAULT_DELIMITER
    labels: tuple[str, ...] = ()
    coarse_labels: tuple[str, ...] = ()
    fine_by_coarse: dict[str, tuple[str, ...]] = field(default_factory=dict)
    coarse_head: LinearLogisticHead | None = None
    fine_heads: dict[str, LinearLogisticHead] = field(default_factory=dict)
    constant_fine: dict[str, str] = field(default_factory=dict)

    def fit(
        self,
        spec: Any,
        vectors: Sequence[Sequence[float]],
        gold_labels: Sequence[Sequence[str]],
    ) -> None:
        delim = self.delimiter
        coarse_sets: list[tuple[str, ...]] = []
        fine_sets: list[dict[str, list[str]]] = []
        for gold in gold_labels:
            per: dict[str, list[str]] = {}
            for lbl in gold:
                coarse, fine = split_label(str(lbl), delim)
                per.setdefault(coarse, [])
                if fine != "" and fine not in per[coarse]:
                    per[coarse].append(fine)
            coarse_sets.append(tuple(sorted(per)))
            fine_sets.append(per)
        head = _new_head(spec)
        head.fit(vectors, coarse_sets, self.coarse_labels)
        self.coarse_head = head
        self.fine_heads = {}
        self.constant_fine = {}
        for coarse in self.coarse_labels:
            fines = self.fine_by_coarse.get(coarse, ())
            idx = [i for i, per in enumerate(fine_sets) if coarse in per]
            if not fines or not idx:
                continue
            if len(fines) == 1:
                self.constant_fine[coarse] = fines[0]
                continue
            sub = _new_head(spec)
            sub.fit([vectors[i] for i in idx], [tuple(fine_sets[i][coarse]) for i in idx], fines)
            self.fine_heads[coarse] = sub

    def coarse_scores(self, vectors: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        assert self.coarse_head is not None
        return self.coarse_head.predict_scores(vectors)

    def fine_scores(self, coarse: str, vector: Sequence[float]) -> dict[str, float]:
        if coarse in self.constant_fine:
            return {self.constant_fine[coarse]: 1.0}
        head = self.fine_heads.get(coarse)
        if head is None:
            return {}
        return head.predict_scores([vector])[0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "cascade",
            "task": "cascade",
            "delimiter": self.delimiter,
            "labels": list(self.labels),
            "coarse_labels": list(self.coarse_labels),
            "fine_by_coarse": {k: list(v) for k, v in self.fine_by_coarse.items()},
            "constant_fine": dict(self.constant_fine),
            "coarse_head": None if self.coarse_head is None else _head_payload(self.coarse_head),
            "fine_heads": {k: _head_payload(v) for k, v in self.fine_heads.items()},
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "CascadeModel":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        if payload.get("task") != "cascade":
            raise ValueError("artifact is not a cascade artifact")
        model = cls(
            delimiter=str(payload.get("delimiter", DEFAULT_DELIMITER)),
            labels=tuple(str(x) for x in payload.get("labels", ())),
            coarse_labels=tuple(str(x) for x in payload.get("coarse_labels", ())),
            fine_by_coarse={
                str(k): tuple(str(x) for x in v)
                for k, v in payload.get("fine_by_coarse", {}).items()
            },
            constant_fine={str(k): str(v) for k, v in payload.get("constant_fine", {}).items()},
        )
        if payload.get("coarse_head") is not None:
            model.coarse_head = _head_from_payload(payload["coarse_head"])
        model.fine_heads = {str(k): _head_from_payload(v) for k, v in payload.get("fine_heads", {}).items()}
        return model


@dataclass(frozen=True)
class CascadeProfileDecision(ProfileDecision):
    """profile decision plus the cascade stage that went gray and its coarse context."""

    gray_stage: str = ""
    coarse_context: tuple[str, ...] = ()
    top2_fallback_applied: bool = False


@dataclass(frozen=True)
class CascadePrediction(BasePrediction):
    """prediction carrying task = "cascade" so wire dispatch finds the cascade strategy."""

    task: str = "cascade"


@dataclass(frozen=True)
class CascadeEvalMetrics(EvalMetrics):
    """label metrics plus coarse accuracy and fine accuracy."""

    coarse_accuracy: float = 0.0
    fine_accuracy: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _band_dict(band: ThresholdBand) -> dict[str, Any]:
    return {"low": band.low, "high": band.high, "source": band.source}


def _band_from(raw: dict[str, Any]) -> ThresholdBand:
    return ThresholdBand(low=float(raw["low"]), high=float(raw["high"]), source=str(raw.get("source", "preset")))


class CascadeHandle:
    """runtime handle for one cascade classifier: train, calibrate, predict, evaluate."""

    def __init__(
        self,
        *,
        catalog: Any,
        config: Any,
        parts: Any,
        model: CascadeModel | None,
        profiles: dict[str, OperatingProfile],
        fine_bands: dict[str, ThresholdBand],
        artifact_version: str,
    ) -> None:
        self.catalog = catalog
        self.config = config
        self.encoder_key = parts.encoder_key
        self.encoder_cache = catalog.encoder_cache
        self.artifacts = parts.store
        self.lock = parts.lock
        self.judge = parts.judge
        self.budget = parts.budget
        self.ledger = parts.ledger
        self.feature_adapter = parts.feature_adapter
        self.violations = catalog.violations
        self.model = model
        self.profiles = profiles
        self.fine_bands = fine_bands
        self.artifact_version = artifact_version
        self.delimiter = (
            model.delimiter
            if model is not None
            else resolve_delimiter(config.labels, getattr(config, "cascade_delimiter", None))
        )

    # -- persistence -------------------------------------------------------
    def _refresh(self) -> None:
        version = self.artifacts.read_current_target()
        if version is None or version == self.artifact_version:
            if version is not None:
                self.artifacts.verify_version(version)
            return
        self.artifacts.verify_version(version)
        v_dir = self.artifacts.root / version
        self.model = CascadeModel.load(v_dir)
        raw = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        self.profiles, self.fine_bands = _profiles_from_payload(raw, self.config.profiles)
        self.artifact_version = version
        self.delimiter = self.model.delimiter

    def train(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        from hybrid_classifier.loop.promote import PromotionStore

        if len(items) != len(gold_labels):
            raise ValueError("items and gold_labels must have equal length")
        if not items:
            raise ValueError("training items must be non-empty")
        delim = resolve_delimiter(self.config.labels, getattr(self.config, "cascade_delimiter", None))
        known = set(self.config.labels)
        for gold in gold_labels:
            for lbl in gold:
                if str(lbl) not in known:
                    raise ValueError(f"gold label {lbl!r} is not declared in labels")
        adapted = self.feature_adapter.adapt_items(items)
        with self.lock.acquire():
            vectors = self.encoder_cache.encode_items(self.encoder_key, adapted)
            model = CascadeModel(delimiter=delim, labels=tuple(self.config.labels))
            coarse: list[str] = []
            fine_map: dict[str, list[str]] = {}
            for lbl in self.config.labels:
                c, f = split_label(lbl, delim)
                if c not in fine_map:
                    fine_map[c] = []
                    coarse.append(c)
                if f != "" and f not in fine_map[c]:
                    fine_map[c].append(f)
            model.coarse_labels = tuple(coarse)
            model.fine_by_coarse = {k: tuple(v) for k, v in fine_map.items()}
            model.fit(self.config, vectors, gold_labels)

            profiles = dict(self.config.profiles)
            fine_bands = {name: prof.default_band for name, prof in profiles.items()}
            if calibrate_bands:
                profiles, fine_bands = self._calibrate(model, vectors, gold_labels, items, profiles)

            payload = _profiles_payload(profiles, fine_bands, delim)
            prom = PromotionStore(self.artifacts, lock=self.lock, violations=self.violations)
            version = prom.train_publish(
                model,
                profiles,
                manifest_extra={
                    "encoder_id": self.config.encoder.encoder_id,
                    "encoder_revision": self.config.encoder.revision,
                    "train_items": len(items),
                    "task": "cascade",
                },
                profiles_payload=payload,
            )
        self.catalog.reload(self.config.name)
        return version

    def _calibrate(
        self,
        model: CascadeModel,
        vectors: Sequence[Sequence[float]],
        gold_labels: Sequence[Sequence[str]],
        items: Sequence[Item],
        profiles: dict[str, OperatingProfile],
    ) -> tuple[dict[str, OperatingProfile], dict[str, ThresholdBand]]:
        """out-of-fold band calibration for stage 1 (coarse) and stage 2 (fine) scores."""
        from hybrid_classifier.loop.train import LinearLogisticTrainer
        from dataclasses import replace

        delim = model.delimiter
        groups = [str(it.metadata.get("group", "") or it.content_sha) for it in items]
        coarse_gold = [
            tuple(sorted({split_label(str(lbl), delim)[0] for lbl in gold})) for gold in gold_labels
        ]
        trainer = LinearLogisticTrainer(
            learning_rate=self.config.head.learning_rate,
            epochs=self.config.head.epochs,
            l2=self.config.head.l2,
        )
        coarse_oof, folds = compute_oof_scores(
            vectors, coarse_gold, model.coarse_labels, groups, trainer
        )
        prefix = "calibrated:oof"
        if not coarse_oof or folds < 2:
            coarse_oof = model.coarse_scores(vectors)
            prefix = "calibrated"

        # stage 2 out-of-fold scores: one row per (item, gold coarse) with fine labels.
        fine_rows: list[dict[str, float]] = []
        fine_gold: list[tuple[str, ...]] = []
        for coarse in model.coarse_labels:
            fines = model.fine_by_coarse.get(coarse, ())
            if len(fines) < 2:
                continue
            idx = [
                i
                for i, gold in enumerate(gold_labels)
                if any(split_label(str(lbl), delim)[0] == coarse for lbl in gold)
            ]
            if len(idx) < 4:
                continue
            sub_x = [vectors[i] for i in idx]
            sub_y = [
                tuple(
                    split_label(str(lbl), delim)[1]
                    for lbl in gold_labels[i]
                    if split_label(str(lbl), delim)[0] == coarse
                    and split_label(str(lbl), delim)[1] != ""
                )
                for i in idx
            ]
            sub_g = [groups[i] for i in idx]
            oof, f2 = compute_oof_scores(sub_x, sub_y, fines, sub_g, trainer)
            if not oof or f2 < 2:
                head = model.fine_heads.get(coarse)
                oof = head.predict_scores(sub_x) if head is not None else []
            for row, gold in zip(oof, sub_y):
                fine_rows.append({f"{coarse}{delim}{k}": v for k, v in row.items()})
                fine_gold.append(tuple(f"{coarse}{delim}{g}" for g in gold))

        calibrator = BandCalibrator()
        tuned: dict[str, OperatingProfile] = {}
        fine_bands: dict[str, ThresholdBand] = {}
        for p_name, prof in profiles.items():
            band = calibrator.calibrate_band(coarse_oof, coarse_gold, prof, source_prefix=prefix)
            tuned[p_name] = replace(prof, default_band=band)
            if fine_rows:
                fine_bands[p_name] = calibrator.calibrate_band(
                    fine_rows, fine_gold, prof, source_prefix=prefix + ":fine"
                )
            else:
                fine_bands[p_name] = prof.default_band
        return tuned, fine_bands

    # -- prediction --------------------------------------------------------
    def _judge_enabled(self, allow_judge: bool) -> bool:
        return bool(allow_judge) and self.config.judge.mode != "off" and self.judge is not None

    def predict(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
        ledger: Any = None,
    ) -> list[CascadePrediction]:
        self._refresh()
        if self.model is None or self.model.coarse_head is None:
            raise RuntimeError(f"cascade {self.config.name!r} must be fitted before predict")
        requested = tuple(profiles) if profiles else (self.config.default_profile,)
        for p_name in requested:
            if p_name not in self.profiles:
                raise KeyError(f"unknown profile {p_name!r}")
        if not items:
            return []
        adapted = self.feature_adapter.adapt_items(items)
        vectors = self.encoder_cache.encode_items(self.encoder_key, adapted)
        model = self.model
        coarse_rows = model.coarse_scores(vectors)

        # local decisions per item and profile, before any judge call.
        local: list[dict[str, _StageResult]] = []
        for idx, vector in enumerate(vectors):
            per: dict[str, _StageResult] = {}
            for p_name in requested:
                per[p_name] = self._decide_local(model, vector, coarse_rows[idx], p_name)
            local.append(per)

        verdicts: dict[int, JudgeVerdict] = {}
        if self._judge_enabled(allow_judge):
            requests: list[JudgeRequest] = []
            owners: list[int] = []
            for idx, item in enumerate(items):
                gray_profiles = tuple(p for p in requested if local[idx][p].gray_stage)
                if not gray_profiles:
                    continue
                first = local[idx][gray_profiles[0]]
                candidates: list[str] = []
                for p in gray_profiles:
                    for lbl in local[idx][p].candidates:
                        if lbl not in candidates:
                            candidates.append(lbl)
                requests.append(
                    JudgeRequest(
                        classifier=self.config.name,
                        item_id=item.id,
                        text=item.text,
                        candidate_labels=tuple(candidates),
                        scores=dict(coarse_rows[idx]),
                        profiles=gray_profiles,
                        metadata={
                            "task": "cascade",
                            "cascade_stage": first.gray_stage,
                            "coarse_context": list(first.coarse_context),
                            "delimiter": self.delimiter,
                        },
                    )
                )
                owners.append(idx)
            if requests:
                try:
                    got = self.judge.judge(requests)
                except Exception:
                    got = []
                by_id = {v.item_id: v for v in got or ()}
                for req, idx in zip(requests, owners):
                    if req.item_id in by_id:
                        verdicts[idx] = by_id[req.item_id]

        out: list[CascadePrediction] = []
        for idx, item in enumerate(items):
            by_profile: dict[str, ProfileDecision] = {}
            scores = {f"coarse{self.delimiter}{k}": float(v) for k, v in coarse_rows[idx].items()}
            for p_name in requested:
                res = local[idx][p_name]
                by_profile[p_name] = self._finalize(res, p_name, verdicts.get(idx))
                scores.update(res.fine_scores)
            out.append(
                CascadePrediction(
                    classifier=self.config.name,
                    item_id=item.id,
                    scores=scores,
                    by_profile=by_profile,
                    artifact_version=self.artifact_version,
                )
            )
        return out

    def _decide_local(
        self,
        model: CascadeModel,
        vector: Sequence[float],
        coarse_scores: dict[str, float],
        p_name: str,
    ) -> "_StageResult":
        prof = self.profiles[p_name]
        band = prof.default_band
        fine_band = self.fine_bands.get(p_name, band)
        delim = self.delimiter
        ranked = sorted(coarse_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        top_label, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top - second
        top2 = tuple(lbl for lbl, _ in ranked[:2])
        margin_min = STAGE1_MARGIN.get(prof.preset, 0.10)
        res = _StageResult(preset=prof.preset)

        if top < band.low:
            # confident that no coarse bucket applies.
            for lbl, _ in ranked:
                res.decisions[f"coarse{delim}{lbl}"] = "reject"
            return res

        stage1_gray = top <= band.high or (len(ranked) > 1 and margin < margin_min)
        if stage1_gray:
            res.gray_stage = "coarse"
            res.coarse_context = top2
            for lbl in top2:
                res.decisions[f"coarse{delim}{lbl}"] = "gray"
                res.gray.append(f"coarse{delim}{lbl}")
            for coarse in top2:
                fs = model.fine_scores(coarse, vector)
                for fine, score in fs.items():
                    full = join_label(coarse, fine, delim)
                    res.fine_scores[full] = float(score)
                    res.candidates.append(full)
                    res.decisions[full] = "gray"
                    res.gray.append(full)
                if not fs:
                    res.candidates.append(coarse)
            use_top2 = getattr(self.config, "cascade_top2_fallback", None)
            if use_top2 is None:
                use_top2 = prof.preset == "recall"
            res.top2_available = bool(use_top2)
            if use_top2:
                for coarse in top2:
                    self._fine_local(model, vector, coarse, fine_band, prof, res, accept_gray=True)
            return res

        # stage 1 confident: resolve the single top coarse bucket.
        chosen = [top_label]
        res.coarse_context = tuple(chosen)
        for coarse in chosen:
            res.decisions[f"coarse{delim}{coarse}"] = "accept"
            fs = model.fine_scores(coarse, vector)
            if not fs:
                res.accepted.append(coarse)
                res.decisions[coarse] = "accept"
                continue
            for fine, score in fs.items():
                full = join_label(coarse, fine, delim)
                res.fine_scores[full] = float(score)
                decision = fine_band.classify_score(float(score))
                res.decisions[full] = decision
                if decision == "accept":
                    res.accepted.append(full)
                elif decision == "gray":
                    res.gray.append(full)
                    res.candidates.append(full)
            if res.gray and not res.gray_stage:
                res.gray_stage = "fine"
        return res

    def _fine_local(
        self,
        model: CascadeModel,
        vector: Sequence[float],
        coarse: str,
        fine_band: ThresholdBand,
        prof: OperatingProfile,
        res: "_StageResult",
        *,
        accept_gray: bool,
    ) -> None:
        fs = model.fine_scores(coarse, vector)
        delim = self.delimiter
        if not fs:
            if coarse not in res.fallback_accepted:
                res.fallback_accepted.append(coarse)
            return
        for fine, score in fs.items():
            full = join_label(coarse, fine, delim)
            decision = fine_band.classify_score(float(score))
            if decision == "accept" or (decision == "gray" and accept_gray):
                if full not in res.fallback_accepted:
                    res.fallback_accepted.append(full)

    def _finalize(
        self, res: "_StageResult", p_name: str, verdict: JudgeVerdict | None
    ) -> CascadeProfileDecision:
        prof = self.profiles[p_name]
        decisions = dict(res.decisions)
        accepted = list(res.accepted)
        escalated = bool(res.gray_stage)
        top2_applied = False
        judged = False
        if res.gray_stage:
            if verdict is not None:
                judged = True
                allowed = set(res.candidates) | set(res.coarse_context)
                for lbl in verdict.accepted_labels:
                    if lbl in allowed or res.gray_stage == "coarse":
                        if lbl not in accepted and lbl in set(self.config.labels):
                            accepted.append(lbl)
                        decisions[lbl] = "accept"
            else:
                if res.gray_stage == "coarse" and res.top2_available:
                    accepted = list(res.fallback_accepted)
                    top2_applied = True
                    for lbl in accepted:
                        decisions[lbl] = "accept"
                else:
                    fallback = prof.gray_fallback
                    for lbl in res.gray:
                        decisions[lbl] = fallback
                        if fallback == "accept" and lbl in self.config.labels and lbl not in accepted:
                            accepted.append(lbl)
                    if res.gray_stage == "coarse" and fallback == "accept":
                        # recall fallback at stage 1: accept the top bucket path.
                        for lbl in res.candidates:
                            if lbl not in accepted:
                                accepted.append(lbl)
                            decisions[lbl] = "accept"
        return CascadeProfileDecision(
            profile=p_name,
            preset=prof.preset,
            accepted_labels=tuple(sorted(accepted)),
            decisions=decisions,
            gray_labels=tuple(res.gray),
            escalated=escalated,
            verdict=verdict if judged else None,
            gray_stage=res.gray_stage,
            coarse_context=tuple(res.coarse_context),
            top2_fallback_applied=top2_applied,
        )

    def evaluate(
        self,
        items: Sequence[Item],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None = None,
    ) -> dict[str, CascadeEvalMetrics]:
        req = tuple(profiles) if profiles is not None else tuple(self.config.active_profiles)
        preds = self.predict(items, profiles=req, allow_judge=False)
        delim = self.delimiter
        out: dict[str, CascadeEvalMetrics] = {}
        for p_name in req:
            tp = fp = fn = 0
            coarse_ok = 0
            fine_ok = 0
            gray_items = 0
            per: dict[str, list[int]] = {lbl: [0, 0, 0] for lbl in self.config.labels}
            for pred, gold in zip(preds, gold_labels):
                dec = pred.for_profile(p_name)
                got = set(dec.accepted_labels)
                want = {str(g) for g in gold}
                if dec.gray_labels:
                    gray_items += 1
                for lbl in got & want:
                    tp += 1
                    per[lbl][0] += 1
                for lbl in got - want:
                    fp += 1
                    if lbl in per:
                        per[lbl][1] += 1
                for lbl in want - got:
                    fn += 1
                    per[lbl][2] += 1
                if got == want:
                    fine_ok += 1
                if {split_label(x, delim)[0] for x in got} == {split_label(x, delim)[0] for x in want}:
                    coarse_ok += 1
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            micro = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            f1s = []
            zero = 0
            per_label: dict[str, dict[str, float]] = {}
            for lbl, (a, b, c) in per.items():
                p = a / (a + b) if a + b else 0.0
                r = a / (a + c) if a + c else 0.0
                f = 2 * p * r / (p + r) if p + r else 0.0
                if f == 0.0:
                    zero += 1
                f1s.append(f)
                per_label[lbl] = {"precision": p, "recall": r, "f1": f}
            n = len(preds) or 1
            out[p_name] = CascadeEvalMetrics(
                classifier=self.config.name,
                profile=p_name,
                precision=precision,
                recall=recall,
                micro_f1=micro,
                macro_f1=sum(f1s) / len(f1s) if f1s else 0.0,
                zero_f1_count=zero,
                per_label=per_label,
                escalation_rate=gray_items / n,
                resolved_locally_pct=100.0 * (len(preds) - gray_items) / n,
                coarse_accuracy=coarse_ok / n,
                fine_accuracy=fine_ok / n,
            )
        return out


@dataclass
class _StageResult:
    preset: str = "balanced"
    decisions: dict[str, str] = field(default_factory=dict)
    accepted: list[str] = field(default_factory=list)
    gray: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    coarse_context: tuple[str, ...] = ()
    gray_stage: str = ""
    fine_scores: dict[str, float] = field(default_factory=dict)
    fallback_accepted: list[str] = field(default_factory=list)
    top2_available: bool = False


def _profiles_payload(
    profiles: dict[str, OperatingProfile],
    fine_bands: dict[str, ThresholdBand],
    delimiter: str,
) -> dict[str, Any]:
    return {
        "task": "cascade",
        "delimiter": delimiter,
        "profiles": {
            name: {
                "name": p.name,
                "preset": p.preset,
                "default_band": _band_dict(p.default_band),
                "class_bands": {k: _band_dict(v) for k, v in p.class_bands.items()},
                "gray_fallback": p.gray_fallback,
                "preferred_error": p.preferred_error,
                "rationale": p.rationale,
            }
            for name, p in profiles.items()
        },
        "fine_bands": {k: _band_dict(v) for k, v in fine_bands.items()},
    }


def _profiles_from_payload(
    raw: dict[str, Any], fallback: dict[str, OperatingProfile]
) -> tuple[dict[str, OperatingProfile], dict[str, ThresholdBand]]:
    if raw.get("task") != "cascade":
        raise ValueError("artifact is not a cascade artifact")
    profiles: dict[str, OperatingProfile] = {}
    for name, p in raw.get("profiles", {}).items():
        profiles[name] = OperatingProfile(
            name=str(p.get("name", name)),
            preset=p.get("preset", "balanced"),
            default_band=_band_from(p["default_band"]),
            class_bands={k: _band_from(v) for k, v in p.get("class_bands", {}).items()},
            gray_fallback=p.get("gray_fallback", "undecided"),
            preferred_error=p.get("preferred_error", "equal"),
            rationale=str(p.get("rationale", "")),
        )
    if not profiles:
        profiles = dict(fallback)
    fine = {k: _band_from(v) for k, v in raw.get("fine_bands", {}).items()}
    for name, p in profiles.items():
        fine.setdefault(name, p.default_band)
    return profiles, fine


class CascadeJudgeContract(JudgeContract):
    """cascade judge contract: stage 1 asks for the full path, stage 2 only the fine label."""

    def build_prompt(self, request: JudgeRequest) -> str:
        stage = str(request.metadata.get("cascade_stage", "coarse"))
        context = list(request.metadata.get("coarse_context", []))
        if stage == "fine":
            ask = (
                "the coarse bucket is resolved; choose the fine label(s) within it. "
            )
        else:
            ask = "the coarse bucket is uncertain; choose the full hierarchical label(s). "
        return (
            ask
            + "return JSON with accepted_labels.\n"
            + f"classifier: {request.classifier}\n"
            + f"coarse context: {context}\n"
            + f"candidates: {list(request.candidate_labels)}\n"
            + f"text: {request.text}"
        )

    def parse_verdict(self, verdict: JudgeVerdict) -> tuple[str, ...]:
        return tuple(verdict.accepted_labels)

    def merge_verdict(
        self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]
    ) -> tuple[str, ...]:
        gray_set = set(gray)
        kept = set(local) - gray_set
        return tuple(sorted(kept | set(verdict.accepted_labels)))


class CascadeEvaluator:
    """held-out evaluator reporting coarse accuracy and fine accuracy/f1."""

    metrics = CascadeEvalMetrics


class CascadeTask(TaskStrategy):
    """registered strategy for task = "cascade" (hierarchical coarse-to-fine)."""

    name = "cascade"
    aliases: tuple[str, ...] = ("hierarchical",)

    def validate_config(self, spec: Any) -> None:
        spec._validate_classifier()
        delim = getattr(spec, "cascade_delimiter", None)
        if delim is not None and (not isinstance(delim, str) or delim == ""):
            raise ValueError(f"cascade {spec.name!r} cascade_delimiter must be a non-empty string")
        resolved = resolve_delimiter(spec.labels, delim)
        coarse = {split_label(lbl, resolved)[0] for lbl in spec.labels}
        if not coarse:
            raise ValueError(f"cascade {spec.name!r} must declare at least one label")

    @property
    def trainer(self) -> Any:
        return CascadeModel

    @property
    def uncertainty(self) -> Any:
        return BandCalibrator

    @property
    def judge_contract(self) -> JudgeContract:
        return CascadeJudgeContract()

    @property
    def evaluator(self) -> Any:
        return CascadeEvaluator

    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        store = parts.store
        model = None
        profiles = dict(spec.profiles)
        fine_bands = {name: prof.default_band for name, prof in profiles.items()}
        version = "unfitted"
        current = store.current_version()
        if current is not None:
            store.verify_version(current)
            v_dir = store.root / current
            model = CascadeModel.load(v_dir)
            raw = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
            profiles, fine_bands = _profiles_from_payload(raw, spec.profiles)
            version = current
        return CascadeHandle(
            catalog=catalog,
            config=spec,
            parts=parts,
            model=model,
            profiles=profiles,
            fine_bands=fine_bands,
            artifact_version=version,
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
        return handle.train(items, gold_labels, calibrate_bands=calibrate_bands)

    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        raise ValueError(f"{name!r} is a cascade task, not an estimator task")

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
        raise ValueError(f"{name!r} is a cascade task, not an estimator task")

    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        raise ValueError(f"{name!r} is a cascade task; the self-improvement loop is not supported")

    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        return {
            "task": "cascade",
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
                    "gray_stage": getattr(pdec, "gray_stage", ""),
                    "coarse_context": list(getattr(pdec, "coarse_context", ())),
                    "top2_fallback_applied": bool(getattr(pdec, "top2_fallback_applied", False)),
                }
                for pname, pdec in pred.by_profile.items()
            },
        }

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        by_profile = {
            name: CascadeProfileDecision(
                profile=name,
                preset=p["preset"],
                accepted_labels=tuple(p.get("accepted_labels", [])),
                decisions=dict(p.get("decisions", {})),
                gray_labels=tuple(p.get("gray_labels", [])),
                escalated=bool(p.get("escalated", False)),
                gray_stage=str(p.get("gray_stage", "")),
                coarse_context=tuple(p.get("coarse_context", [])),
                top2_fallback_applied=bool(p.get("top2_fallback_applied", False)),
            )
            for name, p in payload.get("by_profile", {}).items()
        }
        return CascadePrediction(
            classifier=str(payload["classifier"]),
            item_id=str(payload["item_id"]),
            scores={k: float(v) for k, v in payload.get("scores", {}).items()},
            by_profile=by_profile,
            artifact_version=str(payload.get("artifact_version", "unversioned")),
        )
