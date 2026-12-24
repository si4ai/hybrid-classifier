"""Single-pass multi-profile scorer with deduplicated Judge escalation."""

from __future__ import annotations

from typing import Mapping, Sequence

from hybrid_classifier.calibration.temperature import TemperatureCalibrator
from hybrid_classifier.models import (
    DecisionKind,
    EscalationMode,
    EscalationRecord,
    EvalMetrics,
    Item,
    JudgeRequest,
    JudgeVerdict,
    OperatingProfile,
    Prediction,
    ProfileDecision,
)
from hybrid_classifier.protocols import HeadStrategy, JudgeAdapter
from hybrid_classifier.runtime.budget import JudgeBudget
from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderKey


class SinglePassScorer:
    """Scores items once and evaluates N operating profiles concurrently without re-embedding."""

    def __init__(
        self,
        *,
        classifier: str,
        encoder_key: EncoderKey,
        encoder_cache: EncoderCache,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        default_profile: str,
        judge: JudgeAdapter | None = None,
        budget: JudgeBudget | None = None,
        escalation_mode: EscalationMode = "off",
        calibrator: TemperatureCalibrator | None = None,
        artifact_version: str = "unversioned",
    ) -> None:
        self.classifier = classifier
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.head = head
        self.profiles = dict(profiles)
        self.default_profile = default_profile
        self.judge = judge
        self.budget = budget or JudgeBudget()
        self.escalation_mode = escalation_mode
        self.calibrator = calibrator
        self.artifact_version = artifact_version

    def score_items(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[Prediction]:
        if not items:
            return []
        requested = tuple(profiles) if profiles is not None else (self.default_profile,)
        for p_name in requested:
            if p_name not in self.profiles:
                raise KeyError(f"Unknown profile {p_name!r} for classifier {self.classifier!r}")

        vectors = self.encoder_cache.encode_items(self.encoder_key, items)
        raw_scores = self.head.predict_scores(vectors)
        score_rows = (
            self.calibrator.transform(raw_scores) if self.calibrator is not None else raw_scores
        )

        # First pass: local threshold bands across all requested profiles.
        local_decisions: list[dict[str, dict[str, DecisionKind]]] = []
        gray_union_by_idx: dict[int, tuple[tuple[str, ...], tuple[str, ...]]] = {}

        for idx, row_scores in enumerate(score_rows):
            per_profile_dec: dict[str, dict[str, DecisionKind]] = {}
            escalating_profiles: list[str] = []
            gray_labels_union: list[str] = []
            seen_gray: set[str] = set()

            for p_name in requested:
                prof = self.profiles[p_name]
                dec_map: dict[str, DecisionKind] = {}
                prof_has_gray = False
                for label, prob in row_scores.items():
                    decision = prof.band_for(label).classify_score(prob)
                    dec_map[label] = decision
                    if decision == "gray":
                        prof_has_gray = True
                        if label not in seen_gray:
                            seen_gray.add(label)
                            gray_labels_union.append(label)
                per_profile_dec[p_name] = dec_map
                if prof_has_gray:
                    escalating_profiles.append(p_name)

            local_decisions.append(per_profile_dec)
            if gray_labels_union:
                gray_union_by_idx[idx] = (tuple(escalating_profiles), tuple(gray_labels_union))

        # Deduplicated Judge escalation: at most ONE JudgeRequest per item even if N profiles escalated it.
        verdicts_by_item: dict[str, JudgeVerdict] = {}
        judge_called_ids: set[str] = set()
        if (
            allow_judge
            and self.judge is not None
            and self.escalation_mode != "off"
            and gray_union_by_idx
        ):
            judge_requests: list[JudgeRequest] = []
            for idx, (esc_profiles, gray_labels) in gray_union_by_idx.items():
                if not self.budget.try_consume(1):
                    break
                item = items[idx]
                judge_called_ids.add(item.id)
                judge_requests.append(
                    JudgeRequest(
                        classifier=self.classifier,
                        item_id=item.id,
                        text=item.text,
                        candidate_labels=gray_labels,
                        scores=dict(score_rows[idx]),
                        profiles=esc_profiles,
                        metadata=dict(item.metadata),
                    )
                )
            if judge_requests:
                with self.budget.semaphore:
                    returned = self.judge.judge(judge_requests)
                for verdict in returned:
                    verdicts_by_item[verdict.item_id] = verdict

        # Second pass: finalize per-profile decisions using shared verdict or profile fallback.
        predictions: list[Prediction] = []
        for idx, item in enumerate(items):
            row_scores = score_rows[idx]
            verdict = verdicts_by_item.get(item.id)
            by_profile: dict[str, ProfileDecision] = {}

            for p_name in requested:
                prof = self.profiles[p_name]
                dec_map = dict(local_decisions[idx][p_name])
                gray_labels = tuple(lbl for lbl, d in dec_map.items() if d == "gray")
                escalated = bool(gray_labels)

                if gray_labels:
                    if verdict is not None:
                        v_acc = set(verdict.accepted_labels)
                        v_rej = set(verdict.rejected_labels)
                        for lbl in gray_labels:
                            if lbl in v_acc:
                                dec_map[lbl] = "accept"
                            elif lbl in v_rej:
                                dec_map[lbl] = "reject"
                            else:
                                dec_map[lbl] = prof.gray_fallback
                    else:
                        for lbl in gray_labels:
                            dec_map[lbl] = prof.gray_fallback

                accepted = tuple(lbl for lbl, d in dec_map.items() if d == "accept")
                by_profile[p_name] = ProfileDecision(
                    profile=p_name,
                    preset=prof.preset,
                    accepted_labels=accepted,
                    decisions=dec_map,
                    gray_labels=gray_labels,
                    escalated=escalated,
                    verdict=verdict if escalated else None,
                )

            escalations: tuple[EscalationRecord, ...] = ()
            if idx in gray_union_by_idx:
                esc_profiles, gray_labels = gray_union_by_idx[idx]
                escalations = (
                    EscalationRecord(
                        classifier=self.classifier,
                        item_id=item.id,
                        profiles=esc_profiles,
                        gray_labels=gray_labels,
                        scores=dict(row_scores),
                        judge_called=item.id in judge_called_ids,
                        verdict=verdict,
                        fallback_applied=verdict is None,
                    ),
                )

            predictions.append(
                Prediction(
                    classifier=self.classifier,
                    item_id=item.id,
                    scores=dict(row_scores),
                    by_profile=by_profile,
                    artifact_version=self.artifact_version,
                    escalations=escalations,
                )
            )
        return predictions


def compute_eval_metrics(
    *,
    classifier: str,
    profile: str,
    labels: Sequence[str],
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
) -> EvalMetrics:
    """Compute precision, recall, micro/macro F1, zero-F1 count, and escalation rate."""

    if len(predictions) != len(gold_labels):
        raise ValueError("predictions and gold_labels must have equal length")
    tp_total = fp_total = fn_total = 0
    per_label: dict[str, dict[str, float]] = {}
    escalated_items = 0
    judge_calls = 0

    for pred in predictions:
        pdec = pred.for_profile(profile)
        if pdec.escalated:
            escalated_items += 1
        if any(e.judge_called for e in pred.escalations):
            judge_calls += 1

    macro_sum = 0.0
    supported_count = 0
    zero_f1_count = 0

    for label in labels:
        tp = fp = fn = 0
        for pred, gold in zip(predictions, gold_labels):
            p_set = set(pred.for_profile(profile).accepted_labels)
            g_set = set(gold)
            in_p = label in p_set
            in_g = label in g_set
            if in_p and in_g:
                tp += 1
            elif in_p and not in_g:
                fp += 1
            elif not in_p and in_g:
                fn += 1
        tp_total += tp
        fp_total += fp
        fn_total += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_label[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": float(tp + fn),
        }
        if (tp + fn) > 0:
            supported_count += 1
            macro_sum += f1
            if f1 == 0.0:
                zero_f1_count += 1

    micro_prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    micro_rec = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    micro_f1 = (
        (2.0 * micro_prec * micro_rec / (micro_prec + micro_rec))
        if (micro_prec + micro_rec) > 0
        else 0.0
    )
    macro_f1 = (macro_sum / supported_count) if supported_count > 0 else 0.0
    esc_rate = (escalated_items / len(predictions)) if predictions else 0.0

    return EvalMetrics(
        classifier=classifier,
        profile=profile,
        precision=round(micro_prec, 4),
        recall=round(micro_rec, 4),
        micro_f1=round(micro_f1, 4),
        macro_f1=round(macro_f1, 4),
        zero_f1_count=zero_f1_count,
        per_label=per_label,
        escalation_rate=round(esc_rate, 4),
        judge_calls=judge_calls,
    )
