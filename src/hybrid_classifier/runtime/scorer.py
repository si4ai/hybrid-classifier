"""single-pass multi-profile scorer with protocol A budget ledger and honest savings."""

from __future__ import annotations

from typing import Mapping, Sequence
import uuid

from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.features.adapter import FeatureAdapter
from hybrid_classifier.judge.ledger import (
    AlreadyDispatched,
    AlreadyTerminal,
    BudgetDenied,
    BudgetLedger,
    LeaseLost,
    compute_call_id,
    estimate_prompt_tokens,
)
from hybrid_classifier.judges.base import ManagedJudgeBase, PostSendError, PreSendError
from hybrid_classifier.models import (
    DecisionKind,
    EscalationMode,
    EscalationRecord,
    EscalationStatus,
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
    """scores items once and evaluates N operating profiles concurrently without re-embedding."""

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
        ledger: BudgetLedger | None = None,
        feature_adapter: FeatureAdapter | None = None,
        escalation_mode: EscalationMode = "off",
        calibrator: ProbabilityCalibrator | None = None,
        artifact_version: str = "unversioned",
        max_tokens: int | None = None,
        max_retries: int = 0,
        run_id: str | None = None,
        judge_all_labels: bool = False,
        all_labels: Sequence[str] | None = None,
    ) -> None:
        self.classifier = classifier
        self.encoder_key = encoder_key
        self.encoder_cache = encoder_cache
        self.head = head
        self.profiles = dict(profiles)
        self.default_profile = default_profile
        self.judge = judge
        self.budget = budget or JudgeBudget()
        self.ledger = ledger
        self.feature_adapter = feature_adapter
        self.escalation_mode = escalation_mode
        self.calibrator = calibrator
        self.artifact_version = artifact_version
        self.max_tokens = max_tokens
        self.max_retries = max(0, int(max_retries))
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.judge_all_labels = bool(judge_all_labels)
        self.all_labels: tuple[str, ...] = (
            tuple(all_labels)
            if all_labels is not None
            else tuple(getattr(head, "labels", ()))
        )

    def _dispatch_with_ledger(
        self,
        item_req: JudgeRequest,
        *,
        run_id: str,
    ) -> tuple[bool, JudgeVerdict | None, EscalationStatus]:
        assert self.ledger is not None
        assert isinstance(self.judge, ManagedJudgeBase)
        prompt_text = (
            self.judge.build_prompt(item_req)
            if hasattr(self.judge, "build_prompt")
            else item_req.text
        )
        call_id = compute_call_id(self.classifier, run_id, item_req.item_id, prompt_text)
        worst_case = estimate_prompt_tokens(prompt_text) + (self.max_tokens or 0)

        for attempt in range(1, self.max_retries + 2):
            res = self.ledger.reserve(call_id, attempt, worst_case)
            if isinstance(res, BudgetDenied):
                return False, None, "unescalated:budget"
            if isinstance(res, (AlreadyDispatched, AlreadyTerminal)):
                continue

            with self.budget.semaphore:
                claimed = self.ledger.mark_dispatched(res.reservation_id)
                if isinstance(claimed, (AlreadyDispatched, LeaseLost)):
                    continue
                try:
                    disp = self.judge.send(item_req, lease=claimed, ledger=self.ledger)
                except PreSendError as exc:
                    self.ledger.settle_error(call_id, attempt, exc.outcome)
                    if attempt <= self.max_retries:
                        continue
                    return True, None, "unescalated:error"
                except PostSendError as exc:
                    self.ledger.settle_error(
                        call_id,
                        attempt,
                        exc.outcome,
                        actual_tokens=exc.actual_tokens,
                    )
                    if exc.outcome in {"http_5xx", "timeout_post_send"} and attempt <= self.max_retries:
                        continue
                    return True, None, "unescalated:error"
                else:
                    self.ledger.settle_success(
                        call_id,
                        attempt,
                        disp.actual_tokens if disp.tokens_known else None,
                    )
                    if disp.verdicts:
                        return True, disp.verdicts[0], "judged"
                    return True, None, "unescalated:no_verdict"

        return False, None, "unescalated:error"

    def score_items(
        self,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
    ) -> list[Prediction]:
        if not items:
            return []
        requested = tuple(profiles) if profiles is not None else (self.default_profile,)
        for p_name in requested:
            if p_name not in self.profiles:
                raise KeyError(f"Unknown profile {p_name!r} for classifier {self.classifier!r}")

        adapted_items = (
            self.feature_adapter.adapt_items(items)
            if self.feature_adapter is not None
            else list(items)
        )
        vectors = self.encoder_cache.encode_items(self.encoder_key, adapted_items)
        raw_scores = self.head.predict_scores(vectors)
        return self.score_from_scores(
            items,
            raw_scores,
            adapted_items=adapted_items,
            profiles=requested,
            allow_judge=allow_judge,
            judge_all_labels=judge_all_labels,
        )

    def _escalation_profile(self, requested: Sequence[str]) -> str | None:
        """profile whose gray zone decides Judge escalation, or None for the legacy union.

        A single requested profile is the active operating profile. When several
        profiles are requested, the classifier's default_profile is the active
        operating profile if it is among them. Otherwise no single operating
        profile is identifiable and escalation falls back to the union of the
        requested profiles.
        """

        if len(requested) == 1:
            return requested[0]
        if self.default_profile in requested:
            return self.default_profile
        return None

    def score_from_scores(
        self,
        items: Sequence[Item],
        raw_scores: Sequence[dict[str, float]],
        *,
        adapted_items: Sequence[Item] | None = None,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
        judge_all_labels: bool | None = None,
    ) -> list[Prediction]:
        if not items:
            return []
        requested = tuple(profiles) if profiles is not None else (self.default_profile,)
        for p_name in requested:
            if p_name not in self.profiles:
                raise KeyError(f"Unknown profile {p_name!r} for classifier {self.classifier!r}")
        adapted_items = list(adapted_items) if adapted_items is not None else list(items)
        score_rows = (
            self.calibrator.transform(raw_scores) if self.calibrator is not None else list(raw_scores)
        )

        # First pass: local threshold bands across all requested profiles.
        local_decisions: list[dict[str, dict[str, DecisionKind]]] = []
        gray_union_by_idx: dict[int, tuple[tuple[str, ...], tuple[str, ...]]] = {}

        for idx, row_scores in enumerate(score_rows):
            per_profile_dec: dict[str, dict[str, DecisionKind]] = {}
            escalating_profiles: list[str] = []
            gray_labels_union: list[str] = []
            seen_gray: set[str] = set()

            item_meta = items[idx].metadata
            for p_name in requested:
                prof = self.profiles[p_name]
                src_val: str | None = None
                if prof.source_field:
                    raw_src = item_meta.get(prof.source_field)
                    if raw_src is not None and str(raw_src) != "":
                        src_val = str(raw_src)
                dec_map: dict[str, DecisionKind] = {}
                prof_has_gray = False
                for label, prob in row_scores.items():
                    decision = prof.classify_score_for(label, prob, source=src_val)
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
            # escalate only when the active operating profile is gray. Requesting
            # several profiles for reporting must not let an inactive profile's
            # gray zone (for example a precision profile that is gray on every
            # item) force a Judge call for an item the operating profile resolved.
            gate_profile = self._escalation_profile(requested)
            if gate_profile is not None:
                gate_dec = per_profile_dec[gate_profile]
                gate_gray = tuple(lbl for lbl, d in gate_dec.items() if d == "gray")
                if gate_gray:
                    gray_union_by_idx[idx] = ((gate_profile,), gate_gray)
            elif gray_labels_union:
                gray_union_by_idx[idx] = (tuple(escalating_profiles), tuple(gray_labels_union))

        # Second pass: deduplicated Judge escalation across profiles.
        verdicts_by_item_id: dict[str, JudgeVerdict] = {}
        judge_called_indices: set[int] = set()
        escalation_status_by_idx: dict[int, EscalationStatus] = {}
        judge_enabled = allow_judge and self.escalation_mode != "off" and self.judge is not None
        effective_judge_all = (
            self.judge_all_labels if judge_all_labels is None else bool(judge_all_labels)
        )

        if judge_enabled and gray_union_by_idx:
            if isinstance(self.judge, ManagedJudgeBase) and self.ledger is not None:
                budget_exhausted = False
                for idx, (esc_profiles, gray_labels) in gray_union_by_idx.items():
                    if budget_exhausted:
                        escalation_status_by_idx[idx] = "unescalated:budget"
                        continue
                    item = adapted_items[idx]
                    cand_labels = (
                        (self.all_labels or tuple(score_rows[idx].keys()))
                        if effective_judge_all
                        else gray_labels
                    )
                    jreq = JudgeRequest(
                        classifier=self.classifier,
                        item_id=item.id,
                        text=item.text,
                        candidate_labels=cand_labels,
                        scores=dict(score_rows[idx]),
                        profiles=esc_profiles,
                        metadata=dict(item.metadata),
                    )
                    called, verdict, status = self._dispatch_with_ledger(
                        jreq, run_id=self.run_id
                    )
                    escalation_status_by_idx[idx] = status
                    if called:
                        judge_called_indices.add(idx)
                    if verdict is not None:
                        verdicts_by_item_id[verdict.item_id] = verdict
                    if status == "unescalated:budget":
                        budget_exhausted = True
            else:
                judge_requests: list[JudgeRequest] = []
                request_indices: list[int] = []
                budget_exhausted = False
                for idx, (esc_profiles, gray_labels) in gray_union_by_idx.items():
                    if budget_exhausted or not self.budget.try_consume(1):
                        budget_exhausted = True
                        escalation_status_by_idx[idx] = "unescalated:budget"
                        continue
                    item = adapted_items[idx]
                    cand_labels = (
                        (self.all_labels or tuple(score_rows[idx].keys()))
                        if effective_judge_all
                        else gray_labels
                    )
                    judge_requests.append(
                        JudgeRequest(
                            classifier=self.classifier,
                            item_id=item.id,
                            text=item.text,
                            candidate_labels=cand_labels,
                            scores=dict(score_rows[idx]),
                            profiles=esc_profiles,
                            metadata=dict(item.metadata),
                        )
                    )
                    request_indices.append(idx)
                if judge_requests and self.judge is not None:
                    with self.budget.semaphore:
                        verdicts = self.judge.judge(judge_requests)
                    for idx in request_indices:
                        judge_called_indices.add(idx)
                    for verdict in verdicts:
                        verdicts_by_item_id[verdict.item_id] = verdict
                    for idx in request_indices:
                        if items[idx].id in verdicts_by_item_id:
                            escalation_status_by_idx[idx] = "judged"
                        else:
                            escalation_status_by_idx[idx] = "unescalated:no_verdict"
        else:
            for idx in gray_union_by_idx:
                escalation_status_by_idx[idx] = "unescalated:judge_off"

        # Third pass: assemble per-profile decisions and audit records.
        predictions: list[Prediction] = []
        for idx, item in enumerate(items):
            row_scores = score_rows[idx]
            verdict = verdicts_by_item_id.get(item.id)
            by_profile: dict[str, ProfileDecision] = {}
            any_fallback = False

            for p_name in requested:
                prof = self.profiles[p_name]
                dec_map = dict(local_decisions[idx][p_name])
                prof_gray = tuple(lbl for lbl, d in dec_map.items() if d == "gray")

                if prof_gray:
                    if verdict is not None:
                        accepted_set = set(verdict.accepted_labels)
                        rejected_set = set(verdict.rejected_labels)
                        target_labels = (
                            tuple(dec_map.keys()) if effective_judge_all else prof_gray
                        )
                        for lbl in target_labels:
                            if lbl in accepted_set:
                                dec_map[lbl] = "accept"
                            elif lbl in rejected_set:
                                dec_map[lbl] = "reject"
                            elif lbl in prof_gray:
                                dec_map[lbl] = prof.gray_fallback
                                any_fallback = True
                    else:
                        for lbl in prof_gray:
                            dec_map[lbl] = prof.gray_fallback
                            any_fallback = True

                accepted_labels = tuple(lbl for lbl, d in dec_map.items() if d == "accept")
                by_profile[p_name] = ProfileDecision(
                    profile=p_name,
                    preset=prof.preset,
                    accepted_labels=accepted_labels,
                    decisions=dec_map,
                    gray_labels=prof_gray,
                    escalated=bool(prof_gray),
                    verdict=verdict if prof_gray else None,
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
                        judge_called=idx in judge_called_indices,
                        verdict=verdict,
                        fallback_applied=any_fallback,
                        escalation_status=escalation_status_by_idx.get(
                            idx, "unescalated:no_verdict"
                        ),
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
        # shadow-only hc_judge_router observation (on by default; HC_META_SHADOW_LOG=off opts out);
        # read-only, never raises, and never changes the returned predictions.
        try:
            from hybrid_classifier.meta.shadow import observe_judge_routing, shadow_enabled

            if shadow_enabled():
                observe_judge_routing(self.classifier, items, predictions)
        except Exception:
            pass
        return predictions


def compute_eval_metrics(
    *,
    classifier: str,
    profile: str,
    labels: Sequence[str],
    predictions: Sequence[Prediction],
    gold_labels: Sequence[Sequence[str]],
) -> EvalMetrics:
    """compute precision, recall, F1, and honest local-resolution / budget-unescalated figures."""

    if len(predictions) != len(gold_labels):
        raise ValueError("predictions and gold_labels must have equal length")

    per_label: dict[str, dict[str, float]] = {}
    tp_total = 0
    fp_total = 0
    fn_total = 0

    escalated_items = 0
    judge_calls = 0
    budget_unescalated = 0
    resolved_locally = 0

    for pred in predictions:
        p_dec = pred.for_profile(profile)
        is_budget_denied = any(
            e.escalation_status == "unescalated:budget" for e in pred.escalations
        )
        if is_budget_denied:
            budget_unescalated += 1
        if p_dec.escalated:
            escalated_items += 1
        elif not is_budget_denied:
            resolved_locally += 1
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
    total = len(predictions)
    esc_rate = (escalated_items / total) if total else 0.0
    budget_rate = (budget_unescalated / total) if total else 0.0
    resolved_locally_pct = (100.0 * resolved_locally / total) if total else 0.0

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
        budget_unescalated_count=budget_unescalated,
        budget_unescalated_rate=round(budget_rate, 4),
        resolved_locally_pct=round(resolved_locally_pct, 2),
    )
