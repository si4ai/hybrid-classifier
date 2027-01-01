"""config-driven deterministic precheck evaluated before ML scoring."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any, Mapping, Sequence

from hybrid_classifier.models import Item, Prediction, ProfileDecision
from hybrid_classifier.precheck.ci_triage import check_ci_invariants
from hybrid_classifier.precheck.pr_gating import PRESET_LABELS as PR_LABELS
from hybrid_classifier.precheck.pr_gating import check_pr_invariants

PRESETS = ("ci_triage", "pr_gating", "hygiene")
RULE_KINDS = (
    "regex",
    "metadata_truthy",
    "metadata_equals",
    "max_chars",
    "min_nonempty_lines",
)
SUPPORTED_TASKS = ("classifier", "binary")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_TOKEN_RE = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z\-_]{30,}|xox[baprs]-[0-9A-Za-z\-]{10,}|glpat-[0-9A-Za-z\-_]{16,}|"
    r"sk-[A-Za-z0-9]{20,}|eyJ[A-Za-z0-9_\-]{15,}\.[A-Za-z0-9_\-]{15,}\.[A-Za-z0-9_\-]{10,})\b"
)
_HOME_PATH_RE = re.compile(
    r"(?:/workspace(?=/)|/cursor(?=/)|/home/[A-Za-z0-9._\-]+|/Users/[A-Za-z0-9._\-]+|/root(?=/)|C:\\Users\\[A-Za-z0-9._\-]+)"
)


class PrecheckError(ValueError):
    """precheck configuration or evaluation failed closed."""


@dataclass(frozen=True)
class PrecheckRule:
    id: str
    kind: str
    label: str | None = None
    pattern: str = ""
    field: str = "text"
    value: str = ""
    limit: int = 0
    ignore_case: bool = False


@dataclass(frozen=True)
class PrecheckConfig:
    enabled: bool = False
    preset: str = ""
    labels: tuple[tuple[str, str], ...] = ()
    rules: tuple[PrecheckRule, ...] = ()

    def label_map(self) -> dict[str, str]:
        return dict(self.labels)


@dataclass(frozen=True)
class PrecheckResult:
    decision: str
    label: str | None
    reason: str
    signature: str | None = None

    @property
    def caught(self) -> bool:
        return self.decision != "pass_to_hc"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "label": self.label,
            "reason": self.reason,
            "signature": self.signature,
            "caught": self.caught,
        }


def _compile(pattern: str, ignore_case: bool, rule_id: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern, re.I if ignore_case else 0)
    except re.error as exc:
        raise PrecheckError(
            f"precheck rule {rule_id!r} has an invalid regex: {exc}. "
            "Fix pattern, or remove the rule."
        ) from exc


def validate_precheck(cfg: PrecheckConfig, *, classifier: str, labels: Sequence[str], task: str) -> None:
    if not cfg.enabled and not cfg.preset and not cfg.rules:
        return
    if task not in SUPPORTED_TASKS:
        raise PrecheckError(
            f"classifier {classifier!r} precheck is supported for task "
            f"{' or '.join(SUPPORTED_TASKS)}, not {task!r}"
        )
    if cfg.preset and cfg.preset not in PRESETS:
        raise PrecheckError(
            f"classifier {classifier!r} unknown precheck.preset {cfg.preset!r}; "
            f"use one of: {', '.join(PRESETS)}"
        )
    known = set(labels)
    for decision, label in cfg.labels:
        if label not in known:
            raise PrecheckError(
                f"classifier {classifier!r} precheck label {label!r} for {decision!r} "
                f"is not one of labels: {', '.join(labels)}"
            )
    seen: set[str] = set()
    for rule in cfg.rules:
        if not rule.id:
            raise PrecheckError(f"classifier {classifier!r} precheck rule is missing id")
        if rule.id in seen:
            raise PrecheckError(f"classifier {classifier!r} duplicate precheck rule id {rule.id!r}")
        seen.add(rule.id)
        if rule.kind not in RULE_KINDS:
            raise PrecheckError(
                f"classifier {classifier!r} precheck rule {rule.id!r} unknown kind {rule.kind!r}; "
                f"use one of: {', '.join(RULE_KINDS)}"
            )
        if rule.kind == "regex":
            if not rule.pattern:
                raise PrecheckError(
                    f"classifier {classifier!r} precheck rule {rule.id!r} kind regex requires pattern"
                )
            _compile(rule.pattern, rule.ignore_case, rule.id)
        if rule.label is not None and rule.label not in known:
            raise PrecheckError(
                f"classifier {classifier!r} precheck rule {rule.id!r} label {rule.label!r} "
                f"is not one of labels: {', '.join(labels)}"
            )


def _field_text(item: Item, field: str) -> str:
    if field == "text" or field == "":
        return item.text or ""
    key = field[9:] if field.startswith("metadata.") else field
    value = item.metadata.get(key)
    if value is None:
        return ""
    return str(value)


def _match_rule(rule: PrecheckRule, item: Item) -> bool:
    if rule.kind == "regex":
        return _compile(rule.pattern, rule.ignore_case, rule.id).search(_field_text(item, rule.field)) is not None
    if rule.kind == "metadata_truthy":
        key = rule.field[9:] if rule.field.startswith("metadata.") else rule.field
        value = item.metadata.get(key)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes"}
        return bool(value)
    if rule.kind == "metadata_equals":
        key = rule.field[9:] if rule.field.startswith("metadata.") else rule.field
        value = item.metadata.get(key)
        return value is not None and str(value) == rule.value
    if rule.kind == "max_chars":
        return len((item.text or "").strip()) <= rule.limit
    if rule.kind == "min_nonempty_lines":
        nonempty = [ln for ln in (item.text or "").splitlines() if ln.strip()]
        return len(nonempty) < rule.limit
    raise PrecheckError(f"precheck rule {rule.id!r} unknown kind {rule.kind!r}")


def _hygiene(text: str) -> tuple[str, str | None, str]:
    if _TOKEN_RE.search(text):
        return "secret", None, "hard secret or token pattern"
    if _EMAIL_RE.search(text):
        return "email", None, "hard email pattern"
    if _HOME_PATH_RE.search(text):
        return "private_path", None, "hard private path pattern"
    return "pass_to_hc", None, "no hard secret, email, or path rule matched"


def run_precheck(cfg: PrecheckConfig, item: Item) -> PrecheckResult:
    """evaluate preset invariants, then custom rules. First match wins. Errors fail closed."""
    if not cfg.enabled:
        return PrecheckResult("pass_to_hc", None, "precheck disabled")
    labels = dict(cfg.labels)
    try:
        decision = "pass_to_hc"
        signature = None
        reason = "residual"
        preset_label = None
        if cfg.preset == "ci_triage":
            decision, signature, reason = check_ci_invariants(item.text)
        elif cfg.preset == "pr_gating":
            decision, signature, reason = check_pr_invariants(item.text, item.metadata)
            preset_label = PR_LABELS.get(decision)
        elif cfg.preset == "hygiene":
            decision, signature, reason = _hygiene(item.text or "")
        elif cfg.preset:
            raise PrecheckError(
                f"unknown precheck.preset {cfg.preset!r}; use one of: {', '.join(PRESETS)}"
            )
        if decision != "pass_to_hc":
            label = labels.get(decision, preset_label)
            return PrecheckResult(decision, label, reason, signature)
        for rule in cfg.rules:
            if _match_rule(rule, item):
                label = rule.label if rule.label is not None else labels.get(rule.id)
                return PrecheckResult(rule.id, label, f"matched rule {rule.id}", None)
    except PrecheckError:
        raise
    except Exception as exc:
        raise PrecheckError(
            f"precheck failed closed on item {item.id!r}: {exc}"
        ) from exc
    return PrecheckResult("pass_to_hc", None, "no exact invariant matched")


def _caught_prediction(
    item: Item,
    hit: PrecheckResult,
    *,
    classifier: str,
    labels: Sequence[str],
    profiles: Mapping[str, Any],
    requested: Sequence[str],
    artifact_version: str,
    template: Any | None,
    task: str = "classifier",
) -> Any:
    scores = {label: 0.0 for label in labels}
    if hit.label is not None and hit.label in scores:
        scores[hit.label] = 1.0
    by_profile: dict[str, ProfileDecision] = {}
    for name in requested:
        prof = profiles[name]
        decisions = {}
        for label in labels:
            decisions[label] = "accept" if hit.label is not None and label == hit.label else "reject"
        by_profile[name] = ProfileDecision(
            profile=name,
            preset=prof.preset,
            accepted_labels=(hit.label,) if hit.label is not None else (),
            decisions=decisions,
            gray_labels=(),
            escalated=False,
        )
    pred = Prediction(
        classifier=classifier,
        item_id=item.id,
        scores=scores,
        by_profile=by_profile,
        artifact_version=artifact_version,
        precheck=hit.to_dict(),
    )
    if task == "binary" or (template is not None and type(template).__name__ == "BinaryPrediction"):
        positive = str(getattr(template, "positive_label", "") or "")
        if template is not None and type(template).__name__ == "BinaryPrediction":
            positive = str(getattr(template, "positive_label", "") or "")
            return replace(
                template,
                classifier=classifier,
                item_id=item.id,
                scores=scores,
                by_profile=by_profile,
                artifact_version=artifact_version,
                escalations=(),
                positive_score=float(scores.get(positive, 0.0)),
                precheck=hit.to_dict(),
            )
        from hybrid_classifier.tasks.binary_task import BinaryPrediction

        positive = labels[-1] if labels else ""
        return BinaryPrediction(
            classifier=classifier,
            item_id=item.id,
            scores=scores,
            by_profile=by_profile,
            artifact_version=artifact_version,
            positive_label=positive,
            positive_score=float(scores.get(positive, 0.0)),
            precheck=hit.to_dict(),
        )
    if template is not None and type(template) is not Prediction:
        raise PrecheckError(
            f"precheck cannot attach a deterministic decision to {type(template).__name__}"
        )
    return pred


def apply_precheck(
    cfg: PrecheckConfig,
    items: Sequence[Item],
    *,
    classifier: str,
    labels: Sequence[str],
    profiles: Mapping[str, Any],
    requested: Sequence[str],
    artifact_version: str,
    score_residual,
    task: str = "classifier",
) -> list[Any]:
    """score only items the precheck passes through, and keep input order."""
    if not cfg.enabled or not items:
        return score_residual(items)
    hits = [run_precheck(cfg, item) for item in items]
    residual_idx = [i for i, hit in enumerate(hits) if not hit.caught]
    residual_items = [items[i] for i in residual_idx]
    scored = list(score_residual(residual_items)) if residual_items else []
    if len(scored) != len(residual_items):
        raise PrecheckError("precheck residual scoring returned a different item count")
    template = scored[0] if scored else None
    if template is None:
        # all items were decided by precheck; still need a version and profile set
        pass
    scored_by_idx = {idx: pred for idx, pred in zip(residual_idx, scored)}
    out: list[Any] = []
    for idx, item in enumerate(items):
        hit = hits[idx]
        if not hit.caught:
            pred = scored_by_idx[idx]
            if hasattr(pred, "precheck"):
                pred = replace(pred, precheck=hit.to_dict())
            out.append(pred)
            continue
        version = artifact_version
        if template is not None:
            version = getattr(template, "artifact_version", artifact_version)
        out.append(
            _caught_prediction(
                item,
                hit,
                classifier=classifier,
                labels=labels,
                profiles=profiles,
                requested=requested,
                artifact_version=version,
                template=template,
                task=task,
            )
        )
    return out


def summarize_precheck(predictions: Sequence[Any]) -> dict[str, Any] | None:
    rows = [getattr(pred, "precheck", None) for pred in predictions]
    if not any(row is not None for row in rows):
        return None
    by_decision: dict[str, int] = {}
    caught = 0
    passed = 0
    for row in rows:
        if not row:
            continue
        decision = str(row.get("decision", "pass_to_hc"))
        by_decision[decision] = by_decision.get(decision, 0) + 1
        if row.get("caught"):
            caught += 1
        else:
            passed += 1
    return {
        "n": len(predictions),
        "caught": caught,
        "pass_to_hc": passed,
        "by_decision": by_decision,
    }


def combined_precheck_metrics(
    predictions: Sequence[Any],
    gold_labels: Sequence[Sequence[str]],
    profiles: Sequence[str],
) -> dict[str, Any]:
    """exact-match accuracy of the combined precheck + hc decision, plus residual-only hc."""
    out: dict[str, Any] = {}
    for profile in profiles:
        combined_ok = 0
        residual_ok = 0
        residual_n = 0
        n = 0
        for pred, gold in zip(predictions, gold_labels):
            n += 1
            by_profile = getattr(pred, "by_profile", {}) or {}
            decision = by_profile.get(profile)
            accepted = set(getattr(decision, "accepted_labels", ()) or ())
            truth = set(gold)
            match = accepted == truth
            if match:
                combined_ok += 1
            row = getattr(pred, "precheck", None) or {}
            if not row.get("caught"):
                residual_n += 1
                if match:
                    residual_ok += 1
        out[profile] = {
            "combined_exact_match": round(combined_ok / n, 4) if n else 0.0,
            "combined_correct": combined_ok,
            "n": n,
            "residual_exact_match": round(residual_ok / residual_n, 4) if residual_n else 0.0,
            "residual_correct": residual_ok,
            "residual_n": residual_n,
        }
    return out
