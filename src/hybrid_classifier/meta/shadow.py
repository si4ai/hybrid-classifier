"""shadow-mode scoring for the bundled hc meta-classifiers.

Rollout stage is shadow only: the status quo stays the decision maker.
- judge routing status quo: escalate to the Judge iff the operating profile marks the item gray.
- label triage status quo: flag a labeled row iff the served decision differs from its label.
- warm-start status quo: the search strategy's own trial order.

Shadow logging is on by default and fail-open. When HC_META_SHADOW_LOG is unset,
rows append to .hc/shadow/meta_shadow.jsonl. Set HC_META_SHADOW_LOG to another
JSONL path to redirect the log, or to off, 0, or false to disable it. Hooks are
read-only and never raise: a missing artifact, a missing feature, or an
unwritable log leaves live output and the exit code unchanged.

Precision-vs-recall tradeoff: hc_judge_router is recall-biased on likely_wrong
(catch confident out-of-distribution errors), so in shadow a false positive costs
one logged row while a false negative is a missed error. hc_label_noise_triage
favors recall on suspect labels for the same reason. Nothing here acts on those
preferences while the models stay in shadow.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping, Sequence

from hybrid_classifier.meta.artifacts import (
    BUNDLED_VERSION,
    META_CLASSIFIERS,
    BundledMetaModel,
    load_bundled_meta,
)

SHADOW_LOG_ENV = "HC_META_SHADOW_LOG"
ROUTER_FEATURE_KEY = "hc_judge_router_features"
TRIAGE_FEATURE_KEY = "hc_label_noise_triage_features"

SHADOW_FIELDS = (
    "classifier",
    "version",
    "mode",
    "hook",
    "item_id",
    "input_hash",
    "status_quo_decision",
    "classifier_pred",
    "confidence",
    "shadow_status",
    "latency_ms",
    "cycle_id",
    "model_backend",
    "operating_profile",
    "target_perf_range",
)


DEFAULT_SHADOW_LOG = Path(".hc") / "shadow" / "meta_shadow.jsonl"
SHADOW_LOG_OFF = frozenset({"off", "0", "false"})


def shadow_log_path() -> Path | None:
    raw = os.environ.get(SHADOW_LOG_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_SHADOW_LOG
    value = raw.strip()
    if value.lower() in SHADOW_LOG_OFF:
        return None
    return Path(value)


def shadow_enabled() -> bool:
    return shadow_log_path() is not None


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def append_shadow_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dict(row), sort_keys=True) + "\n")


def _record(
    classifier: str,
    *,
    hook: str,
    item_id: str,
    feature_text: str | None,
    status_quo: str,
    model: BundledMetaModel | None,
    reason: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    manifest = model.manifest if model is not None else {}
    operating_profile = str(manifest.get("operating_profile") or "balanced")
    model_backend = str(
        manifest.get("model_backend")
        or manifest.get("head_type")
        or (model.head.name if model is not None else "unknown")
    )
    cycle_id = manifest.get("cycle_id") or manifest.get("trial_id") or manifest.get("loop_run_id")
    target_perf_range: dict[str, Any] | None = None
    if isinstance(manifest.get("target_perf_range"), Mapping):
        target_perf_range = dict(manifest["target_perf_range"])
    elif model is not None:
        prof = model.profiles.get(operating_profile) or model.profiles.get("balanced")
        if isinstance(prof, Mapping):
            band = prof.get("default_band")
            if isinstance(band, Mapping) and "low" in band and "high" in band:
                target_perf_range = {
                    "operating_profile": operating_profile,
                    "gray_low": float(band["low"]),
                    "gray_high": float(band["high"]),
                }
    rec: dict[str, Any] = {
        "classifier": classifier,
        "version": BUNDLED_VERSION,
        "mode": "shadow",
        "hook": hook,
        "item_id": item_id,
        "input_hash": _hash(feature_text) if feature_text is not None else None,
        "status_quo_decision": status_quo,
        "classifier_pred": None,
        "confidence": None,
        "shadow_status": "skipped",
        "applied": False,
        "cycle_id": str(cycle_id) if cycle_id is not None else None,
        "model_backend": model_backend,
        "operating_profile": operating_profile,
        "target_perf_range": target_perf_range,
    }
    if model is None:
        rec["shadow_status"] = "unavailable"
        rec["reason"] = reason or "artifact unavailable"
    elif feature_text is None:
        rec["reason"] = reason or "feature text unavailable"
    else:
        try:
            score = model.positive_score(feature_text)
            rec["confidence"] = round(score, 6)
            rec["classifier_pred"] = model.band_decision(score)
            rec["positive_label"] = model.label
            rec["shadow_status"] = "scored"
        except Exception as exc:
            rec["shadow_status"] = "unavailable"
            rec["reason"] = f"scoring failed: {exc}"
    if extra:
        rec.update(extra)
    rec["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
    return rec


def _load(classifier: str) -> tuple[BundledMetaModel | None, str | None]:
    try:
        return load_bundled_meta(classifier), None
    except Exception as exc:
        return None, str(exc)


def score_meta_features(
    classifier: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    hook: str = "helper",
) -> list[dict[str, Any]]:
    """score pre-rendered feature texts. rows: {item_id, feature_text, status_quo_decision}.

    Pure: never writes and never touches caller data.
    """

    if classifier not in META_CLASSIFIERS:
        raise ValueError(f"unknown meta-classifier {classifier!r}")
    model, reason = _load(classifier)
    out: list[dict[str, Any]] = []
    for row in rows:
        text = row.get("feature_text")
        out.append(
            _record(
                classifier,
                hook=hook,
                item_id=str(row.get("item_id", "")),
                feature_text=str(text) if isinstance(text, str) and text else None,
                status_quo=str(row.get("status_quo_decision", "")),
                model=model,
                reason=reason,
            )
        )
    return out


# ---------------------------------------------------------------- judge router

def _router_policy(model: BundledMetaModel | None, source: str | None, score: float | None) -> dict[str, Any]:
    if model is None or model.per_source_policy is None or source is None or score is None:
        return {}
    entry = (model.per_source_policy.get("sources") or {}).get(source)
    if not isinstance(entry, Mapping):
        return {}
    mode = entry.get("mode")
    out: dict[str, Any] = {"policy_mode": mode}
    if mode == "threshold" and entry.get("low") is not None and entry.get("high") is not None:
        low, high = float(entry["low"]), float(entry["high"])
        out["policy_pred"] = "accept" if score > high else ("reject" if score < low else "gray")
    return out


def observe_judge_routing(
    classifier: str,
    items: Sequence[Any],
    predictions: Sequence[Any],
) -> list[dict[str, Any]]:
    """shadow hook on the judge routing path. Returns rows; never mutates predictions."""

    path = shadow_log_path()
    if path is None or classifier in META_CLASSIFIERS:
        return []
    try:
        model, reason = _load("hc_judge_router")
        rows: list[dict[str, Any]] = []
        for item, pred in zip(items, predictions):
            meta = getattr(item, "metadata", None) or {}
            feature_text = meta.get(ROUTER_FEATURE_KEY)
            if not isinstance(feature_text, str) or not feature_text.strip():
                feature_text = None
            gray = any(bool(getattr(p, "gray_labels", ())) for p in pred.by_profile.values())
            escalated = any(bool(getattr(e, "judge_called", False)) for e in pred.escalations)
            status_quo = "escalate" if gray else "local"
            source = meta.get("source") if isinstance(meta.get("source"), str) else classifier
            rec = _record(
                "hc_judge_router",
                hook="judge_routing",
                item_id=str(pred.item_id),
                feature_text=feature_text,
                status_quo=status_quo,
                model=model,
                reason=reason or f"no {ROUTER_FEATURE_KEY} in item metadata",
                extra={"base_classifier": classifier, "judge_called": escalated},
            )
            rec.update(_router_policy(model, source, rec["confidence"]))
            rows.append(rec)
        append_shadow_rows(path, rows)
        return rows
    except Exception:
        return []


# ---------------------------------------------------------- label noise triage

def stack_flag_text(champion_disagree: bool) -> str:
    """cycle 3 input contract: the single token stack_flag_0 or stack_flag_1."""

    return "stack_flag_1" if champion_disagree else "stack_flag_0"


def observe_label_triage(
    rows: Sequence[Any],
    served_labels: Mapping[str, Sequence[str]] | None = None,
) -> list[dict[str, Any]]:
    """shadow hook on the label curation path.

    rows are LabeledRow objects. served_labels maps item id to the served decision;
    when absent, an explicit hc_label_noise_triage_features value in item metadata
    is used, otherwise the row is logged as skipped.
    """

    path = shadow_log_path()
    if path is None:
        return []
    try:
        model, reason = _load("hc_label_noise_triage")
        out: list[dict[str, Any]] = []
        for row in rows:
            item = row.item
            meta = getattr(item, "metadata", None) or {}
            gold = tuple(sorted(row.labels))
            feature_text: str | None = None
            status_quo = "unknown"
            if served_labels is not None and item.id in served_labels:
                disagree = tuple(sorted(served_labels[item.id])) != gold
                feature_text = stack_flag_text(disagree)
                status_quo = "flag" if disagree else "keep"
            else:
                given = meta.get(TRIAGE_FEATURE_KEY)
                if isinstance(given, str) and given in ("stack_flag_0", "stack_flag_1"):
                    feature_text = given
                    status_quo = "flag" if given == "stack_flag_1" else "keep"
            out.append(
                _record(
                    "hc_label_noise_triage",
                    hook="label_triage",
                    item_id=str(item.id),
                    feature_text=feature_text,
                    status_quo=status_quo,
                    model=model,
                    reason=reason or "no served decision or stack flag for row",
                )
            )
        append_shadow_rows(path, out)
        return out
    except Exception:
        return []


# --------------------------------------------------------- warm-start selector

def _quantile(xs: Sequence[float], q: float) -> float:
    ys = sorted(xs)
    if not ys:
        return 0.0
    if len(ys) == 1:
        return float(ys[0])
    pos = (len(ys) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ys[lo])
    return float(ys[lo] * (hi - pos) + ys[hi] * (pos - lo))


def _bucket(v: float, cuts: Sequence[float], names: Sequence[str]) -> str:
    for c, n in zip(cuts, names):
        if v <= c:
            return n
    return names[-1]


def dataset_meta_features(rows: Sequence[Any], task: str | None = None) -> dict[str, Any]:
    """dataset meta-features used by hc_warm_start_selector (training-time definition)."""

    label_lists = [tuple(r.labels) for r in rows]
    multi = any(len(l) > 1 for l in label_lists)
    counts: Counter[str] = Counter()
    for labs in label_lists:
        if not labs:
            counts["__none__"] += 1
        else:
            for lab in labs:
                counts[lab] += 1
    n_classes = len(counts)
    if task:
        task_type = task
    elif multi:
        task_type = "multilabel"
    elif n_classes > 2:
        task_type = "multiclass"
    else:
        task_type = "binary"
    total = sum(counts.values()) or 1
    minority = min(counts.values()) / total if counts else 0.0
    texts = [str(getattr(r.item, "text", "") or "") for r in rows]
    chars = [len(t) for t in texts]
    toks = [re.findall(r"\S+", t) for t in texts]
    tok_lens = [len(t) for t in toks]
    vocab: set[str] = set()
    ntok = 0
    for t in toks:
        vocab.update(t)
        ntok += len(t)
    return {
        "n_rows": len(rows),
        "n_classes": n_classes,
        "task_type": task_type,
        "minority_ratio": round(minority, 6),
        "char_p50": round(_quantile(chars, 0.50), 3),
        "char_p90": round(_quantile(chars, 0.90), 3),
        "tok_p50": round(_quantile(tok_lens, 0.50), 3),
        "vocab_uniqueness": round((len(vocab) / ntok) if ntok else 0.0, 6),
    }


def _hardware(env_id: str | None) -> str:
    e = (env_id or "").lower()
    if "gpu" in e or "cuda" in e:
        return "gpu"
    if "cpu" in e:
        return "cpu"
    return "unknown"


def _encoder_family(enc_id: str | None, enc_type: str | None) -> str:
    s = (enc_id or enc_type or "unknown").lower()
    for needle, fam in (
        ("mpnet", "all-mpnet-base-v2"),
        ("minilm", "minilm"),
        ("bge-base", "bge-base"),
        ("bge-small", "bge-small"),
        ("proj-ft", "proj-ft"),
        ("projection", "proj-ft"),
        ("hash", "hash"),
    ):
        if needle in s:
            return fam
    return s


def _bucket_num(x: Any, edges: Sequence[float], labels: Sequence[str]) -> str:
    if x is None:
        return "na"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "na"
    for e, lab in zip(edges, labels):
        if v <= e:
            return lab
    return labels[-1]


def warm_start_feature_text(
    meta: Mapping[str, Any],
    trial: Mapping[str, Any],
    *,
    env_id: str | None,
) -> str:
    spec = trial.get("spec") if isinstance(trial.get("spec"), Mapping) else {}
    enc = spec.get("encoder") if isinstance(spec.get("encoder"), Mapping) else {}
    head = spec.get("head") if isinstance(spec.get("head"), Mapping) else {}
    hp = spec.get("hyperparams") if isinstance(spec.get("hyperparams"), Mapping) else {}
    cal = trial.get("calibration")
    if isinstance(cal, Mapping):
        cal_m = cal.get("method") or "none"
    elif isinstance(cal, str):
        cal_m = cal
    else:
        cal_m = "none"
    l2 = hp.get("l2", head.get("l2"))
    lr = hp.get("learning_rate", head.get("learning_rate"))
    epochs = hp.get("epochs", head.get("epochs"))
    scale = hp.get("scale", head.get("scale"))
    dims = enc.get("dims") or hp.get("dims")
    n_classes = int(meta["n_classes"])
    parts = [
        f"rows_{_bucket(meta['n_rows'], [200, 500, 1000, 2000], ['le200', 'le500', 'le1000', 'le2000', 'gt2000'])}",
        f"classes_{n_classes if n_classes <= 6 else 'gt6'}",
        f"task_{meta['task_type']}",
        f"minority_{_bucket(meta['minority_ratio'], [0.1, 0.2, 0.35], ['le10', 'le20', 'le35', 'gt35'])}",
        f"charp50_{_bucket(meta['char_p50'], [80, 200, 500, 1200], ['le80', 'le200', 'le500', 'le1200', 'gt1200'])}",
        f"charp90_{_bucket(meta['char_p90'], [150, 400, 900, 2000], ['le150', 'le400', 'le900', 'le2000', 'gt2000'])}",
        f"tokp50_{_bucket(meta['tok_p50'], [20, 50, 120, 300], ['le20', 'le50', 'le120', 'le300', 'gt300'])}",
        f"vocab_{_bucket(meta['vocab_uniqueness'], [0.02, 0.05, 0.12, 0.25], ['le02', 'le05', 'le12', 'le25', 'gt25'])}",
        f"hw_{_hardware(env_id)}",
        f"enc_{_encoder_family(enc.get('encoder_id'), enc.get('type'))}",
        f"enctype_{enc.get('type') or 'na'}",
        "dims_na" if dims is None else f"dims_{int(dims)}",
        f"head_{head.get('type') or 'na'}",
        _bucket_num(l2, [0.0005, 0.001, 0.01], ["l2_le_5e4", "l2_le_1e3", "l2_le_1e2", "l2_gt_1e2"]),
        f"lr_{lr if lr is not None else 'na'}",
        f"ep_{epochs if epochs is not None else 'na'}",
        f"scale_{scale if scale is not None else 'na'}",
        f"cal_{cal_m or 'none'}",
        f"prof_{spec.get('profile') or 'na'}",
    ]
    return " ".join(parts)


def observe_warm_start_search(
    classifier: str,
    trials: Iterable[Any],
    train_rows: Sequence[Any] | None,
    *,
    env_id: str | None,
    task: str | None = None,
) -> list[dict[str, Any]]:
    """shadow hook after a search run. Logs one row per completed trial; changes no order."""

    path = shadow_log_path()
    if path is None or classifier in META_CLASSIFIERS:
        return []
    try:
        model, reason = _load("hc_warm_start_selector")
        meta = dataset_meta_features(train_rows, task=task) if train_rows else None
        out: list[dict[str, Any]] = []
        for order, trial in enumerate(trials):
            rec_t = trial if isinstance(trial, Mapping) else _trial_to_mapping(trial)
            if rec_t.get("status") not in (None, "ok"):
                continue
            text = warm_start_feature_text(meta, rec_t, env_id=env_id) if meta else None
            out.append(
                _record(
                    "hc_warm_start_selector",
                    hook="warm_start_search",
                    item_id=str(rec_t.get("trial_id", "")),
                    feature_text=text,
                    status_quo=f"search_order_{order}",
                    model=model,
                    reason=reason or "no training rows to derive dataset meta-features",
                    extra={"base_classifier": classifier},
                )
            )
        append_shadow_rows(path, out)
        return out
    except Exception:
        return []


def _trial_to_mapping(trial: Any) -> dict[str, Any]:
    return {
        "trial_id": getattr(trial, "trial_id", ""),
        "status": getattr(trial, "status", None),
        "spec": dict(getattr(trial, "spec", {}) or {}),
        "calibration": dict(getattr(trial, "calibration", {}) or {}),
    }


def observe_label_triage_eval(
    classifier: str,
    items: Sequence[Any],
    predictions: Sequence[Any],
    gold_labels: Sequence[Sequence[str]],
    *,
    profile: str | None = None,
) -> list[dict[str, Any]]:
    """shadow hook on hc eval: flag rows whose served decision differs from gold.

    The served decision is the accepted labels of the first evaluated profile.
    stack_flag here is the champion-disagree component of the cycle 3 rule.
    """

    path = shadow_log_path()
    if path is None or classifier in META_CLASSIFIERS:
        return []
    try:
        model, reason = _load("hc_label_noise_triage")
        out: list[dict[str, Any]] = []
        for item, pred, gold in zip(items, predictions, gold_labels):
            served: tuple[str, ...] | None = None
            if profile is not None and profile in pred.by_profile:
                served = tuple(pred.by_profile[profile].accepted_labels)
            elif pred.by_profile:
                served = tuple(next(iter(pred.by_profile.values())).accepted_labels)
            feature_text = None
            status_quo = "unknown"
            if served is not None:
                disagree = tuple(sorted(served)) != tuple(sorted(gold))
                feature_text = stack_flag_text(disagree)
                status_quo = "flag" if disagree else "keep"
            out.append(
                _record(
                    "hc_label_noise_triage",
                    hook="label_triage_eval",
                    item_id=str(pred.item_id),
                    feature_text=feature_text,
                    status_quo=status_quo,
                    model=model,
                    reason=reason or "no served decision for row",
                    extra={"base_classifier": classifier},
                )
            )
        append_shadow_rows(path, out)
        return out
    except Exception:
        return []
