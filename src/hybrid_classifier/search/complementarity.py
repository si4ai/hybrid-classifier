"""pairwise error-complementarity analysis and hybrid ensemble recommendations."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from hybrid_classifier.search.protocol import TrialResult


def _recipe_family(trial: TrialResult) -> tuple[str, str]:
    enc = trial.spec.get("encoder", {}) if isinstance(trial.spec, Mapping) else {}
    head = trial.spec.get("head", {}) if isinstance(trial.spec, Mapping) else {}
    enc_type = str(enc.get("type", "unknown")) if isinstance(enc, Mapping) else "unknown"
    head_type = str(head.get("type", "unknown")) if isinstance(head, Mapping) else "unknown"
    return enc_type, head_type


def _diversity_kind(a: TrialResult, b: TrialResult) -> str:
    ea, ha = _recipe_family(a)
    eb, hb = _recipe_family(b)
    if ea != eb and ha != hb:
        return "different_encoder_and_head"
    if ea != eb:
        return "different_encoder"
    if ha != hb:
        return "different_head"
    return "same_family"


def analyze_complementarity(
    trials: Sequence[TrialResult],
    *,
    max_candidates: int = 30,
    top_pairs: int = 5,
) -> dict[str, Any]:
    """compute pairwise error complementarity and per-class winner routing across trials.

    only compares trials evaluated on the same split (matching error_signature.split_hash).
    legacy bundles without error_signature are handled gracefully.
    """

    with_sig = [
        t
        for t in trials
        if t.status == "ok"
        and isinstance(t.error_signature, Mapping)
        and int(t.error_signature.get("n_items", 0)) > 0
        and str(t.error_signature.get("split_hash", ""))
    ]
    if len(with_sig) < 2:
        return {
            "available": False,
            "comparable_trials": len(with_sig),
            "reason": "need at least 2 completed trials with error_signature on the same split",
            "top_pairs": [],
            "per_class_winners": {},
            "per_class_routing": None,
            "recommendation": {
                "kind": "unavailable",
                "rationale": "no comparable error signatures available in collated bundles",
            },
        }

    # group by split_hash and select the largest comparable cohort.
    by_hash: dict[str, list[TrialResult]] = {}
    for t in with_sig:
        sh = str(t.error_signature["split_hash"])
        by_hash.setdefault(sh, []).append(t)

    best_hash, cohort = max(by_hash.items(), key=lambda kv: (len(kv[1]), kv[0]))
    if len(cohort) < 2:
        return {
            "available": False,
            "comparable_trials": len(cohort),
            "split_hash": best_hash,
            "reason": "fewer than 2 trials share the same evaluation split_hash",
            "top_pairs": [],
            "per_class_winners": {},
            "per_class_routing": None,
            "recommendation": {
                "kind": "unavailable",
                "rationale": "trials were evaluated on different splits",
            },
        }

    # rank cohort by micro_f1 descending and cap pairwise work for large sweeps.
    cohort.sort(
        key=lambda t: (
            -float(t.metrics.get("micro_f1", 0.0)),
            t.trial_id,
        )
    )
    pool = cohort[: max(2, int(max_candidates))]
    n_items = int(pool[0].error_signature["n_items"])
    split_name = str(pool[0].error_signature.get("split", "eval"))

    missed_sets: dict[str, set[str]] = {
        t.trial_id: set(str(x) for x in t.error_signature.get("missed_ids", ()))
        for t in pool
    }
    accuracies: dict[str, float] = {
        t.trial_id: (n_items - len(missed_sets[t.trial_id])) / n_items
        for t in pool
    }

    pairs_out: list[dict[str, Any]] = []
    for i in range(len(pool)):
        ta = pool[i]
        ma = missed_sets[ta.trial_id]
        acc_a = accuracies[ta.trial_id]
        ea, ha = _recipe_family(ta)
        for j in range(i + 1, len(pool)):
            tb = pool[j]
            mb = missed_sets[tb.trial_id]
            acc_b = accuracies[tb.trial_id]
            eb, hb = _recipe_family(tb)

            both_wrong = len(ma & mb)
            only_a_wrong = len(ma - mb)  # rescued by b
            only_b_wrong = len(mb - ma)  # rescued by a
            disagreement_rate = (only_a_wrong + only_b_wrong) / n_items
            oracle_acc = (n_items - both_wrong) / n_items
            best_single = max(acc_a, acc_b)
            comp_gain = oracle_acc - best_single

            pairs_out.append(
                {
                    "trial_a": ta.trial_id,
                    "trial_b": tb.trial_id,
                    "config_key_a": ta.config_key,
                    "config_key_b": tb.config_key,
                    "encoder_a": ea,
                    "head_a": ha,
                    "encoder_b": eb,
                    "head_b": hb,
                    "diversity": _diversity_kind(ta, tb),
                    "accuracy_a": round(acc_a, 6),
                    "accuracy_b": round(acc_b, 6),
                    "best_single_accuracy": round(best_single, 6),
                    "oracle_combined_accuracy": round(oracle_acc, 6),
                    "complementary_gain": round(comp_gain, 6),
                    "disagreement_rate": round(disagreement_rate, 6),
                    "rescued_by_a": only_b_wrong,
                    "rescued_by_b": only_a_wrong,
                    "both_wrong": both_wrong,
                }
            )

    pairs_out.sort(
        key=lambda p: (
            -float(p["complementary_gain"]),
            -float(p["oracle_combined_accuracy"]),
            -float(p["disagreement_rate"]),
            str(p["trial_a"]),
            str(p["trial_b"]),
        )
    )
    ranked_pairs = pairs_out[: max(1, int(top_pairs))]

    # per-class winner routing map.
    all_labels: set[str] = set()
    for t in pool:
        plf = t.error_signature.get("per_label_f1", {})
        if isinstance(plf, Mapping):
            all_labels.update(str(k) for k in plf.keys())

    per_class_winners: dict[str, dict[str, Any]] = {}
    for lbl in sorted(all_labels):
        best_t = max(
            pool,
            key=lambda t: (
                float(t.error_signature.get("per_label_f1", {}).get(lbl, 0.0)),
                float(t.metrics.get("micro_f1", 0.0)),
                t.trial_id,
            ),
        )
        enc_t, head_t = _recipe_family(best_t)
        per_class_winners[lbl] = {
            "trial_id": best_t.trial_id,
            "config_key": best_t.config_key,
            "encoder": enc_t,
            "head": head_t,
            "label_f1": round(
                float(best_t.error_signature.get("per_label_f1", {}).get(lbl, 0.0)),
                6,
            ),
        }

    per_class_routing: dict[str, Any] | None = None
    distinct_winners = len({w["trial_id"] for w in per_class_winners.values()})
    if per_class_winners:
        routed_macro_f1 = sum(float(w["label_f1"]) for w in per_class_winners.values()) / len(
            per_class_winners
        )
        best_single_macro_f1 = max(
            (
                sum(
                    float(t.error_signature.get("per_label_f1", {}).get(lbl, 0.0))
                    for lbl in per_class_winners
                )
                / len(per_class_winners)
            )
            for t in pool
        )
        per_class_routing = {
            "distinct_winners": distinct_winners,
            "routed_macro_f1": round(routed_macro_f1, 6),
            "best_single_macro_f1": round(best_single_macro_f1, 6),
            "macro_f1_gain": round(routed_macro_f1 - best_single_macro_f1, 6),
        }

    top = ranked_pairs[0] if ranked_pairs else None
    routing_gain = (
        float(per_class_routing["macro_f1_gain"]) if per_class_routing is not None else 0.0
    )
    if top is not None and float(top["complementary_gain"]) > 0.0:
        recommendation: dict[str, Any] = {
            "kind": "hybrid_ensemble",
            "trials": [top["trial_a"], top["trial_b"]],
            "diversity": top["diversity"],
            "best_single_accuracy": top["best_single_accuracy"],
            "oracle_combined_accuracy": top["oracle_combined_accuracy"],
            "complementary_gain": top["complementary_gain"],
            "disagreement_rate": top["disagreement_rate"],
            "per_class_routing_gain": round(routing_gain, 6),
            "rationale": (
                f"pairing {top['trial_a']} ({top['encoder_a']}+{top['head_a']}) and "
                f"{top['trial_b']} ({top['encoder_b']}+{top['head_b']}) yields "
                f"+{top['complementary_gain']:.4f} oracle accuracy over best single recipe "
                f"(disagreement {top['disagreement_rate']:.4f})"
            ),
        }
    elif distinct_winners > 1 and routing_gain > 0.0:
        recommendation = {
            "kind": "per_class_router",
            "trials": sorted({w["trial_id"] for w in per_class_winners.values()}),
            "per_class_routing_gain": round(routing_gain, 6),
            "rationale": (
                f"routing labels across {distinct_winners} specialist recipes improves "
                f"macro F1 by +{routing_gain:.4f}"
            ),
        }
    else:
        recommendation = {
            "kind": "single_model_sufficient",
            "trials": [pool[0].trial_id],
            "complementary_gain": 0.0,
            "per_class_routing_gain": round(routing_gain, 6),
            "rationale": "no complementary pair improves over the strongest single recipe",
        }

    return {
        "available": True,
        "split": split_name,
        "split_hash": best_hash,
        "n_items": n_items,
        "comparable_trials": len(pool),
        "top_pairs": ranked_pairs,
        "per_class_winners": per_class_winners,
        "per_class_routing": per_class_routing,
        "recommendation": recommendation,
    }


def format_collate_markdown(merged: Mapping[str, Any]) -> str:
    """render a compact markdown report for hc collate including complementarity and misses."""

    lines: list[str] = [
        "# collate report",
        "",
        f"- bundles: {merged.get('bundle_count', 0)}",
        f"- records: {merged.get('record_count', 0)}",
        f"- environments: {', '.join(sorted(merged.get('environments', {}).keys())) or 'none'}",
    ]
    ss = merged.get("search_summary")
    if not isinstance(ss, Mapping):
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "",
            "## leaderboard",
            "",
            "| rank | trial_id | env_id | frontier | micro_f1 | ece | brier |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in ss.get("leaderboard", ())[:15]:
        m = row.get("metrics", {})
        lines.append(
            f"| {row.get('rank')} | {row.get('trial_id')} | {row.get('env_id')} | "
            f"{'yes' if row.get('is_frontier') else 'no'} | "
            f"{m.get('micro_f1', '')} | {m.get('ece', '')} | {m.get('brier_score', '')} |"
        )

    comp = ss.get("complementarity")
    if isinstance(comp, Mapping) and comp.get("available"):
        rec = comp.get("recommendation", {})
        lines.extend(
            [
                "",
                "## error complementarity",
                "",
                f"- recommendation: {rec.get('kind', 'unknown')} -- {rec.get('rationale', '')}",
                f"- comparable trials: {comp.get('comparable_trials', 0)} (n_items={comp.get('n_items', 0)})",
            ]
        )
        top_pairs = comp.get("top_pairs", ())
        if top_pairs:
            lines.extend(
                [
                    "",
                    "| trial_a | trial_b | diversity | best_single | oracle | gain | disagreement |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for p in top_pairs:
                lines.append(
                    f"| {p['trial_a']} | {p['trial_b']} | {p['diversity']} | "
                    f"{p['best_single_accuracy']} | {p['oracle_combined_accuracy']} | "
                    f"{p['complementary_gain']} | {p['disagreement_rate']} |"
                )

    ea = ss.get("error_analysis")
    if isinstance(ea, Mapping):
        lines.extend(
            [
                "",
                "## top misses",
                "",
                f"- split: {ea.get('split', 'eval')} | profile: {ea.get('profile', '')} "
                f"| total_fp: {ea.get('total_false_positives', 0)} "
                f"| total_fn: {ea.get('total_false_negatives', 0)}",
            ]
        )
    return "\n".join(lines) + "\n"
