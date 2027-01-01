"""regression tests for #1678 dashboard API null fields on real hc-loops ledger shapes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hybrid_classifier.dashboard.loops import (
    LEDGER_SCHEMA,
    build_loops_payload,
    build_ml_details,
    build_operational_stat_block,
)


def _manifest(root: Path, sha: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({"manifest_sha256": sha}), encoding="utf-8")
    return root


def _payload(tmp_path: Path, loops: dict[str, Any]) -> dict[str, dict[str, Any]]:
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"schema": LEDGER_SCHEMA, "loops": loops}), encoding="utf-8")
    payload = build_loops_payload(
        tmp_path / "state",
        catalog_classifiers=[],
        prediction_snapshot={},
        learning_curves={},
        ledger_path=ledger,
    )
    return {item["classifier"]: item for item in payload["classifiers"]}


def test_nested_heldout_cycle_f1_uses_champion_profile(tmp_path: Path) -> None:
    loops = {
        "dup": {
            "best": {"cycle": "cycle_1_cpu", "test_micro_f1": 0.8571},
            "cycles": [
                {
                    "cycle": "cycle_1_cpu",
                    "hc_search_test_eval_n99": {
                        "recall": {"micro_f1": 0.8571, "precision": 0.768, "recall": 0.9697},
                        "balanced": {"micro_f1": 0.8804, "precision": 0.8364, "recall": 0.9293},
                    },
                },
                {
                    "cycle": "cycle_2_omen_gpu",
                    "heldout_test_n99": {
                        "balanced": {"micro_f1": 0.7561, "precision": 0.6327, "recall": 0.9394},
                        "recall": {"micro_f1": 0.752, "precision": 0.6225, "recall": 0.9495},
                    },
                },
                {"cycle": "cycle_4_gpu_omen", "test_evaluated": False, "diag_val_only": {"best_val_auc": 0.72}},
            ],
        },
        "thrash": {
            "best": {"cycle": "cycle_4_cpu", "profile": "recall", "test_micro_f1": 0.7584},
            "cycles": [
                {
                    "cycle": "cycle_1_cpu",
                    "profile": "recall",
                    "heldout_test": {
                        "balanced": {"micro_f1": 0.783, "pos_precision": 0.5545, "pos_recall": 0.5596},
                        "recall_biased": {"micro_f1": 0.7226, "pos_precision": 0.4566, "pos_recall": 0.7248},
                    },
                }
            ],
        },
        "topics": {
            "best": {"cycle": "cycle_9", "scout_gold_150_micro_f1": 0.7114, "profile": "balanced"},
            "cycles": [
                {
                    "cycle": "cycle_10",
                    "profile": "balanced",
                    "eval_tracks": {
                        "heldout_gold_150": {"micro_f1": 0.7056, "precision": 0.704, "recall": 0.7072},
                        "bench_holdout_56": {"micro_f1": 0.5714},
                    },
                },
                {"cycle": "cycle_2_cpu", "note": "not comparable to balanced"},
            ],
        },
        "wake": {
            "cycles": [
                {
                    "cycle": "wave2",
                    "test_once": {"f1": 0.4194, "precision": 0.6842, "recall": 0.3023},
                    "val_selection": {"val": {"f1": 0.7222}},
                }
            ]
        },
    }
    items = _payload(tmp_path, loops)
    dup = items["dup"]["ml_details"]["cycles"]
    assert [c["test_micro_f1"] for c in dup] == [0.8571, 0.752, None]
    assert dup[0]["precision"] == 0.768 and dup[0]["recall"] == 0.9697
    thrash = items["thrash"]["ml_details"]["cycles"][0]
    assert (thrash["test_micro_f1"], thrash["precision"], thrash["recall"]) == (0.7226, 0.4566, 0.7248)
    topics = items["topics"]["ml_details"]["cycles"]
    assert topics[0]["test_micro_f1"] == 0.7056
    assert topics[1]["test_micro_f1"] is None
    wake = items["wake"]["ml_details"]["cycles"][0]
    assert (wake["test_micro_f1"], wake["precision"], wake["recall"]) == (0.4194, 0.6842, 0.3023)


def test_top_level_cycle_f1_does_not_borrow_other_profile_precision() -> None:
    entry = {
        "best": {"cycle": "cycle_2", "profile": "balanced", "test_micro_f1": 0.7787},
        "cycles": [
            {
                "cycle": "cycle_1",
                "profile": "recall",
                "test_micro_f1": 0.6837,
                "balanced_test": {"micro_f1": 0.7559, "pos_precision": 0.3659, "pos_recall": 0.4455},
            }
        ],
    }
    row = build_ml_details(entry)["cycles"][0]
    assert row["test_micro_f1"] == 0.6837
    assert row["precision"] is None and row["recall"] is None


def test_status_quo_rates_from_ledger_status_quo_blocks() -> None:
    heuristic = build_operational_stat_block(
        "cli",
        ledger_entry={
            "champion_cycle": "cycle_2",
            "status_quo": {
                "heuristic_heldout": {"tp": 7, "fp": 13, "fn": 68, "tn": 153, "micro_f1": 0.6639, "pos_precision": 0.35, "pos_recall": 0.0933},
                "majority_heldout": {"tp": 0, "fp": 0, "fn": 75, "tn": 166, "micro_f1": 0.6888, "pos_precision": 0.0, "pos_recall": 0.0},
            },
            "cycles": [
                {"cycle": "cycle_2", "test_balanced": {"micro_f1": 0.7178, "pos_precision": 0.5522, "pos_recall": 0.4933}}
            ],
        },
    )["operational_errors"]
    assert heuristic["miss_rate"] == round(1 - 0.4933, 4)
    assert heuristic["false_alarm_rate"] == round(1 - 0.5522, 4)
    assert heuristic["status_quo_miss_rate"] == round(1 - 0.0933, 4)
    assert heuristic["status_quo_false_alarm_rate"] == round(1 - 0.35, 4)
    assert heuristic["baseline_f1"] == 0.6639

    profiled = build_operational_stat_block(
        "dup",
        ledger_entry={
            "best": {"cycle": "cycle_1_cpu", "test_micro_f1": 0.8571},
            "status_quo": {
                "balanced": {"test_micro_f1": 0.8235, "confusion": {"tp": 33, "fp": 17, "fn": 1, "tn": 51}},
                "recall_biased": {"test_micro_f1": 0.8039, "confusion": {"tp": 34, "fp": 20, "fn": 0, "tn": 48}},
            },
            "cycles": [
                {
                    "cycle": "cycle_1_cpu",
                    "hc_search_test_eval_n99": {
                        "recall": {"micro_f1": 0.8571, "precision": 0.768, "recall": 0.9697},
                        "balanced": {"micro_f1": 0.8804, "precision": 0.8364, "recall": 0.9293},
                    },
                }
            ],
        },
    )["operational_errors"]
    assert profiled["status_quo_miss_rate"] == 0.0
    assert profiled["status_quo_false_alarm_rate"] == round(20 / 54, 4)
    assert profiled["baseline_f1"] == 0.8039

    ambiguous = build_operational_stat_block(
        "skill",
        ledger_entry={
            "best": {"cycle": 1, "profile": "recall", "test_micro_f1": 0.8182},
            "status_quo": {
                "aed_keyword_heuristic": {"micro_f1": 0.6364, "pos_precision": 0.0, "pos_recall": 0.0},
                "preload_keyword_overlap": {"micro_f1": 0.6364, "pos_precision": 0.4444, "pos_recall": 0.2105},
            },
            "cycles": [{"cycle": "cycle_1_cpu", "baseline_micro_f1": 0.6364, "test_micro_f1": 0.8182}],
        },
    )["operational_errors"]
    assert ambiguous["status_quo_miss_rate"] is None
    assert ambiguous["status_quo_false_alarm_rate"] is None


def test_rule_baseline_and_judge_router_status_quo_rates() -> None:
    rule = build_operational_stat_block(
        "suspects",
        ledger_entry={
            "best": {"cycle": "cycle3b_cpu", "test_micro_f1": 0.8408},
            "cycles": [
                {
                    "cycle": "cycle3b_cpu",
                    "test_micro_f1": 0.8408,
                    "precision": 0.7357,
                    "recall": 0.981,
                    "rule_baseline_test": {"micro_f1": 0.6935, "precision": 0.734, "recall": 0.6571},
                }
            ],
        },
    )["operational_errors"]
    assert rule["status_quo_miss_rate"] == round(1 - 0.6571, 4)
    assert rule["status_quo_false_alarm_rate"] == round(1 - 0.734, 4)

    router = build_operational_stat_block(
        "router",
        ledger_entry={
            "champion_cycle": "cycle_7_v2_cpu",
            "best": {"cycle": "cycle_7_v2_cpu", "test_micro_f1": 0.7031},
            "status_quo": {"heldout_micro_f1": 0.539, "precision": 0.4672, "recall": 0.6369},
            "cycles": [
                {
                    "cycle": "cycle_7_cpu_stratified_and_v2_fleet",
                    "test_micro_f1": 0.749,
                    "phase_b_v2_fleet": {
                        "test_gray_baseline": {"miss_rate_pct": 48.44, "false_alarm_rate_pct": 41.09},
                        "test_standalone": {"micro_f1": 0.7031, "miss_rate_pct": 32.02, "false_alarm_rate_pct": 14.03},
                    },
                }
            ],
        },
    )["operational_errors"]
    assert router["miss_rate"] == 0.3202
    assert router["false_alarm_rate"] == 0.1403
    assert router["status_quo_miss_rate"] == round(1 - 0.6369, 4)


def test_artifact_manifest_and_split_hashes(tmp_path: Path) -> None:
    art = _manifest(tmp_path / "cand" / "artifacts" / "demo" / "v0001", "a" * 64)
    member_root = tmp_path / "ens"
    _manifest(member_root / "members" / "bge_base" / "artifacts" / "demo" / "v0001", "b" * 64)
    _manifest(member_root / "members" / "hash" / "artifacts" / "demo" / "v0001", "c" * 64)
    entry = {
        "best": {"cycle": "cycle_2", "candidate_path": str(art)},
        "dataset": {"train_sha256": "1" * 64, "test_ids_hash": "2" * 16, "splits": {"val": {"sha256": "3" * 64}}},
        "cycles": [
            {
                "cycle": "cycle_1",
                "candidate_path": str(art),
                "split_sha256_verified": {"train": "4" * 64, "val": "5" * 64, "test": "6" * 64},
                "locked_rule_sha256": "7" * 64,
            },
            {"cycle": "cycle_2", "candidate_dir": str(member_root)},
        ],
    }
    ml = build_ml_details(entry)
    assert ml["artifact_hashes"]["cycle_1"] == "a" * 64
    assert ml["artifact_hashes"]["best"] == "a" * 64
    assert ml["artifact_hashes"]["cycle_2.members.bge_base"] == "b" * 64
    assert ml["artifact_hashes"]["cycle_2.members.hash"] == "c" * 64
    splits = ml["split_hashes"]
    assert splits["cycle_1.split_sha256_verified.train"] == "4" * 64
    assert splits["cycle_1.split_sha256_verified.test"] == "6" * 64
    assert splits["dataset.train_sha256"] == "1" * 64
    assert splits["dataset.test_ids_hash"] == "2" * 16
    assert splits["dataset.splits.val.sha256"] == "3" * 64
    assert not any("locked_rule" in key for key in splits)


def test_missing_manifest_and_absent_metrics_stay_null(tmp_path: Path) -> None:
    entry = {
        "cycles": [
            {"cycle": "cycle_1", "candidate_path": str(tmp_path / "missing" / "v0001")},
        ]
    }
    ml = build_ml_details(entry)
    assert ml["artifact_hashes"] == {}
    assert ml["split_hashes"] == {}
    assert ml["cycles"][0]["test_micro_f1"] is None
    errors = build_operational_stat_block("x", ledger_entry=entry)["operational_errors"]
    assert errors["miss_rate"] is None
    assert errors["status_quo_miss_rate"] is None
    assert errors["status_quo_false_alarm_rate"] is None
