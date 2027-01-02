"""Tests for unified hc train, 14-command CLI cleanup, strict config, OOF cal, distill, gates, and ONNX nits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import pytest

from hybrid_classifier.bundles.transposition import (
    OnnxRuntimeAdapter,
    ParityResult,
    TranspositionError,
    run_parity_check,
)
from hybrid_classifier.cli.main import build_parser, main


REMOVED_COMMANDS = (
    "validate-config",
    "list",
    "eval",
    "monitor",
    "loop",
    "budget",
    "collate",
    "wave-verify",
    "search",
    "augment",
    "export-onnx",
    "telemetry",
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_config(tmp_path: Path, extra_clf: str = "", extra_top: str = "") -> Path:
    cfg = tmp_path / "hc.toml"
    art = (tmp_path / "artifacts").as_posix()
    state = (tmp_path / "state").as_posix()
    cfg.write_text(
        f"""
[runtime]
artifact_dir = "{art}"
state_dir = "{state}"
{extra_top}

[classifiers.demo]
labels = ["pos"]
default_profile = "balanced"
active_profiles = ["balanced", "recall", "precision"]

[classifiers.demo.profiles.balanced]
preset = "balanced"

[classifiers.demo.profiles.recall]
preset = "recall"

[classifiers.demo.profiles.precision]
preset = "precision"
{extra_clf}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return cfg


def _make_grouped_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    train_rows = []
    for g_idx in range(5):
        grp = f"repo_{g_idx}"
        for i in range(4):
            pos = i < 2
            train_rows.append(
                {
                    "id": f"tr_{g_idx}_{i}",
                    "text": (
                        f"urgent alert critical failure token_{g_idx}_{i}"
                        if pos
                        else f"routine status healthy ok item_{g_idx}_{i}"
                    ),
                    "labels": ["pos"] if pos else [],
                    "repo": grp,
                }
            )
    val_rows = []
    for i in range(6):
        pos = i < 3
        val_rows.append(
            {
                "id": f"va_{i}",
                "text": (
                    f"urgent alert critical failure val_{i}"
                    if pos
                    else f"routine status healthy ok val_{i}"
                ),
                "labels": ["pos"] if pos else [],
                "repo": f"repo_val_{i % 2}",
            }
        )
    test_rows = [
        {"id": "te_0", "text": "urgent alert critical failure seen_0", "labels": ["pos"], "repo": "repo_0"},
        {"id": "te_1", "text": "routine status healthy ok seen_1", "labels": [], "repo": "repo_0"},
        {"id": "te_2", "text": "urgent alert critical failure unseen_2", "labels": ["pos"], "repo": "repo_new_1"},
        {"id": "te_3", "text": "routine status healthy ok unseen_3", "labels": [], "repo": "repo_new_2"},
    ]
    return (
        _write_jsonl(tmp_path / "train.jsonl", train_rows),
        _write_jsonl(tmp_path / "val.jsonl", val_rows),
        _write_jsonl(tmp_path / "test.jsonl", test_rows),
    )


def test_legacy_commands_removed_with_zero_aliases() -> None:
    parser = build_parser()
    sub_action = next(a for a in parser._actions if getattr(a, "dest", None) == "command")
    registered = set(sub_action.choices.keys())
    assert registered == {"train", "classify", "predict", "serve", "export", "bundle", "ledger", "recipe", "gate", "mcp"}
    for legacy in REMOVED_COMMANDS:
        assert legacy not in registered


@pytest.mark.parametrize("legacy", REMOVED_COMMANDS)
def test_removed_command_exits_2_without_alias(legacy: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([legacy, "--help"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err


def test_strict_config_rejects_unknown_top_level_and_classifier_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_top = _make_config(tmp_path, extra_top="\n[unknown_section]\nfoo = 1\n")
    rc = main(["train", "--config", str(bad_top), "--validate-only", "--json"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "unknown_section" in err

    bad_clf = _make_config(tmp_path, extra_clf="\nbogus_key = 42\n")
    rc2 = main(["train", "--config", str(bad_clf), "--validate-only", "--json"])
    assert rc2 == 2
    err2 = capsys.readouterr().err
    assert "bogus_key" in err2

    good = _make_config(tmp_path)
    rc3 = main(["train", "--config", str(good), "--validate-only", "--json"])
    assert rc3 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["classifiers"][0]["name"] == "demo"


def test_preflight_locked_test_sha_overlap_and_hygiene_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_config(tmp_path)
    tr, va, te = _make_grouped_dataset(tmp_path)

    # 1. SHA mismatch fails closed
    rc = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(tr),
            "--test",
            str(te),
            "--test-sha256",
            "00000000deadbeef",
            "--json",
        ]
    )
    assert rc == 2
    assert "SHA-256 mismatch" in capsys.readouterr().err

    # 2. Split overlap fails closed
    leaked_te = _write_jsonl(
        tmp_path / "leaked_test.jsonl",
        [{"id": "tr_0_0", "text": "unique text", "labels": ["pos"], "repo": "repo_x"}],
    )
    rc2 = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(tr),
            "--test",
            str(leaked_te),
            "--json",
        ]
    )
    assert rc2 == 2
    assert "overlap leakage" in capsys.readouterr().err

    # 3. Hygiene pattern fails closed
    rc3 = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(tr),
            "--hygiene-pattern",
            "urgent alert",
            "--json",
        ]
    )
    assert rc3 == 2
    assert "hygiene" in capsys.readouterr().err

    # 4. Label-word leakage fails closed
    leak_tr = _write_jsonl(
        tmp_path / "leak_train.jsonl",
        [
            {"id": "l1", "text": "this row literally says pos in text", "labels": ["pos"]},
            {"id": "l2", "text": "normal benign text", "labels": []},
        ],
    )
    rc4 = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(leak_tr),
            "--check-label-leakage",
            "--json",
        ]
    )
    assert rc4 == 2
    assert "label-word leakage" in capsys.readouterr().err


def test_grouped_oof_calibration_distill_single_shot_test_once_and_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gates_toml = """
[classifiers.demo.gates]
min_f1 = 0.0
min_zero_llm_rate = 0.0
max_latency_ms = 5000.0
max_artifact_bytes = 5000000
"""
    cfg = _make_config(tmp_path, extra_clf=gates_toml)
    tr, va, te = _make_grouped_dataset(tmp_path)
    test_sha = hashlib.sha256(te.read_bytes()).hexdigest()

    # Teacher OOF probabilities aligned with 20 train rows
    teacher_oof = {"oof": [0.92 if (i % 4) < 2 else 0.08 for i in range(20)]}
    teacher_path = tmp_path / "teacher_oof.json"
    teacher_path.write_text(json.dumps(teacher_oof), encoding="utf-8")

    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({"overall": {"micro_f1": 0.5, "roc_auc": 0.5}, "unseen": {"micro_f1": 0.4}}),
        encoding="utf-8",
    )
    marker = tmp_path / "test_once.started"

    rc = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(tr),
            "--val",
            str(va),
            "--test",
            str(te),
            "--test-sha256",
            test_sha[:16],
            "--group-by",
            "repo",
            "--folds",
            "5",
            "--distill-from",
            str(teacher_path),
            "--baseline",
            str(baseline_path),
            "--test-once-marker",
            str(marker),
            "--json",
        ]
    )
    assert rc == 0, capsys.readouterr().err
    out = json.loads(capsys.readouterr().out)
    assert out["preflight"]["test_hash_verified"] is True
    assert out["preflight"]["empty_input_guard_ok"] is True
    assert out["oof_calibration"]["winner_calibrator"] in ("platt", "temperature")
    assert out["oof_calibration"]["folds_used"] == 5
    assert out["oof_calibration"]["thr_rec"] <= out["oof_calibration"]["thr_bal"] <= out["oof_calibration"]["thr_prec"]
    assert out["distillation"]["selection_split"] == "val"
    assert out["distillation"]["trials_evaluated"] > 0
    assert "seen" in out["test_eval"]["seen_unseen"]
    assert "unseen" in out["test_eval"]["seen_unseen"]
    assert "overall_f1_delta" in out["test_eval"]["deltas"]
    assert out["test_eval"]["gates"]["passed"] is True
    assert marker.is_file()

    # Re-evaluating with same test_once marker fails closed
    rc_repeat = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--eval-only",
            "--test",
            str(te),
            "--test-once-marker",
            str(marker),
            "--json",
        ]
    )
    assert rc_repeat == 2
    assert "test_once" in capsys.readouterr().err


def test_declarative_promotion_gate_failure_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    impossible_gate = """
[classifiers.demo.gates]
max_artifact_bytes = 1
"""
    cfg = _make_config(tmp_path, extra_clf=impossible_gate)
    tr, _, te = _make_grouped_dataset(tmp_path)
    rc = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(tr),
            "--test",
            str(te),
            "--json",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["gates_passed"] is False
    assert out["test_eval"]["gates"]["passed"] is False


def test_train_augment_and_search_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _make_config(tmp_path)
    tr, va, _ = _make_grouped_dataset(tmp_path)
    rc = main(
        [
            "train",
            "--config",
            str(cfg),
            "--classifier",
            "demo",
            "--input",
            str(tr),
            "--val",
            str(va),
            "--augment",
            "--augment-dry-run",
            "--augment-count",
            "1",
            "--search",
            "--search-budget",
            "2",
            "--json",
        ]
    )
    assert rc == 0, capsys.readouterr().err
    out = json.loads(capsys.readouterr().out)
    assert "augmentation" in out
    assert out["search"]["trials_completed"] >= 1


def test_034_onnx_nits_default_eps_and_missing_onnxruntime_no_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Default ONNX parity eps is 2e-5
    assert ParityResult(True, "blas_linear", 1).eps == pytest.approx(2e-5)
    parser = build_parser()
    args = parser.parse_args(["bundle", "parity", "dummy-bundle"])
    assert args.eps == pytest.approx(2e-5)
    args_exp = parser.parse_args(["export", "--artifact", "a", "--output", "b"])
    assert args_exp.eps == pytest.approx(2e-5)

    # 2. Missing onnxruntime raises clean TranspositionError (no raw ModuleNotFoundError traceback)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    adapter = OnnxRuntimeAdapter("cpu")
    with pytest.raises(TranspositionError, match="onnxruntime is not installed"):
        adapter.logits(None, [0.1, 0.2])  # type: ignore[arg-type]
