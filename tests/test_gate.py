"""tests for hc gate calibrate (OOF-only) and hc gate verify (one-shot locked-test, overlap, parity, hygiene)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.gate import (
    GateSpec,
    GateSpecError,
    OneShotSentinelError,
    calibrate_oof,
    parse_gate_spec,
    verify_gate,
)
from hybrid_classifier.gate.calibrate import compute_selection_sha256, load_oof_table
from hybrid_classifier.recipes import run_recipe

onnxruntime = pytest.importorskip("onnxruntime")


def _write_splits(tmp_path: Path) -> tuple[Path, Path, str]:
    train_rows = []
    for g in range(5):
        for k in range(6):
            pos = k % 2 == 0
            train_rows.append(
                {
                    "id": f"tr-{g}-{k}",
                    "text": f"critical crash fault panic repo{g} idx{k}" if pos else f"minor doc typo comment repo{g} idx{k}",
                    "group": f"repo_{g}",
                    "label": 1 if pos else 0,
                }
            )
    test_rows = []
    for g in (0, 1, 9):  # repo_9 is unseen
        for k in range(4):
            pos = k % 2 == 0
            test_rows.append(
                {
                    "id": f"te-{g}-{k}",
                    "text": f"locked test crash panic repo{g} seq{k}" if pos else f"locked test doc nit repo{g} seq{k}",
                    "group": f"repo_{g}",
                    "label": 1 if pos else 0,
                }
            )
    tr = tmp_path / "train.jsonl"
    te = tmp_path / "test.jsonl"
    tr.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    te.write_text("\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8")
    te_sha = hashlib.sha256(te.read_bytes()).hexdigest()
    return tr, te, te_sha


def test_gate_spec_strict_validation() -> None:
    spec = parse_gate_spec(
        {
            "classifier": "bug_sev",
            "metric": "micro_f1",
            "recall_floor": 0.95,
            "worst_fold_recall_floor": 0.90,
            "fpr_guard": 0.40,
            "seed": 42,
        }
    )
    assert spec.classifier == "bug_sev"
    with pytest.raises(GateSpecError, match="unknown gate_spec keys"):
        parse_gate_spec({"classifier": "x", "bogus_key": 1})


def test_calibrate_oof_only_frozen_selection_and_determinism(tmp_path: Path) -> None:
    y = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    probs = [0.91, 0.12, 0.85, 0.20, 0.78, 0.15, 0.88, 0.25, 0.94, 0.10]
    folds = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    spec = GateSpec(classifier="demo_cls", metric="micro_f1", recall_floor=0.95, worst_fold_recall_floor=0.90, seed=42)

    s1 = calibrate_oof(y=y, probs=probs, folds=folds, spec=spec, output_dir=tmp_path / "run1")
    s2 = calibrate_oof(y=y, probs=probs, folds=folds, spec=spec, output_dir=tmp_path / "run2")

    assert s1.thr_hr <= s1.thr_bal
    assert s1.selection_sha256 == s2.selection_sha256
    sel = json.loads((tmp_path / "run1" / "selection.json").read_text(encoding="utf-8"))
    for key in (
        "classifier",
        "cycle",
        "seed",
        "recipe",
        "recipe_sha256",
        "selection_split",
        "winner",
        "thr_bal",
        "thr_hr",
        "gray_band",
        "locked_test_sha256",
        "test_read_during_selection",
        "allow_judge",
        "selection_sha256",
    ):
        assert key in sel
    assert sel["selection_split"] == "grouped_oof"
    assert sel["test_read_during_selection"] is False
    assert sel["allow_judge"] is False


def test_verify_promote_one_shot_and_failure_modes(tmp_path: Path) -> None:
    tr, te, te_sha = _write_splits(tmp_path)
    run_res = run_recipe("cpu-fast", train_path=tr, output_dir=tmp_path / "rec_out", classifier="demo_bug", locked_test_sha256=te_sha)
    assert run_res.selection_path is not None and run_res.bundle_dir is not None

    cand_probs = [0.95 if i % 2 == 0 else 0.05 for i in range(12)]
    champ_probs = [0.80 if i % 2 == 0 else 0.25 for i in range(12)]
    spec = GateSpec(
        classifier="demo_bug",
        metric="micro_f1",
        recall_floor=0.95,
        worst_fold_recall_floor=0.90,
        fpr_guard=0.50,
        locked_test_sha256=te_sha,
        min_bal_f1_delta=0.0,
        min_auc_delta=0.0,
        min_zero_llm_pct=50.0,
        max_hr_misses=0,
    )

    sentinel = tmp_path / "cycle1.started"
    verdict = verify_gate(
        selection_path=run_res.selection_path,
        test_path=te,
        train_path=tr,
        spec=spec,
        sentinel_path=sentinel,
        candidate_probs=cand_probs,
        champion_probs=champ_probs,
        bundle_dir=run_res.bundle_dir,
        allow_unsigned=True,
        output_path=tmp_path / "verdict.json",
    )
    assert verdict.verdict == "PROMOTE", verdict.failing_checks
    assert verdict.ok is True
    assert (tmp_path / "verdict.json").is_file()

    # Re-running with the same sentinel MUST fail closed
    with pytest.raises(OneShotSentinelError):
        verify_gate(
            selection_path=run_res.selection_path,
            test_path=te,
            train_path=tr,
            spec=spec,
            sentinel_path=sentinel,
            candidate_probs=cand_probs,
            bundle_dir=run_res.bundle_dir,
        )

    # Overlap detection -> PAUSED_FOR_DEBUG
    tr_overlap = tmp_path / "train_overlap.jsonl"
    tr_overlap.write_text(tr.read_text(encoding="utf-8") + te.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    v_ov = verify_gate(
        selection_path=run_res.selection_path,
        test_path=te,
        train_path=tr_overlap,
        spec=spec,
        sentinel_path=tmp_path / "s_ov.started",
        candidate_probs=cand_probs,
        bundle_dir=run_res.bundle_dir,
    )
    assert v_ov.verdict == "PAUSED_FOR_DEBUG"
    assert "zero_train_test_overlap" in v_ov.failing_checks

    # Tampered selection.json -> PAUSED_FOR_DEBUG
    bad_sel = tmp_path / "bad_selection.json"
    obj = json.loads(run_res.selection_path.read_text(encoding="utf-8"))
    obj["thr_bal"] = 0.99
    bad_sel.write_text(json.dumps(obj), encoding="utf-8")
    v_sel = verify_gate(
        selection_path=bad_sel,
        test_path=te,
        train_path=tr,
        spec=spec,
        sentinel_path=tmp_path / "s_sel.started",
        candidate_probs=cand_probs,
        bundle_dir=run_res.bundle_dir,
    )
    assert v_sel.verdict == "PAUSED_FOR_DEBUG"
    assert "selection_sha256" in v_sel.failing_checks

    # Bundle hygiene failure (local path leaked into bundle file) -> PAUSED_FOR_DEBUG
    (run_res.bundle_dir / "README.md").write_text("built at /home/user/secret\n", encoding="utf-8")
    v_hyg = verify_gate(
        selection_path=run_res.selection_path,
        test_path=te,
        train_path=tr,
        spec=spec,
        sentinel_path=tmp_path / "s_hyg.started",
        candidate_probs=cand_probs,
        bundle_dir=run_res.bundle_dir,
    )
    assert v_hyg.verdict == "PAUSED_FOR_DEBUG"
    assert "bundle_hygiene" in v_hyg.failing_checks


def test_cli_gate_calibrate_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tr, te, te_sha = _write_splits(tmp_path)
    run_res = run_recipe("cpu-fast", train_path=tr, output_dir=tmp_path / "rec", classifier="cli_cls", locked_test_sha256=te_sha)

    gate_spec_path = tmp_path / "gate_spec.json"
    gate_spec_path.write_text(
        json.dumps(
            {
                "classifier": "cli_cls",
                "metric": "micro_f1",
                "recall_floor": 0.95,
                "worst_fold_recall_floor": 0.90,
                "fpr_guard": 0.50,
                "locked_test_sha256": te_sha,
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    cal_out = tmp_path / "cal"
    assert (
        hc_main(
            [
                "gate",
                "calibrate",
                "--oof",
                str(run_res.oof_path),
                "--gate-spec",
                str(gate_spec_path),
                "--out",
                str(cal_out),
                "--json",
            ]
        )
        == 0
    )
    cal_payload = json.loads(capsys.readouterr().out)
    assert cal_payload["thr_hr"] <= cal_payload["thr_bal"]

    cand_p = tmp_path / "cand_probs.json"
    cand_p.write_text(json.dumps([0.95 if i % 2 == 0 else 0.05 for i in range(12)]), encoding="utf-8")

    sentinel = tmp_path / "cli_once.started"
    rc = hc_main(
        [
            "gate",
            "verify",
            "--selection",
            str(cal_out / "selection.json"),
            "--test",
            str(te),
            "--train",
            str(tr),
            "--candidate-probs",
            str(cand_p),
            "--gate-spec",
            str(gate_spec_path),
            "--sentinel",
            str(sentinel),
            "--bundle",
            str(run_res.bundle_dir),
            "--allow-unsigned",
            "--out",
            str(tmp_path / "cli_verdict.json"),
            "--json",
        ]
    )
    assert rc == 0
    v_payload = json.loads(capsys.readouterr().out)
    assert v_payload["verdict"] == "PROMOTE"

    # Second CLI invocation on same sentinel returns exit 2
    rc2 = hc_main(
        [
            "gate",
            "verify",
            "--selection",
            str(cal_out / "selection.json"),
            "--test",
            str(te),
            "--train",
            str(tr),
            "--candidate-probs",
            str(cand_p),
            "--gate-spec",
            str(gate_spec_path),
            "--sentinel",
            str(sentinel),
            "--bundle",
            str(run_res.bundle_dir),
            "--allow-unsigned",
            "--json",
        ]
    )
    assert rc2 == 2


def _encode_gate_label(pos: bool, encoding: str) -> dict[str, object]:
    if encoding == "y":
        return {"y": int(pos)}
    if encoding == "int":
        return {"label": int(pos)}
    if encoding == "string":
        return {"label": "zebra_issue" if pos else "alpha_normal"}
    if encoding == "array":
        return {"labels": ["malicious"] if pos else []}
    raise AssertionError(encoding)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("encoding", "oof_format", "expected"),
    [
        ("y", "jsonl", {"positive": 1, "negative": 0}),
        ("int", "json", {"positive": 1, "negative": 0}),
        ("string", "jsonl", {"positive": "zebra_issue", "negative": "alpha_normal"}),
        ("string", "json", {"positive": "zebra_issue", "negative": "alpha_normal"}),
        ("array", "jsonl", {"positive": "malicious", "negative": []}),
        ("array", "json", {"positive": "malicious", "negative": []}),
    ],
)
def test_gate_reads_binary_label_encodings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    encoding: str,
    oof_format: str,
    expected: dict[str, object],
) -> None:
    flags = [i % 2 == 0 for i in range(10)]
    encoded = [_encode_gate_label(pos, encoding) for pos in flags]
    probs = [0.9 if pos else 0.1 for pos in flags]
    folds = [i // 2 for i in range(10)]
    oof = tmp_path / f"oof.{oof_format}"
    if oof_format == "jsonl":
        _write_rows(oof, [{**enc, "prob": p, "fold": f} for enc, p, f in zip(encoded, probs, folds)])
    else:
        key = next(iter(encoded[0]))
        oof.write_text(json.dumps({key: [e[key] for e in encoded], "probs": probs, "folds": folds}), encoding="utf-8")

    extra: list[str] = []
    if encoding == "string":
        # Freeze a non-alphabetical positive class and verify that the test split reuses it.
        extra = ["--pos-label", "zebra_issue"]
    cal = tmp_path / "cal"
    assert hc_main(["gate", "calibrate", "--oof", str(oof), "--out", str(cal), "--json", *extra]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["label_mapping"] == expected
    assert selected["oof_metrics"]["balanced"]["tp"] == 5

    train = _write_rows(tmp_path / "train.jsonl", [{**encoded[i], "text": f"train {i}"} for i in range(10)])
    test = _write_rows(tmp_path / "test.jsonl", [{**encoded[i], "text": f"test {i}"} for i in range(10)])
    verdict = verify_gate(
        selection_path=cal / "selection.json",
        test_path=test,
        train_path=train,
        spec=GateSpec(recall_floor=0.9, require_onnx_parity=False, require_hygiene=False),
        sentinel_path=tmp_path / "once",
        candidate_probs=probs,
    )
    assert verdict.verdict == "PROMOTE", verdict.failing_checks
    assert verdict.to_dict()["label_mapping"] == expected


@pytest.mark.parametrize(
    "bad",
    [
        [{"y": 0}, {"y": 0}],
        [{"label": 1}, {"label": 1}],
        [{"label": "only_class"}, {"label": "only_class"}],
        [{"labels": []}, {"labels": []}],
        [{"labels": ["malicious"]}, {"labels": ["malicious"]}],
        [{}, {}],
        [{"y": None}, {"y": None}],
        [],
    ],
)
def test_gate_refuses_single_class_or_unlabeled_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad: list[dict[str, object]]
) -> None:
    oof = _write_rows(
        tmp_path / "bad.jsonl",
        [{**row, "prob": 0.5, "fold": i} for i, row in enumerate(bad)],
    )
    cal = tmp_path / "bad-cal"
    assert hc_main(["gate", "calibrate", "--oof", str(oof), "--out", str(cal), "--json"]) != 0
    captured = capsys.readouterr()
    assert "error" in json.loads(captured.out or captured.err)
    assert not (cal / "selection.json").exists()

    good = _write_rows(
        tmp_path / "good.jsonl",
        [
            {"text": f"good {i}", "y": int(i % 2 == 0), "prob": 0.9 if i % 2 == 0 else 0.1, "fold": i}
            for i in range(4)
        ],
    )
    assert hc_main(["gate", "calibrate", "--oof", str(good), "--out", str(tmp_path / "good-cal"), "--json"]) == 0
    capsys.readouterr()
    bad_train = _write_rows(tmp_path / "bad-train.jsonl", [{**row, "text": f"bad {i}"} for i, row in enumerate(bad)])
    probs = tmp_path / "probs.json"
    probs.write_text(json.dumps([0.9, 0.1, 0.9, 0.1]), encoding="utf-8")
    verdict_path = tmp_path / "verdict.json"
    rc = hc_main(
        [
            "gate", "verify",
            "--selection", str(tmp_path / "good-cal" / "selection.json"),
            "--test", str(good),
            "--train", str(bad_train),
            "--candidate-probs", str(probs),
            "--sentinel", str(tmp_path / "once"),
            "--out", str(verdict_path),
            "--json",
        ]
    )
    assert rc != 0
    captured = capsys.readouterr()
    assert "training" in json.loads(captured.out or captured.err)["error"]
    assert not verdict_path.exists()


@pytest.mark.parametrize("value", [0, 1])
def test_direct_calibration_and_legacy_selection_refuse_single_class(tmp_path: Path, value: int) -> None:
    with pytest.raises(ValueError, match="only one class"):
        calibrate_oof(y=[value] * 4, probs=[0.1, 0.2, 0.3, 0.4], folds=[0, 1, 0, 1], spec=GateSpec())
    oof_json = tmp_path / "oof.json"
    oof_json.write_text(json.dumps({"y": [value] * 4, "probs": [0.1] * 4, "folds": [0, 1, 0, 1]}), encoding="utf-8")
    with pytest.raises(GateSpecError, match="only one class"):
        load_oof_table(oof_json)
    oof_json.write_text(json.dumps({"probs": [0.1], "folds": [0]}), encoding="utf-8")
    with pytest.raises(GateSpecError, match="unlabeled"):
        load_oof_table(oof_json)

    # A selection frozen before this check existed must not be promoted.
    selected = calibrate_oof(y=[1, 0, 1, 0], probs=[0.9, 0.1, 0.8, 0.2], folds=[0, 0, 1, 1], spec=GateSpec())
    payload = selected.to_dict()
    payload.pop("selection_sha256")
    payload.pop("label_mapping", None)
    for name in ("balanced", "high_recall"):
        payload["oof_metrics"][name].update({"tp": 0 if value == 0 else 4, "fn": 0, "tn": 4 if value == 0 else 0, "fp": 0})
    payload["selection_sha256"] = compute_selection_sha256(payload)
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(payload), encoding="utf-8")
    rows = _write_rows(tmp_path / "rows.jsonl", [{"text": "a", "y": 1}, {"text": "b", "y": 0}])
    test = _write_rows(tmp_path / "test.jsonl", [{"text": "c", "y": 1}, {"text": "d", "y": 0}])
    with pytest.raises(ValueError, match="OOF dataset recorded in selection.json contains only one class"):
        verify_gate(
            selection_path=legacy,
            test_path=test,
            train_path=rows,
            spec=GateSpec(),
            sentinel_path=tmp_path / "once",
            candidate_probs=[0.9, 0.1],
        )
