"""Regression tests for hc 0.4.1 workflow fixes (13 items)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle, resolve_artifact_from_ledger
from hybrid_classifier.cli.main import _load_jsonl_items, main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.features.adapter import DictSignalAdapter
from hybrid_classifier.ledger.eval_suite import run_eval_suite
from hybrid_classifier.ledger.runner import run_ledger_waves
from hybrid_classifier.ledger.shadow import evaluate_shadow_telemetry
from hybrid_classifier.ledger.store import (
    LEDGER_TABLE_END,
    LEDGER_TABLE_START,
    ledger_status,
    record_wave,
)
from hybrid_classifier.loop.curate import rows_from_records
from hybrid_classifier.runtime.catalog import ClassifierCatalog


def _write_binary_config(
    cfg_path: Path,
    art_dir: str,
    state_dir: str,
    *,
    classifier: str = "demo_clf",
    label: str = "positive_case",
    feature_adapter: str | None = None,
    min_f1: float | None = None,
) -> None:
    lines = [
        "[runtime]",
        f'artifact_dir = "{art_dir}"',
        f'state_dir = "{state_dir}"',
        "",
        f"[classifiers.{classifier}]",
        'task = "binary"',
        f'labels = ["{label}"]',
        'default_profile = "balanced"',
        "",
        f"[classifiers.{classifier}.encoder]",
        'type = "hash_projection"',
        "dims = 64",
        "",
        f"[classifiers.{classifier}.head]",
        'type = "linear_logistic"',
        "epochs = 40",
        "learning_rate = 0.2",
        "",
        f"[classifiers.{classifier}.profiles.balanced]",
        "low = 0.35",
        "high = 0.65",
    ]
    if feature_adapter:
        lines.extend([
            "",
            f"[classifiers.{classifier}.features]",
            f'adapter = "{feature_adapter}"',
        ])
    if min_f1 is not None:
        lines.extend([
            "",
            f"[classifiers.{classifier}.gates]",
            f"min_f1 = {min_f1}",
        ])
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _make_split_rows(prefix: str, count_per_class: int = 8, *, pos_label: str = "positive_case") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(count_per_class):
        rows.append({
            "id": f"{prefix}_p{i}",
            "text": f"alpha strong positive indicator token_{prefix}_{i}",
            "labels": [pos_label],
            "group": f"grp_p{i % 4}",
        })
        rows.append({
            "id": f"{prefix}_n{i}",
            "text": f"omega neutral negative background token_{prefix}_{i}",
            "labels": [],
            "group": f"grp_n{i % 4}",
        })
    return rows


def test_p0_1_and_p0_2_ledger_run_maps_flags_and_train_json_emits_wave_fields(tmp_path: Path) -> None:
    cfg_path = tmp_path / "hc.toml"
    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    _write_binary_config(cfg_path, art_dir.as_posix(), state_dir.as_posix())

    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    test_p = tmp_path / "test.jsonl"
    _write_jsonl(train_p, _make_split_rows("tr", 10))
    _write_jsonl(val_p, _make_split_rows("va", 6))
    _write_jsonl(test_p, _make_split_rows("te", 6))

    baseline_p = tmp_path / "baseline.json"
    baseline_p.write_text(json.dumps({"overall": {"micro_f1": 0.40}}) + "\n", encoding="utf-8")

    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(
        json.dumps({
            "schema": "hc-loops-ledger/1",
            "loops": {
                "demo_clf": {
                    "rollout_state": "shadow_pending",
                    "run": {
                        "config": "hc.toml",
                        "train_data": "train.jsonl",
                        "val_data": "val.jsonl",
                        "test_data": "test.jsonl",
                        "baseline": "baseline.json",
                        "seed": 42,
                    },
                }
            },
        }) + "\n",
        encoding="utf-8",
    )

    exp_dir = tmp_path / "exported_bundles"
    rc, result = run_ledger_waves(
        ledger_p,
        classifier="demo_clf",
        auto_export=True,
        export_dir=exp_dir,
        export_format="linear",
        export_license="Apache-2.0",
    )
    assert rc == 0, json.dumps(result, indent=2)
    assert len(result["waves_run"]) == 1
    step = result["waves_run"][0]
    rec = step["record"]
    assert rec["promoted"] is True
    assert rec["stat_block"]["heldout_score"] is not None
    assert rec["stat_block"]["delta_vs_baseline"] is not None
    assert rec["stat_block"]["delta_vs_baseline"] != 0.001
    assert step["export"] is not None
    assert (exp_dir / "demo_clf" / "manifest.json").is_file()

    saved = json.loads(ledger_p.read_text(encoding="utf-8"))
    champ = saved["loops"]["demo_clf"]["champion"]
    assert champ["artifact_dir"] is not None
    assert Path(champ["artifact_dir"]).is_dir()


def test_p0_3_failed_gate_and_refused_test_once_marker_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "hc.toml"
    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    # Impossible gate min_f1=1.01 guarantees gate failure
    _write_binary_config(cfg_path, art_dir.as_posix(), state_dir.as_posix(), min_f1=0.999)

    train_p = tmp_path / "train.jsonl"
    test_p = tmp_path / "test.jsonl"
    _write_jsonl(train_p, _make_split_rows("tr", 8))
    te_rows = _make_split_rows("te", 6)
    te_rows[0]["labels"] = []
    _write_jsonl(test_p, te_rows)
    marker = tmp_path / "once.marker"

    rc = main([
        "train",
        "--config", str(cfg_path),
        "--classifier", "demo_clf",
        "--input", str(train_p),
        "--test", str(test_p),
        "--test-once-marker", str(marker),
        "--json",
    ])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["gates_passed"] is False
    assert out["promoted"] is False
    assert out["artifact_dir"] is None
    assert len(out["gate_failures"]) >= 1

    # current must NOT exist and promotions.json must NOT contain v0001
    clf_art_root = art_dir / "demo_clf"
    assert not (clf_art_root / "current").exists()
    v1_manifest = json.loads((clf_art_root / "v0001" / "manifest.json").read_text(encoding="utf-8"))
    assert v1_manifest["status"] == "rejected"
    if (clf_art_root / "promotions.json").is_file():
        prom_state = json.loads((clf_art_root / "promotions.json").read_text(encoding="utf-8"))
        assert "v0001" not in prom_state.get("history", [])

    # Re-running with the same --test-once-marker must fail closed BEFORE training or writing v0002
    rc2 = main([
        "train",
        "--config", str(cfg_path),
        "--classifier", "demo_clf",
        "--input", str(train_p),
        "--test", str(test_p),
        "--test-once-marker", str(marker),
        "--json",
    ])
    assert rc2 == 2
    _ = capsys.readouterr()
    assert not (clf_art_root / "v0002").exists()
    assert not (clf_art_root / "current").exists()


def test_p0_4_top_level_signals_loaded_into_metadata(tmp_path: Path) -> None:
    jsonl_p = tmp_path / "signals.jsonl"
    rows = [
        {
            "id": "r1",
            "text": "sample item",
            "signals": {"sig_alpha": 3, "sig_beta": True, "shared_key": "from_signals"},
            "metadata": {"shared_key": "from_metadata"},
            "labels": ["positive_case"],
        }
    ]
    _write_jsonl(jsonl_p, rows)

    items, _ = _load_jsonl_items(jsonl_p)
    assert items[0].metadata["sig_alpha"] == 3
    assert items[0].metadata["sig_beta"] is True
    assert items[0].metadata["shared_key"] == "from_metadata"

    adapter = DictSignalAdapter()
    adapted = adapter.adapt_items(items)
    assert "sig.sig_alpha=3" in adapted[0].text
    assert "sig.sig_beta=True" in adapted[0].text

    curated = rows_from_records(rows)
    assert curated[0].item.metadata["sig_alpha"] == 3
    assert curated[0].item.metadata["shared_key"] == "from_metadata"


def test_p0_5_ledger_shadow_fails_closed_on_unlabeled_log(tmp_path: Path) -> None:
    shadow_p = tmp_path / "unlabeled_shadow.jsonl"
    _write_jsonl(shadow_p, [
        {"classifier": "demo_clf", "classifier_pred": "pos", "confidence": 0.9, "latency_ms": 1.2},
        {"classifier": "demo_clf", "classifier_pred": "neg", "confidence": 0.8, "latency_ms": 1.5},
    ])
    report = evaluate_shadow_telemetry(shadow_p, classifier="demo_clf")
    assert report["n_samples"] == 2
    assert report["n_labeled"] == 0
    assert report["promote_ready"] is False
    assert any("min_labeled" in g for g in report["failed_gates"])


def test_p0_6_ledger_record_preserves_narrative_markdown(tmp_path: Path) -> None:
    ledger_p = tmp_path / "ledger.json"
    md_p = tmp_path / "ledger.md"
    narrative = "# Engineering Notes\n\nLong narrative prose from previous cycles that must never be clobbered.\n"
    md_p.write_text(narrative, encoding="utf-8")

    record_wave(
        ledger_p,
        "demo_clf",
        wave={
            "cycle_id": "cycle_1",
            "heldout_score": 0.82,
            "delta_vs_baseline": 0.05,
            "gates_passed": True,
        },
    )
    updated1 = md_p.read_text(encoding="utf-8")
    assert narrative in updated1
    assert LEDGER_TABLE_START in updated1
    assert LEDGER_TABLE_END in updated1
    assert "cycle_1" in updated1
    assert (tmp_path / "ledger.md.bak").read_text(encoding="utf-8") == narrative

    # Second record updates managed block in place without duplicating narrative or markers
    record_wave(
        ledger_p,
        "demo_clf",
        wave={
            "cycle_id": "cycle_2",
            "heldout_score": 0.88,
            "delta_vs_baseline": 0.06,
            "gates_passed": True,
        },
    )
    updated2 = md_p.read_text(encoding="utf-8")
    assert updated2.count(narrative) == 1
    assert updated2.count(LEDGER_TABLE_START) == 1
    assert updated2.count(LEDGER_TABLE_END) == 1
    assert "cycle_2" in updated2


def test_p1_7_and_p1_11_status_and_export_resolve_best_paths_and_truthful_holdout(tmp_path: Path) -> None:
    cfg_path = tmp_path / "hc.toml"
    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    _write_binary_config(cfg_path, art_dir.as_posix(), state_dir.as_posix())

    cfg = load_config(cfg_path)
    cat = ClassifierCatalog(cfg)
    items, gold = _load_jsonl_items(tmp_path / "tr.jsonl") if False else ([], [])
    tr_p = tmp_path / "tr.jsonl"
    _write_jsonl(tr_p, _make_split_rows("tr", 8))
    items, gold = _load_jsonl_items(tr_p)
    ver = cat.train("demo_clf", items, gold)
    vdir = art_dir / "demo_clf" / ver

    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(
        json.dumps({
            "schema": "hc-loops-ledger/1",
            "loops": {
                "clf_best_art": {
                    "status": "shadow_pending",
                    "best": {
                        "artifact_path": str(vdir),
                        "cycle": "cycle3_cpu",
                        "test_micro_f1": 0.8408,
                        "test_precision": 0.7357,
                        "test_recall": 0.9810,
                        "test_roc_auc": 0.8362,
                    },
                },
                "clf_best_cand": {
                    "status": "shadow_pending",
                    "best": {
                        "candidate_path": str(vdir),
                        "cycle": "cycle9_gpu",
                        "test_micro_f1": 0.7114,
                    },
                },
            },
        }) + "\n",
        encoding="utf-8",
    )

    st = ledger_status(ledger_p)
    by_name = {row["classifier"]: row for row in st["classifiers"]}
    assert by_name["clf_best_art"]["champion"]["artifact_dir"] == str(vdir)
    assert by_name["clf_best_art"]["champion"]["cycle_id"] == "cycle3_cpu"
    assert by_name["clf_best_art"]["stat_block"]["heldout_score"] == pytest.approx(0.8408)
    assert by_name["clf_best_cand"]["champion"]["artifact_dir"] == str(vdir)
    assert by_name["clf_best_cand"]["champion"]["cycle_id"] == "cycle9_gpu"

    resolved_dir, stat_overrides, cycle_id = resolve_artifact_from_ledger(ledger_p, "clf_best_art")
    assert resolved_dir == vdir
    assert cycle_id == "cycle3_cpu"
    assert stat_overrides is not None
    assert stat_overrides["eval_split"] == "test_holdout"
    assert stat_overrides["label_source"] == "gold"
    assert stat_overrides["metrics"]["micro_f1"] == pytest.approx(0.8408)

    resolved_cand, _, _ = resolve_artifact_from_ledger(ledger_p, "clf_best_cand")
    assert resolved_cand == vdir

    out_bundle = tmp_path / "bundle_out"
    exp = export_standalone_bundle(
        resolved_dir,
        out_bundle,
        target="cpu",
        license_id="Apache-2.0",
        export_format="linear",
        stat_block=stat_overrides,
        cycle_id=cycle_id,
        verify=True,
    )
    assert exp.verification["truthful_holdout"] is True
    manifest = json.loads((out_bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stat_block"]["eval_split"] == "test_holdout"
    assert manifest["stat_block"]["label_source"] == "gold"
    assert manifest["stat_block"]["metrics"]["micro_f1"] == pytest.approx(0.8408)


def test_p1_8_and_p1_9_eval_suite_singular_label_and_pack_cwd(tmp_path: Path) -> None:
    pack_dir = tmp_path / "nested_pack"
    pack_dir.mkdir()
    cfg_path = pack_dir / "pack.toml"
    # Relative artifact_dir and state_dir resolved against pack cwd
    _write_binary_config(cfg_path, "rel_artifacts", "rel_state", classifier="bin_clf", label="target_issue")

    tr_p = pack_dir / "train.jsonl"
    _write_jsonl(tr_p, _make_split_rows("tr", 10, pos_label="target_issue"))
    prev_cwd = Path.cwd()
    os.chdir(str(pack_dir))
    try:
        cfg = load_config(cfg_path)
        cat = ClassifierCatalog(cfg)
        items, gold = _load_jsonl_items(tr_p)
        cat.train("bin_clf", items, gold)
    finally:
        os.chdir(str(prev_cwd))

    # Create two identical eval files: one with "labels": [] and one with singular "label": "non_target"
    val_labels_p = pack_dir / "val_labels.jsonl"
    val_singular_p = pack_dir / "val_singular.jsonl"
    rows_labels = []
    rows_singular = []
    for i in range(6):
        rows_labels.append({"id": f"p{i}", "text": f"alpha strong positive indicator token_tr_{i}", "labels": ["target_issue"]})
        rows_singular.append({"id": f"p{i}", "text": f"alpha strong positive indicator token_tr_{i}", "label": "target_issue"})
        rows_labels.append({"id": f"n{i}", "text": f"omega neutral negative background token_tr_{i}", "labels": []})
        rows_singular.append({"id": f"n{i}", "text": f"omega neutral negative background token_tr_{i}", "label": "non_target"})
    _write_jsonl(val_labels_p, rows_labels)
    _write_jsonl(val_singular_p, rows_singular)

    suite_p = tmp_path / "suite.toml"
    suite_p.write_text(
        f"""
name = "cwd_and_singular_label_suite"

[[packs]]
name = "list_labels"
cwd = "{pack_dir.as_posix()}"
config = "pack.toml"
classifier = "bin_clf"
input = "val_labels.jsonl"
profile = "balanced"
baseline_metrics = {{ micro_f1 = 0.5 }}

[[packs]]
name = "singular_label"
cwd = "{pack_dir.as_posix()}"
config = "pack.toml"
classifier = "bin_clf"
input = "val_singular.jsonl"
profile = "balanced"
baseline_metrics = {{ micro_f1 = 0.5 }}
""".strip() + "\n",
        encoding="utf-8",
    )

    # Run from a different working directory than pack_dir
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    os.chdir(str(other_dir))
    try:
        report = run_eval_suite(suite_p)
    finally:
        os.chdir(str(prev_cwd))

    assert report["ok"] is True, report
    by_name = {p["name"]: p for p in report["packs"]}
    assert by_name["singular_label"]["candidate_metrics"]["micro_f1"] == pytest.approx(
        by_name["list_labels"]["candidate_metrics"]["micro_f1"]
    )


def test_p1_10_and_12_hc_runtime_version_and_parity_json_flags(tmp_path: Path) -> None:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "runtime_pkg" / "src"), str(repo_root / "src")])

    # #10: hc-runtime --version
    proc_ver = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_ver.returncode == 0
    assert "hc-runtime " in (proc_ver.stdout + proc_ver.stderr)

    # Build a small bundle to test #12: hc-runtime parity --json and --format md
    cfg_path = tmp_path / "hc.toml"
    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    _write_binary_config(cfg_path, art_dir.as_posix(), state_dir.as_posix())
    tr_p = tmp_path / "tr.jsonl"
    _write_jsonl(tr_p, _make_split_rows("tr", 8))
    cfg = load_config(cfg_path)
    cat = ClassifierCatalog(cfg)
    items, gold = _load_jsonl_items(tr_p)
    ver = cat.train("demo_clf", items, gold)

    bundle_dir = tmp_path / "rt_bundle"
    export_standalone_bundle(art_dir / "demo_clf" / ver, bundle_dir, target="cpu", license_id="Apache-2.0", export_format="linear", verify=True)

    proc_parity_json = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "parity", str(bundle_dir), "--allow-unsigned", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_parity_json.returncode == 0, proc_parity_json.stderr
    parsed_parity = json.loads(proc_parity_json.stdout)
    assert parsed_parity["ok"] is True

    proc_parity_md = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "parity", str(bundle_dir), "--allow-unsigned", "--format", "md"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_parity_md.returncode == 0, proc_parity_md.stderr
    assert "# hc-runtime parity" in proc_parity_md.stdout

    proc_verify_json = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "verify", str(bundle_dir), "--allow-unsigned", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc_verify_json.returncode == 0, proc_verify_json.stderr
    assert json.loads(proc_verify_json.stdout)["ok"] is True


def test_13_ledger_record_preserves_stronger_gpu_champion_over_weaker_cpu_fallback(tmp_path: Path) -> None:
    ledger_p = tmp_path / "ledger.json"

    # First record a strong overall GPU champion (0.92)
    r1 = record_wave(
        ledger_p,
        "demo_clf",
        wave={
            "cycle_id": "gpu_cycle_1",
            "artifact_dir": "/tmp/gpu_v1",
            "heldout_score": 0.92,
            "delta_vs_baseline": 0.08,
            "hardware_target": "gpu-fp16",
            "gates_passed": True,
        },
        write_markdown=False,
    )
    assert r1["promoted"] is True
    assert r1["overall_champion_preserved"] is False

    # Now record a weaker CPU fallback wave (0.85, positive delta vs prior CPU baseline)
    r2 = record_wave(
        ledger_p,
        "demo_clf",
        wave={
            "cycle_id": "cpu_fallback_1",
            "artifact_dir": "/tmp/cpu_v1",
            "heldout_score": 0.85,
            "delta_vs_baseline": 0.03,
            "hardware_target": "cpu-fp32",
            "gates_passed": True,
        },
        write_markdown=False,
    )
    assert r2["overall_champion_preserved"] is True
    assert r2["cpu_fallback_updated"] is True
    assert r2["promoted"] is True

    saved = json.loads(ledger_p.read_text(encoding="utf-8"))
    entry = saved["loops"]["demo_clf"]
    assert entry["champion"]["cycle_id"] == "gpu_cycle_1"
    assert entry["champion"]["heldout_score"] == pytest.approx(0.92)
    assert entry["stat_block"]["heldout_score"] == pytest.approx(0.92)
    assert entry["cpu_fallback"]["cycle_id"] == "cpu_fallback_1"
    assert entry["cpu_fallback"]["heldout_score"] == pytest.approx(0.85)

    # Recording an even weaker CPU wave (0.80) preserves BOTH GPU champion and stronger CPU fallback
    r3 = record_wave(
        ledger_p,
        "demo_clf",
        wave={
            "cycle_id": "cpu_fallback_weaker",
            "artifact_dir": "/tmp/cpu_v0",
            "heldout_score": 0.80,
            "delta_vs_baseline": 0.01,
            "hardware_target": "cpu-fp32",
            "gates_passed": True,
        },
        write_markdown=False,
    )
    assert r3["overall_champion_preserved"] is True
    assert r3["cpu_fallback_updated"] is False
    assert r3["promoted"] is False
    saved2 = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert saved2["loops"]["demo_clf"]["champion"]["cycle_id"] == "gpu_cycle_1"
    assert saved2["loops"]["demo_clf"]["cpu_fallback"]["cycle_id"] == "cpu_fallback_1"


def test_redogfood_1_legacy_artifact_skips_top_level_signals_while_new_artifact_opts_in(
    tmp_path: Path,
) -> None:
    """legacy artifacts without include_top_level_signals skip top-level signal merging."""
    from hybrid_classifier.cli.main import _load_jsonl_items, main as hc_main
    from hybrid_classifier.config.loader import load_config
    from hybrid_classifier.ledger.eval_suite import run_eval_suite
    from hybrid_classifier.runtime.artifacts import compute_manifest_sha256
    from hybrid_classifier.runtime.catalog import ClassifierCatalog

    cfg_path = tmp_path / "hc.toml"
    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{art_dir.as_posix()}"
state_dir = "{state_dir.as_posix()}"

[classifiers.sig_compat]
task = "binary"
labels = ["pos"]
default_profile = "balanced"
active_profiles = ["balanced"]

[classifiers.sig_compat.encoder]
type = "hash_projection"
encoder_id = "hash-proj-64"
revision = "1"
dims = 64

[classifiers.sig_compat.features]
type = "dict_signals"
signal_keys = ["s1", "s2"]
include_text = true
signal_prefix = "sig"

[classifiers.sig_compat.head]
type = "linear_logistic"
learning_rate = 0.2
epochs = 40
l2 = 0.001

[classifiers.sig_compat.profiles.balanced]
preset = "balanced"
low = 0.5
high = 0.5
gray_fallback = "undecided"
preferred_error = "equal"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    rows = []
    for i in range(20):
        pos = i % 2 == 0
        rows.append(
            json.dumps(
                {
                    "id": f"r{i}",
                    "text": "alpha positive item" if pos else "beta negative item",
                    "labels": ["pos"] if pos else [],
                    "signals": {"s1": 10.0 if pos else -10.0, "s2": 5.0 if pos else -5.0},
                }
            )
        )
    train_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    # Flip signals vs text on eval so merging vs skipping top-level signals yields distinct scores.
    eval_rows = [
        json.dumps(
            {
                "id": "e0",
                "text": "alpha positive item",
                "labels": ["pos"],
                "signals": {"s1": -10.0, "s2": -5.0},
            }
        ),
        json.dumps(
            {
                "id": "e1",
                "text": "beta negative item",
                "labels": [],
                "signals": {"s1": 10.0, "s2": 5.0},
            }
        ),
    ]
    eval_p.write_text("\n".join(eval_rows) + "\n", encoding="utf-8")

    # Train a new artifact via hc train: manifest must record include_top_level_signals = True.
    rc = hc_main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--classifier",
            "sig_compat",
            "--input",
            str(train_p),
            "--json",
        ]
    )
    assert rc == 0

    cfg = load_config(cfg_path)
    catalog = ClassifierCatalog(cfg)
    assert catalog.artifact_includes_top_level_signals("sig_compat") is True

    # Score with newly trained artifact (merges top-level signals).
    items_with_sig, _ = _load_jsonl_items(eval_p, include_top_level_signals=True)
    assert "s1" in items_with_sig[0].metadata
    preds_new = catalog.predict("sig_compat", items_with_sig, profiles=("balanced",), allow_judge=False)

    # Simulate a legacy artifact by removing include_top_level_signals from manifest.json.
    manifest_p = art_dir / "sig_compat" / "v0001" / "manifest.json"
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert man.pop("include_top_level_signals") is True
    man["manifest_sha256"] = compute_manifest_sha256(man)
    manifest_p.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    catalog_legacy = ClassifierCatalog(cfg)
    assert catalog_legacy.artifact_includes_top_level_signals("sig_compat") is False

    # Verify eval-suite respects legacy opt-out (does NOT merge top-level signals).
    items_no_sig, _ = _load_jsonl_items(eval_p, include_top_level_signals=False)
    assert "s1" not in items_no_sig[0].metadata
    preds_no_sig = catalog_legacy.predict("sig_compat", items_no_sig, profiles=("balanced",), allow_judge=False)
    assert preds_new[0].scores["pos"] != pytest.approx(preds_no_sig[0].scores["pos"])

    suite_p = tmp_path / "suite.toml"
    suite_p.write_text(
        f"""
name = "legacy-signal-compat"
max_regression = 0.0

[[packs]]
name = "legacy_pack"
cwd = "{tmp_path.as_posix()}"
config = "hc.toml"
classifier = "sig_compat"
profile = "balanced"
input = "{eval_p.as_posix()}"
[packs.baseline_metrics]
micro_f1 = 0.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    suite_res = run_eval_suite(suite_p)
    assert suite_res["passed"] == 1
    # Because eval rows have flipped signals vs text, skipping signals scores higher than merging them.
    assert suite_res["packs"][0]["candidate_metrics"]["micro_f1"] >= 0.5


def _make_linear_artifact(base: Path, *, classifier: str = "demo_clf") -> Path:
    base.mkdir(parents=True, exist_ok=True)
    cfg_path = base / "hc.toml"
    art_dir = base / "artifacts"
    state_dir = base / "state"
    _write_binary_config(cfg_path, art_dir.as_posix(), state_dir.as_posix(), classifier=classifier)
    cfg = load_config(cfg_path)
    cat = ClassifierCatalog(cfg)
    tr_p = base / "tr.jsonl"
    _write_jsonl(tr_p, _make_split_rows("tr", 8))
    items, gold = _load_jsonl_items(tr_p)
    ver = cat.train(classifier, items, gold)
    return art_dir / classifier / ver


def test_redogfood_2_from_ledger_extracts_n_samples_routing_rates_and_multitrack(
    tmp_path: Path,
) -> None:
    """From-ledger export must populate n_samples, truthful routing_rates, and multi-track held-out metrics."""
    art_a = _make_linear_artifact(tmp_path / "art_a", classifier="track_conf_clf")
    art_b = _make_linear_artifact(tmp_path / "art_b", classifier="multitrack_clf")
    sha_a = "a" * 64
    sha_b = "b" * 64

    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(
        json.dumps(
            {
                "schema": "hc-loops-ledger/1",
                "loops": {
                    "track_conf_clf": {
                        "status": "shadow_pending",
                        "best": {
                            "artifact_path": str(art_a),
                            "cycle": "cycle_3b",
                            "test_micro_f1": 0.8408,
                            "test_precision": 0.7357,
                            "test_recall": 0.981,
                            "test_roc_auc": 0.8362,
                            "gray_zone_rate": 0.0,
                        },
                        "cycles": [
                            {
                                "cycle": "cycle_3b",
                                "confusion": {"tp": 103, "fp": 37, "tn": 4, "fn": 2},
                                "splits_sha256": {"test": sha_a},
                                "gray_zone_rate": 0.0,
                            }
                        ],
                    },
                    "multitrack_clf": {
                        "status": "shadow_pending",
                        "best": {
                            "candidate_path": str(art_b),
                            "cycle": "cycle_9",
                            "eval_gold_150_micro_f1": 0.7114,
                            "legacy_seed_micro_f1": 0.4108,
                        },
                        "cycles": [
                            {
                                "cycle": "cycle_9",
                                "eval_tracks": {
                                    "heldout_gold_150": {
                                        "micro_f1": 0.7114,
                                        "macro_f1": 0.5977,
                                        "precision": 0.7067,
                                        "recall": 0.7162,
                                        "gray_pct": 0.1867,
                                        "gray_items": "28/150",
                                    }
                                },
                                "splits": {
                                    "heldout_gold_150": {"n": 150, "sha256": sha_b},
                                },
                            }
                        ],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    dir_a, sb_a, cid_a = resolve_artifact_from_ledger(ledger_p, "track_conf_clf")
    exp_a = export_standalone_bundle(
        dir_a, tmp_path / "bundle_a", target="cpu", license_id="Apache-2.0", export_format="linear", stat_block=sb_a, cycle_id=cid_a, verify=True
    )
    assert exp_a.verification["truthful_holdout"] is True
    man_a = json.loads((tmp_path / "bundle_a" / "manifest.json").read_text(encoding="utf-8"))
    assert man_a["stat_block"]["n_samples"] == 146
    assert man_a["stat_block"]["eval_set_digest"] == f"sha256:{sha_a}"
    assert man_a["stat_block"]["routing_rates"]["accept"] == pytest.approx(140 / 146, abs=1e-5)
    assert man_a["stat_block"]["routing_rates"]["gray"] == pytest.approx(0.0)
    assert man_a["stat_block"]["routing_rates"]["reject"] == pytest.approx(6 / 146, abs=1e-5)

    dir_b, sb_b, cid_b = resolve_artifact_from_ledger(ledger_p, "multitrack_clf")
    exp_b = export_standalone_bundle(
        dir_b, tmp_path / "bundle_b", target="cpu", license_id="Apache-2.0", export_format="linear", stat_block=sb_b, cycle_id=cid_b, verify=True
    )
    assert exp_b.verification["truthful_holdout"] is True
    man_b = json.loads((tmp_path / "bundle_b" / "manifest.json").read_text(encoding="utf-8"))
    assert man_b["stat_block"]["label_source"] == "gold"
    assert man_b["stat_block"]["eval_split"] == "test_holdout"
    assert man_b["stat_block"]["n_samples"] == 150
    assert man_b["stat_block"]["eval_set_digest"] == f"sha256:{sha_b}"
    assert man_b["stat_block"]["metrics"]["micro_f1"] == pytest.approx(0.7114)
    assert man_b["stat_block"]["routing_rates"]["gray"] == pytest.approx(0.1867)


def test_redogfood_3_ledger_run_auto_export_writes_truthful_holdout_stats(
    tmp_path: Path,
) -> None:
    """hc ledger run --auto-export must emit truthful held-out stats matching manual hc export --from-ledger."""
    art = _make_linear_artifact(tmp_path / "art", classifier="auto_exp_clf")
    test_sha = "c" * 64
    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(
        json.dumps(
            {
                "schema": "hc-loops-ledger/1",
                "loops": {
                    "auto_exp_clf": {
                        "rollout_state": "shadow_pending",
                        "run": {"config": "hc.toml"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def _fake_exec(name: str, entry: Any, base: Path) -> dict[str, Any]:
        return {
            "cycle_id": "v0001",
            "artifact_dir": str(art),
            "primary_metric": "micro_f1",
            "heldout_score": 0.88,
            "delta_vs_baseline": 0.12,
            "n_test": 200,
            "test_sha256": test_sha,
            "metrics": {"micro_f1": 0.88, "precision": 0.86, "recall": 0.90, "gray_rate": 0.05},
            "gates_passed": True,
            "gate_failures": [],
        }

    exp_root = tmp_path / "exports"
    rc, payload = run_ledger_waves(
        ledger_p,
        classifier="auto_exp_clf",
        auto_export=True,
        export_dir=exp_root,
        export_license="Apache-2.0",
        wave_executor=_fake_exec,
    )
    assert rc == 0
    exp_info = payload["waves_run"][0]["export"]
    assert exp_info["verification"]["truthful_holdout"] is True
    manifest = json.loads((exp_root / "auto_exp_clf" / "manifest.json").read_text(encoding="utf-8"))
    sb = manifest["stat_block"]
    assert sb["label_source"] == "gold"
    assert sb["eval_split"] == "test_holdout"
    assert sb["n_samples"] == 200
    assert sb["eval_set_digest"] == f"sha256:{test_sha}"
    assert sb["metrics"]["micro_f1"] == pytest.approx(0.88)
    assert sb["routing_rates"]["gray"] == pytest.approx(0.05)


def test_redogfood_4_ungated_run_preserves_stronger_legacy_champion_and_refreshes_stat_block(
    tmp_path: Path,
) -> None:
    """ungated ledger run/record keeps a stronger existing champion over a weaker candidate."""
    ledger_p = tmp_path / "ledger.json"
    ledger_p.write_text(
        json.dumps(
            {
                "schema": "hc-loops-ledger/1",
                "loops": {
                    "legacy_champ_clf": {
                        "rollout_state": "shadow_pending",
                        "champion_cycle": "cycle_2_gpu",
                        "champion_artifact": "/tmp/cycle2_gpu/model.json",
                        "cpu_fallback_champion_version": "v0002_cpu",
                        "cpu_fallback_champion_artifact": "/tmp/v0002_cpu/model.json",
                        "cpu_fallback_test_micro_f1": 0.8517,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Recording a weaker 0.6667 model (even ungated with positive delta) must NOT replace the 0.8517 champion.
    r_weak = record_wave(
        ledger_p,
        "legacy_champ_clf",
        wave={
            "cycle_id": "v0003_weak",
            "artifact_dir": "/tmp/v0003_weak",
            "primary_metric": "micro_f1",
            "heldout_score": 0.6667,
            "delta_vs_baseline": 0.6667,
            "hardware_target": "cpu-fp32",
            "gates_passed": True,
        },
        write_markdown=False,
    )
    assert r_weak["promoted"] is False
    assert r_weak["overall_champion_preserved"] is True
    assert r_weak["cpu_fallback_updated"] is False
    saved = json.loads(ledger_p.read_text(encoding="utf-8"))
    entry = saved["loops"]["legacy_champ_clf"]
    assert entry["champion_cycle"] == "cycle_2_gpu"
    assert entry["champion_artifact"] == "/tmp/cycle2_gpu/model.json"
    assert "champion" not in entry

    # Recording a strictly stronger 0.94 model DOES promote and updates stat_block.heldout_score (no stale 0.92).
    r_strong = record_wave(
        ledger_p,
        "legacy_champ_clf",
        wave={
            "cycle_id": "v0004_strong",
            "artifact_dir": "/tmp/v0004_strong",
            "primary_metric": "micro_f1",
            "heldout_score": 0.92,
            "delta_vs_baseline": 0.0683,
            "hardware_target": "gpu-fp32",
            "gates_passed": True,
        },
        write_markdown=False,
    )
    assert r_strong["promoted"] is True
    assert r_strong["stat_block"]["heldout_score"] == pytest.approx(0.92)

    r_stronger = record_wave(
        ledger_p,
        "legacy_champ_clf",
        wave={
            "cycle_id": "v0005_stronger",
            "artifact_dir": "/tmp/v0005_stronger",
            "primary_metric": "micro_f1",
            "heldout_score": 0.94,
            "delta_vs_baseline": 0.02,
            "hardware_target": "gpu-fp32",
            "gates_passed": True,
        },
        write_markdown=False,
    )
    assert r_stronger["promoted"] is True
    assert r_stronger["stat_block"]["heldout_score"] == pytest.approx(0.94)
