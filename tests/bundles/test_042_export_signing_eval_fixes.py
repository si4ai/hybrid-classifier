"""Tests for 0.4.2 signing dependency, export license, multiclass_softmax ONNX, from-ledger profile, and eval-suite --hc-bin."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

from hybrid_classifier.bundles.export import (
    ExportError,
    export_standalone_bundle,
    resolve_artifact_from_ledger,
)
from hybrid_classifier.bundles.onnx_builder import build_head_onnx_bytes
from hybrid_classifier.bundles.signing import Ed25519Provider, SignaturePolicy
from hybrid_classifier.bundles.transposition import (
    BundleScorer,
    ConsumerPolicy,
    load_verified_bundle,
    onnxruntime_available,
    run_parity_check,
)
from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.ledger.eval_suite import run_eval_suite
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.tasks.multiclass_task import MulticlassSoftmaxHead

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_linear_artifact(tmp_path: Path, *, classifier: str = "demo_clf", license_meta: str | None = None) -> Path:
    store = ArtifactStore(tmp_path / "artifacts", classifier, default_license=license_meta)
    head = LinearLogisticHead()
    head.fit(
        [[1.0, 0.2, 0.1], [0.9, 0.3, 0.0], [-1.0, -0.2, -0.1], [-0.9, -0.3, 0.0]],
        [["pos"], ["pos"], [], []],
        labels=("pos",),
    )
    profiles = {
        "balanced": OperatingProfile(
            name="balanced",
            preset="balanced",
            default_band=ThresholdBand(low=0.45, high=0.55),
            preferred_error="equal",
        ),
        "recall": OperatingProfile(
            name="recall",
            preset="recall",
            default_band=ThresholdBand(low=0.25, high=0.35),
            preferred_error="false_positive",
        ),
    }
    version = store.save_and_promote(head, profiles)
    return store.root / version


def _make_multiclass_artifact(tmp_path: Path, *, labels: tuple[str, ...] = ("trivial", "small", "medium", "large"), dims: int = 8) -> Path:
    v_dir = tmp_path / "artifacts" / "mc_clf" / "v0001"
    v_dir.mkdir(parents=True, exist_ok=True)
    head = MulticlassSoftmaxHead(epochs=40, learning_rate=0.4, l2=0.001)
    xs = []
    ys = []
    for k, lbl in enumerate(labels):
        for rep in range(3):
            vec = [0.0] * dims
            vec[k % dims] = 1.0 + 0.1 * rep
            vec[(k + 1) % dims] = -0.3
            xs.append(vec)
            ys.append([lbl])
    head.fit(xs, ys, labels=labels)
    head.save(v_dir)
    profiles = {
        "task": "multiclass",
        "calibration_source": "preset",
        "gates": {
            "balanced": {
                "preset": "balanced",
                "min_top1": 0.55,
                "min_margin": 0.15,
                "gray_fallback": "undecided",
                "source": "preset",
                "target_local_accuracy": 0.82,
            },
            "precision": {
                "preset": "precision",
                "min_top1": 0.75,
                "min_margin": 0.30,
                "gray_fallback": "reject",
                "source": "preset",
                "target_local_accuracy": 0.92,
            },
            "recall": {
                "preset": "recall",
                "min_top1": 0.40,
                "min_margin": 0.05,
                "gray_fallback": "accept",
                "source": "preset",
                "target_local_accuracy": 0.70,
            },
        },
    }
    (v_dir / "profiles.json").write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "classifier": "mc_clf",
        "version": "v0001",
        "task": "multiclass",
        "head_type": "multiclass_softmax",
        "labels": list(labels),
        "status": "promoted",
    }
    (v_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return v_dir


def test_cryptography_is_direct_dependency_and_signs_cleanly() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert any(d.startswith("cryptography") for d in deps), f"cryptography missing from dependencies: {deps}"
    priv, pub = Ed25519Provider.generate_keypair()
    provider = Ed25519Provider()
    sig = provider.sign(b"hc-042-payload", priv)
    assert provider.verify(b"hc-042-payload", sig, pub) is True


def test_export_license_flag_pack_metadata_override_and_fail_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Missing both flag and pack metadata fails clearly (never writes unspecified)
    v_no_lic = _make_linear_artifact(tmp_path / "no_lic")
    out_fail = tmp_path / "out_fail"
    with pytest.raises(ExportError, match="license is required"):
        export_standalone_bundle(v_no_lic, out_fail, target="cpu", export_format="linear")
    assert not out_fail.exists()

    rc = hc_main(["export", "--artifact", str(v_no_lic), "--output", str(out_fail), "--json"])
    assert rc == 2
    assert "license is required" in capsys.readouterr().err

    # 2. Invalid license fails clearly
    with pytest.raises(ExportError, match="unsupported artifact license"):
        export_standalone_bundle(v_no_lic, out_fail, target="cpu", license_id="LicenseRef-unspecified")

    # 3. Pack metadata license in manifest.json is used when --license is omitted
    v_meta = _make_linear_artifact(tmp_path / "meta_mit", license_meta="MIT")
    out_meta = tmp_path / "out_meta"
    export_standalone_bundle(v_meta, out_meta, target="cpu", export_format="linear")
    man_meta = json.loads((out_meta / "manifest.json").read_text(encoding="utf-8"))
    assert man_meta["license"]["identifier"] == "MIT"

    # 4. --license flag overrides pack metadata license
    out_override = tmp_path / "out_override"
    rc2 = hc_main([
        "export",
        "--artifact",
        str(v_meta),
        "--output",
        str(out_override),
        "--license",
        "Apache-2.0",
        "--format",
        "linear",
        "--json",
    ])
    assert rc2 == 0, capsys.readouterr()
    man_override = json.loads((out_override / "manifest.json").read_text(encoding="utf-8"))
    assert man_override["license"]["identifier"] == "Apache-2.0"

    # 5. Pack metadata license in hybrid-classifier.toml is parsed and validated
    cfg_file = tmp_path / "hybrid-classifier.toml"
    cfg_file.write_text(
        '[classifiers.demo]\nlabels = ["pos"]\nlicense = "Apache-2.0"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.classifiers["demo"].license == "Apache-2.0"


def test_multiclass_softmax_onnx_export_and_parity(tmp_path: Path) -> None:
    v_dir = _make_multiclass_artifact(tmp_path)
    head = json.loads((v_dir / "head.json").read_text(encoding="utf-8"))
    onnx_bytes = build_head_onnx_bytes(head)
    assert len(onnx_bytes) > 64

    # Linear export + blas_linear parity
    out_lin = tmp_path / "mc_lin"
    res_lin = export_standalone_bundle(
        v_dir,
        out_lin,
        target="cpu",
        license_id="Apache-2.0",
        export_format="linear",
        verify=True,
    )
    assert res_lin.verification["parity_ok"] is True
    assert res_lin.verification["parity_checked"] >= 20

    # ONNX export + live onnxruntime-cpu parity
    out_onnx = tmp_path / "mc_onnx"
    res_onnx = export_standalone_bundle(
        v_dir,
        out_onnx,
        target="cpu",
        license_id="MIT",
        export_format="onnx",
        verify=True,
    )
    assert (out_onnx / "model.onnx").is_file()
    assert res_onnx.verification["verify_ok"] is True
    assert res_onnx.verification["parity_ok"] is True
    if onnxruntime_available():
        assert res_onnx.verification["parity_runtime"] == "onnxruntime-cpu"
        parity = run_parity_check(
            out_onnx,
            "onnxruntime-cpu",
            keyring=[],
            policy=SignaturePolicy(allow_unsigned=True),
            consumer_policy=ConsumerPolicy(require_provider="cpu"),
        )
        assert parity.ok is True
        scorer = BundleScorer.open(
            out_onnx,
            keyring=[],
            policy=SignaturePolicy(allow_unsigned=True),
            consumer_policy=ConsumerPolicy(require_provider="cpu"),
        )
        dec = scorer.score([1.2, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], operating_profile="balanced")
        assert abs(sum(dec.calibrated_scores.values()) - 1.0) < 1e-5
        assert dec.decision in ("accept", "gray", "reject")


def test_from_ledger_records_best_profile_in_stat_block_and_target_perf_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v_dir = _make_linear_artifact(tmp_path / "work", classifier="suspects_clf", license_meta="Apache-2.0")
    ledger_path = tmp_path / "ledger.json"
    ledger = {
        "schema_version": "hc-loops-ledger/1",
        "loops": {
            "suspects_clf": {
                "best": {
                    "artifact_path": str(v_dir),
                    "cycle": "cycle3b_cpu",
                    "profile": "recall",
                    "test_micro_f1": 0.8408,
                    "test_precision": 0.7357,
                    "test_recall": 0.981,
                }
            }
        },
    }
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    resolved_dir, overrides, cycle_id = resolve_artifact_from_ledger(ledger_path, "suspects_clf")
    assert resolved_dir == v_dir
    assert cycle_id == "cycle3b_cpu"
    assert overrides is not None and overrides["operating_profile"] == "recall"

    out_dir = tmp_path / "bundle_recall"
    rc = hc_main([
        "export",
        "--from-ledger",
        str(ledger_path),
        "--classifier",
        "suspects_clf",
        "--output",
        str(out_dir),
        "--format",
        "linear",
        "--json",
    ])
    assert rc == 0, capsys.readouterr()
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["stat_block"]["operating_profile"] == "recall"
    assert man["stat_block"]["target_perf_range"]["operating_profile"] == "recall"
    assert man["stat_block"]["target_perf_range"]["gray_low"] == pytest.approx(0.25)
    assert man["stat_block"]["target_perf_range"]["gray_high"] == pytest.approx(0.35)
    assert man["stat_block"]["target_perf_range"]["preferred_error"] == "false_positive"

    # Explicit --operating-profile overrides ledger best.profile
    out_bal = tmp_path / "bundle_bal"
    rc2 = hc_main([
        "export",
        "--from-ledger",
        str(ledger_path),
        "--classifier",
        "suspects_clf",
        "--output",
        str(out_bal),
        "--operating-profile",
        "balanced",
        "--format",
        "linear",
        "--json",
    ])
    assert rc2 == 0, capsys.readouterr()
    man_bal = json.loads((out_bal / "manifest.json").read_text(encoding="utf-8"))
    assert man_bal["stat_block"]["operating_profile"] == "balanced"
    assert man_bal["stat_block"]["target_perf_range"]["operating_profile"] == "balanced"


def test_eval_suite_hc_bin_reads_by_profile_accepted_labels_and_matches_inprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    monkeypatch.chdir(pack_dir)
    cfg_path = pack_dir / "hybrid-classifier.toml"
    cfg_path.write_text(
        '[runtime]\nartifact_dir = "artifacts"\nstate_dir = "state"\n\n'
        '[classifiers.demo]\nlabels = ["pos"]\n'
        '[classifiers.demo.encoder]\ntype = "hash_projection"\ndims = 32\n'
        '[classifiers.demo.head]\ntype = "linear_logistic"\n',
        encoding="utf-8",
    )
    train_path = pack_dir / "train.jsonl"
    eval_path = pack_dir / "eval.jsonl"
    train_rows = [
        {"id": "t1", "text": "alpha beta gamma positive signal one", "labels": ["pos"]},
        {"id": "t2", "text": "alpha gamma positive strong two", "labels": ["pos"]},
        {"id": "t3", "text": "alpha positive match case three", "labels": ["pos"]},
        {"id": "t4", "text": "zeta omega negative noise four", "labels": []},
        {"id": "t5", "text": "omega delta negative other five", "labels": []},
        {"id": "t6", "text": "zeta delta negative plain six", "labels": []},
    ]
    eval_rows = [
        {"id": "e1", "text": "alpha beta positive eval seven", "labels": ["pos"]},
        {"id": "e2", "text": "alpha gamma positive eval eight", "labels": ["pos"]},
        {"id": "e3", "text": "zeta omega negative eval nine", "labels": []},
        {"id": "e4", "text": "omega delta negative eval ten", "labels": []},
    ]
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    rc = hc_main([
        "train",
        "--config",
        str(cfg_path),
        "--classifier",
        "demo",
        "--input",
        str(train_path),
        "--val",
        str(eval_path),
        "--json",
    ])
    assert rc == 0

    suite_path = tmp_path / "suite.toml"
    suite_path.write_text(
        'name = "bin-parity"\nmax_regression = 0.0\n\n'
        '[[packs]]\nname = "demo_pack"\n'
        f'cwd = "{pack_dir.as_posix()}"\n'
        'config = "hybrid-classifier.toml"\n'
        'classifier = "demo"\n'
        'profile = "balanced"\n'
        f'input = "{eval_path.as_posix()}"\n'
        '[packs.baseline_metrics]\nmicro_f1 = 0.0\nprecision = 0.0\nrecall = 0.0\n',
        encoding="utf-8",
    )

    inproc = run_eval_suite(suite_path)
    hc_candidates = [
        Path(sys.executable).parent / ("hc.exe" if os.name == "nt" else "hc"),
        Path(sys.executable).parent / "Scripts" / "hc.exe",
    ]
    hc_bin = next((str(candidate) for candidate in hc_candidates if candidate.is_file()), None)
    if hc_bin is None:
        path_hc = shutil.which("hc")
        if path_hc is not None:
            hc_bin = str(Path(path_hc).absolute())
    assert hc_bin is not None, (
        f"Could not find hc executable in {[str(candidate) for candidate in hc_candidates]} or on PATH"
    )
    subproc = run_eval_suite(suite_path, hc_bin=hc_bin)

    assert inproc["ok"] is True
    assert subproc["ok"] is True, subproc
    for metric in ("micro_f1", "precision", "recall"):
        assert subproc["packs"][0]["candidate_metrics"][metric] == inproc["packs"][0]["candidate_metrics"][metric]
        assert subproc["packs"][0]["candidate_metrics"][metric] > 0.0
