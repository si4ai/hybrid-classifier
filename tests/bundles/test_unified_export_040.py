"""Tests for unified hc export (--from-ledger, auto verify/parity, truthful stat_block)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from hybrid_classifier.bundles.export import (
    ExportError,
    export_standalone_bundle,
    resolve_artifact_from_ledger,
)
from hybrid_classifier.cli.main import main as hc_main


def _make_artifact(root: Path, classifier: str = "demo_clf", version: str = "v0001") -> Path:
    v_dir = root / classifier / version
    v_dir.mkdir(parents=True, exist_ok=True)
    head = {
        "type": "linear_logistic",
        "dims": 4,
        "labels": ["pos"],
        "weights": {"pos": [1.5, -1.0, 0.75, -0.5]},
        "biases": {"pos": 0.1},
    }
    profiles = {
        "balanced": {
            "default_band": {"low": 0.3, "high": 0.7},
            "preferred_error": "balanced",
        }
    }
    manifest = {
        "classifier": classifier,
        "version": version,
        "cycle_id": "cycle_1_cpu",
        "model_backend": "linear_logistic",
    }
    (v_dir / "head.json").write_text(json.dumps(head), encoding="utf-8")
    (v_dir / "profiles.json").write_text(json.dumps(profiles), encoding="utf-8")
    (v_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return v_dir


def test_auto_verify_and_min_20_parity_fixtures_linear_and_onnx(tmp_path: Path) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts")
    out_lin = tmp_path / "bundle_linear"
    res_lin = export_standalone_bundle(v_dir, out_lin, target="cpu", license_id="Apache-2.0", export_format="linear")
    assert res_lin.verification["verified"] is True
    assert res_lin.verification["verify_ok"] is True
    assert res_lin.verification["empty_input_guard_ok"] is True
    assert res_lin.verification["parity_ok"] is True
    assert res_lin.verification["parity_checked"] >= 20
    assert (out_lin / "manifest.json").is_file()

    out_onnx = tmp_path / "bundle_onnx"
    res_onnx = export_standalone_bundle(v_dir, out_onnx, target="cpu", license_id="Apache-2.0", export_format="onnx")
    assert res_onnx.verification["verified"] is True
    assert res_onnx.verification["parity_ok"] is True
    assert res_onnx.verification["parity_checked"] >= 20
    assert (out_onnx / "model.onnx").is_file()


def test_from_ledger_resolves_champion_and_writes_truthful_holdout_stat_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts", classifier="demo_clf", version="v0002")
    ledger_path = tmp_path / "ledger.json"
    ledger = {
        "schema": "hc-loops-ledger/1",
        "loops": {
            "demo_clf": {
                "classifier": "demo_clf",
                "rollout_state": "shadow_pending",
                "champion_cycle": "cycle_2_cpu",
                "champion": {
                    "cycle_id": "cycle_2_cpu",
                    "artifact_dir": str(v_dir),
                    "n_test": 250,
                    "test_sha256": "a" * 64,
                    "metrics": {"micro_f1": 0.9125, "precision": 0.93},
                },
                "dataset": {"n_test": 250, "test_sha256": "a" * 64},
            }
        },
    }
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    out_dir = tmp_path / "exported_from_ledger"
    rc = hc_main(
        [
            "export",
            "--from-ledger",
            str(ledger_path),
            "--classifier",
            "demo_clf",
            "--output",
            str(out_dir),
            "--license",
            "Apache-2.0",
            "--format",
            "linear",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verification"]["verified"] is True
    assert payload["verification"]["truthful_holdout"] is True
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sb = manifest["stat_block"]
    assert sb["label_source"] == "gold"
    assert sb["eval_split"] == "test_holdout"
    assert sb["n_samples"] == 250
    assert sb["metrics"]["micro_f1"] == pytest.approx(0.9125)
    assert sb["eval_set_digest"] == "sha256:" + ("a" * 64)


def test_from_ledger_rejects_paused_for_debug_and_leaves_no_partial_output(tmp_path: Path) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts", classifier="paused_clf", version="v0001")
    ledger_path = tmp_path / "ledger.json"
    ledger = {
        "schema": "hc-loops-ledger/1",
        "loops": {
            "paused_clf": {
                "classifier": "paused_clf",
                "rollout_state": "paused_for_debug",
                "champion": {"artifact_dir": str(v_dir)},
            }
        },
    }
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ExportError, match="paused_for_debug"):
        resolve_artifact_from_ledger(ledger_path, "paused_clf")
    rc = hc_main(
        [
            "export",
            "--from-ledger",
            str(ledger_path),
            "--classifier",
            "paused_clf",
            "--output",
            str(out_dir),
            "--license",
            "Apache-2.0",
            "--json",
        ]
    )
    assert rc == 2
    assert not out_dir.exists()


def test_export_fails_closed_on_keyring_mismatch_with_no_partial_bundle(tmp_path: Path) -> None:
    cryptography = pytest.importorskip("cryptography")
    del cryptography
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    v_dir = _make_artifact(tmp_path / "artifacts")
    signer = Ed25519PrivateKey.generate()
    other = Ed25519PrivateKey.generate()
    key_file = tmp_path / "signer.key"
    key_file.write_bytes(
        signer.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    wrong_pub = other.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    keyring_file = tmp_path / "wrong_keyring.json"
    keyring_file.write_text(
        json.dumps(
            {
                "keys": [
                    {
                        "key_id": "k1",
                        "alg": "ed25519",
                        "pubkey_b64": base64.b64encode(wrong_pub).decode("ascii"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "mismatch_bundle"
    with pytest.raises(ExportError, match="post-export verification failed"):
        export_standalone_bundle(
            v_dir,
            out_dir,
            target="cpu",
            license_id="Apache-2.0",
            signing_key=key_file,
            key_id="k1",
            keyring_path=keyring_file,
        )
    assert not out_dir.exists()


def test_export_no_verify_opt_out_and_no_legacy_export_onnx(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts")
    out_dir = tmp_path / "no_verify_bundle"
    rc = hc_main(
        [
            "export",
            "--artifact",
            str(v_dir),
            "--output",
            str(out_dir),
            "--license",
            "Apache-2.0",
            "--no-verify",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verification"]["verified"] is False
    assert (out_dir / "manifest.json").is_file()

    # Legacy export-onnx command must not exist
    with pytest.raises(SystemExit) as exc:
        hc_main(["export-onnx", "--help"])
    assert exc.value.code == 2


def _write_ledger(path: Path, name: str, entry: dict) -> Path:
    path.write_text(json.dumps({"schema": "hc-loops-ledger/1", "loops": {name: entry}}), encoding="utf-8")
    return path


def test_from_ledger_falls_back_to_best_artifact_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts", classifier="best_clf", version="v0004")
    ledger_path = _write_ledger(
        tmp_path / "ledger.json",
        "best_clf",
        {
            "status": "shadow_pending",
            "best": {"artifact_path": str(v_dir), "champion": "v0004", "cycle": "cycle3b_cpu"},
        },
    )
    resolved, _, _ = resolve_artifact_from_ledger(ledger_path, "best_clf")
    assert resolved == v_dir

    out_dir = tmp_path / "exported_best"
    rc = hc_main(
        ["export", "--from-ledger", str(ledger_path), "--classifier", "best_clf", "--output", str(out_dir), "--license", "Apache-2.0", "--format", "linear", "--json"]
    )
    assert rc == 0, capsys.readouterr()
    assert (out_dir / "manifest.json").is_file()


def test_from_ledger_prefers_champion_artifact_over_best_artifact_path(tmp_path: Path) -> None:
    champ_dir = _make_artifact(tmp_path / "champion", classifier="pref_clf", version="v0002")
    best_dir = _make_artifact(tmp_path / "best", classifier="pref_clf", version="v0003")
    ledger_path = _write_ledger(
        tmp_path / "ledger.json",
        "pref_clf",
        {"champion_artifact": str(champ_dir), "best": {"artifact_path": str(best_dir)}},
    )
    resolved, _, _ = resolve_artifact_from_ledger(ledger_path, "pref_clf")
    assert resolved == champ_dir


@pytest.mark.parametrize("model_file", ["model.joblib", "model.onnx", "head.json"])
def test_from_ledger_maps_champion_model_file_to_parent_version_dir(tmp_path: Path, model_file: str) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts", classifier="file_clf", version="v0003_gpu")
    model_path = v_dir / model_file
    if not model_path.exists():
        model_path.write_bytes(b"model")
    ledger_path = _write_ledger(
        tmp_path / "ledger.json",
        "file_clf",
        {"champion_artifact": str(model_path)},
    )
    resolved, _, _ = resolve_artifact_from_ledger(ledger_path, "file_clf")
    assert resolved == v_dir


def test_from_ledger_maps_best_artifact_path_model_file_and_exports_via_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v_dir = _make_artifact(tmp_path / "artifacts", classifier="best_file_clf", version="v0001")
    ledger_path = _write_ledger(
        tmp_path / "ledger.json",
        "best_file_clf",
        {"best": {"artifact_path": str(v_dir / "head.json")}},
    )
    resolved, _, _ = resolve_artifact_from_ledger(ledger_path, "best_file_clf")
    assert resolved == v_dir

    out_dir = tmp_path / "exported_best_file"
    rc = hc_main(
        ["export", "--from-ledger", str(ledger_path), "--classifier", "best_file_clf", "--output", str(out_dir), "--license", "Apache-2.0", "--format", "linear", "--json"]
    )
    assert rc == 0, capsys.readouterr()
    assert (out_dir / "head_linear.json").is_file()


def test_from_ledger_missing_champion_file_still_reports_missing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "artifacts" / "gone_clf" / "v0001"
    ledger_path = _write_ledger(tmp_path / "ledger.json", "gone_clf", {"champion_artifact": str(missing)})
    with pytest.raises(ExportError, match="does not exist"):
        resolve_artifact_from_ledger(ledger_path, "gone_clf")
