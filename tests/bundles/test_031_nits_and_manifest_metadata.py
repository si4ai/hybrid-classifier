"""tests for 0.3.1 Wave 1: Gardener nits, stat_block/shadow metadata, and Windows pid_alive."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from unittest import mock

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.bundles.manifest import AdvisoryStatBlock, BundleManifest
from hybrid_classifier.bundles.service_wrappers import (
    ServiceWrapperConfig,
    render_service_template,
    resolve_default_executable,
)
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.dashboard.loops import build_operational_stat_block
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.meta.shadow import SHADOW_FIELDS, score_meta_features
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.artifacts import ArtifactStore


def _make_sample_artifact(tmp_path: Path) -> Path:
    store = ArtifactStore(tmp_path / "artifacts", "demo_clf")
    head = LinearLogisticHead()
    head.fit(
        [[1.0, 0.0, 0.2], [0.9, 0.1, 0.3], [-1.0, 0.5, -0.2], [-0.8, 0.6, -0.3]],
        [["pos"], ["pos"], [], []],
        labels=("pos",),
    )
    profiles = {
        "balanced": OperatingProfile(
            name="balanced",
            preset="balanced",
            default_band=ThresholdBand(low=0.35, high=0.65),
            preferred_error="balanced",
        ),
        "precision": OperatingProfile(
            name="precision",
            preset="precision",
            default_band=ThresholdBand(low=0.25, high=0.8),
            preferred_error="false_positive",
        ),
    }
    version = store.save_and_promote(
        head,
        profiles,
        manifest_extra={
            "cycle_id": "cycle-42",
            "target_perf_range": {"f1_min": 0.85, "f1_max": 0.96},
        },
    )
    return store.root / version


def test_nit1_loop_run_emits_precheck_counts_in_json_and_md(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"

[classifiers.demo]
task = "binary"
labels = ["secret"]
default_profile = "balanced"
active_profiles = ["balanced"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64

[classifiers.demo.precheck]
enabled = true

[[classifiers.demo.precheck.rules]]
id = "r_secret"
kind = "regex"
pattern = "SECRET_TOKEN_[0-9]+"
label = "secret"
decision = "accept"
""",
        encoding="utf-8",
    )
    rows_path = tmp_path / "rows.jsonl"
    rows = []
    for i in range(18):
        if i % 3 == 0:
            rows.append(
                {
                    "id": f"sec-{i}",
                    "text": f"contains SECRET_TOKEN_{i:04d} payload",
                    "labels": ["secret"],
                    "group": f"g{i}",
                }
            )
        else:
            rows.append(
                {
                    "id": f"ok-{i}",
                    "text": f"ordinary clean readme documentation paragraph {i}",
                    "labels": [],
                    "group": f"g{i}",
                }
            )
    rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rc = cli_main(
        [
            "loop",
            "run",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(rows_path),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload.get("precheck"), dict)
    assert payload["precheck"]["caught"] >= 1
    assert payload["precheck"]["pass_to_hc"] >= 1
    assert payload["precheck"]["caught"] + payload["precheck"]["pass_to_hc"] >= 2
    assert "combined" in payload["precheck"]

    rc_md = cli_main(
        [
            "loop",
            "run",
            "--config",
            str(cfg_path),
            "--classifier",
            "demo",
            "--input",
            str(rows_path),
            "--md",
        ]
    )
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "precheck" in md_out.lower()


def test_nit2_export_cli_flags_feature_schema_text_preprocess_min_runner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v_dir = _make_sample_artifact(tmp_path)
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps(
            [
                {"name": "f0", "dtype": "float", "min_value": -10.0, "max_value": 10.0},
                {"name": "f1", "dtype": "float"},
                {"name": "f2", "dtype": "float"},
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bundle"
    rc = cli_main(
        [
            "export",
            "--artifact",
            str(v_dir),
            "--output",
            str(out_dir),
            "--feature-schema",
            f"@{schema_path}",
            "--text-preprocess",
            json.dumps({"unicode_norm": "NFKC", "lowercase": True, "max_length": 256, "truncation": "end"}),
            "--min-runner-version",
            "0.3.0",
            "--cycle-id",
            "cycle-99",
            "--model-backend",
            "blas_linear",
            "--target-perf-range",
            json.dumps({"f1_min": 0.88, "f1_max": 0.95}),
            "--json",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    manifest = BundleManifest.from_dict(json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")))
    assert manifest.min_runner_version == "0.3.0"
    assert manifest.feature_schema is not None
    assert [f.name for f in manifest.feature_schema] == ["f0", "f1", "f2"]
    assert manifest.text_preprocess is not None
    assert manifest.text_preprocess.unicode_norm == "NFKC"
    assert manifest.text_preprocess.lowercase is True
    assert manifest.stat_block.cycle_id == "cycle-99"
    assert manifest.stat_block.model_backend == "blas_linear"
    assert manifest.stat_block.operating_profile == "balanced"
    assert manifest.stat_block.target_perf_range == {"f1_min": 0.88, "f1_max": 0.95}


def test_nit3_pyproject_declares_signing_extra() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert "signing" in extras
    assert any(dep.startswith("cryptography") for dep in extras["signing"])


def test_nit4_service_template_resolves_venv_executable_and_notes_bare_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_bin = tmp_path / "venv" / "bin"
    fake_bin.mkdir(parents=True)
    fake_py = fake_bin / "python"
    fake_py.write_text("", encoding="utf-8")
    exe_name = "hc-artifactd.exe" if os.name == "nt" else "hc-artifactd"
    fake_exe = fake_bin / exe_name
    fake_exe.write_text("", encoding="utf-8")

    with mock.patch.object(sys, "executable", str(fake_py)):
        resolved = resolve_default_executable()
    assert Path(resolved) == fake_exe

    # Bare command name via Python API adds an explicit note for venv installs.
    rendered = render_service_template(
        ServiceWrapperConfig(
            platform="systemd",
            bundle="/opt/hc/bundle",
            executable="hc-artifactd",
        )
    )
    assert any("--executable" in note for note in rendered.notes)

    # CLI defaults to resolved executable path instead of bare name.
    with mock.patch.object(sys, "executable", str(fake_py)):
        rc = cli_main(
            [
                "bundle",
                "service-template",
                "--platform",
                "systemd",
                "--bundle",
                "/opt/hc/bundle",
                "--json",
            ]
        )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert str(fake_exe) in payload["content"]


def test_item2_artifact_manifest_export_dashboard_and_shadow_metadata(tmp_path: Path) -> None:
    v_dir = _make_sample_artifact(tmp_path)
    art_manifest = json.loads((v_dir / "manifest.json").read_text(encoding="utf-8"))
    assert art_manifest["cycle_id"] == "cycle-42"
    assert art_manifest["model_backend"] == "linear_logistic"
    assert art_manifest["operating_profile"] == "balanced"
    assert art_manifest["target_perf_range"] == {"f1_min": 0.85, "f1_max": 0.96}

    out_dir = tmp_path / "exported"
    export_standalone_bundle(v_dir, out_dir)
    bundle_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    sb = AdvisoryStatBlock.from_dict(bundle_manifest["stat_block"])
    assert sb.cycle_id == "cycle-42"
    assert sb.model_backend == "linear_logistic"
    assert sb.operating_profile == "balanced"
    assert sb.target_perf_range == {"f1_min": 0.85, "f1_max": 0.96}

    op_block = build_operational_stat_block(
        "demo_clf",
        catalog_row={
            "encoder_type": "hash_projection",
            "head_type": "linear_logistic",
            "default_profile": "precision",
            "profiles": [
                {
                    "profile": "precision",
                    "gray_fallback": "reject",
                    "default_band": {"low": 0.25, "high": 0.8},
                    "preferred_error": "false_positive",
                }
            ],
        },
        ledger_entry={"cycles": [{"cycle_id": "cycle-42", "candidate_bytes": 1024}]},
    )
    assert op_block["cycle_id"] == "cycle-42"
    assert op_block["model_backend"] == "linear_logistic"
    assert op_block["operating_profile"] == "precision"
    assert op_block["target_perf_range"]["gray_low"] == 0.25
    assert op_block["target_perf_range"]["gray_high"] == 0.8

    for required in ("cycle_id", "model_backend", "operating_profile", "target_perf_range"):
        assert required in SHADOW_FIELDS
    rows = score_meta_features(
        "hc_judge_router",
        [{"item_id": "x1", "feature_text": "score=0.52", "status_quo_decision": "escalate"}],
    )
    assert len(rows) == 1
    assert rows[0]["model_backend"] == "linear_logistic"