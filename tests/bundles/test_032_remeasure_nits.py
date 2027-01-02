"""0.3.1 remeasure follow-ups: export output flags, service template path, pid cleanup, dashboard fields."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

from hybrid_classifier.bundles.service_wrappers import resolve_default_executable
from hybrid_classifier.cli.main import main as cli_main
from hybrid_classifier.cli.output import explicit_formats, resolve_output_format
from tests.bundles.test_031_nits_and_manifest_metadata import _make_sample_artifact
from hybrid_classifier.dashboard.loops import build_operational_stat_block
from hybrid_classifier.runtime.artifacts import ArtifactStore
import argparse


def test_export_bundle_format_is_not_an_output_format():
    assert explicit_formats(["export", "--format", "onnx", "--json"]) == ["json"]
    assert explicit_formats(["export", "--format=linear", "--md"]) == ["md"]
    assert explicit_formats(["export", "--format", "auto"]) == []
    args = argparse.Namespace()
    assert resolve_output_format(args, ["export", "--format", "onnx", "--json"]) == "json"
    assert resolve_output_format(args, ["export", "--format", "json"]) == "json"
    assert resolve_output_format(args, ["export", "--format", "md"]) == "md"


@pytest.mark.parametrize(
    "extra,expect_json",
    [
        (["--format", "linear", "--json"], True),
        (["--format", "auto", "--md"], False),
        (["--format", "json"], True),
        (["--format", "md"], False),
    ],
)
def test_export_cli_accepts_bundle_format_with_output_shorthand(tmp_path, capsys, extra, expect_json):
    artifact = _make_sample_artifact(tmp_path)
    out = tmp_path / "bundle"
    rc = cli_main(["export", "--artifact", str(artifact), "--output", str(out), "--license", "Apache-2.0", *extra])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert (out / "manifest.json").is_file()
    if expect_json:
        json.loads(captured.out)
    else:
        assert not captured.out.lstrip().startswith("{")


def test_service_template_keeps_venv_dir_when_python_is_a_symlink(tmp_path):
    if os.name == "nt":
        pytest.skip("symlink layout differs on Windows")
    base = tmp_path / "base" / "bin"
    base.mkdir(parents=True)
    real_py = base / "python"
    real_py.write_text("", encoding="utf-8")
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    link = venv_bin / "python"
    link.symlink_to(real_py)
    exe = venv_bin / "hc-artifactd"
    exe.write_text("", encoding="utf-8")
    with mock.patch.object(sys, "executable", str(link)):
        resolved = resolve_default_executable()
    assert Path(resolved) == exe


def test_cleanup_temp_files_removes_dead_pid_and_keeps_live_pid(tmp_path):
    store = ArtifactStore(tmp_path, "demo")
    store.root.mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    live_dir = store.root / f".staging.{os.getpid()}.live"
    dead_dir = store.root / f".staging.{dead.pid}.dead"
    live_dir.mkdir()
    dead_dir.mkdir()
    (live_dir / "keep.txt").write_text("live", encoding="utf-8")
    cleaned = store.cleanup_temp_files()
    assert cleaned >= 1
    assert live_dir.is_dir()
    assert not dead_dir.exists()


def test_cleanup_temp_files_uses_cross_platform_pid_probe(tmp_path, monkeypatch):
    store = ArtifactStore(tmp_path, "demo")
    store.root.mkdir(parents=True)
    staging = store.root / ".staging.4242.x"
    staging.mkdir()
    monkeypatch.setattr(ArtifactStore, "_pid_alive", staticmethod(lambda pid: pid == 4242))
    assert store.cleanup_temp_files() == 0
    assert staging.is_dir()
    monkeypatch.setattr(ArtifactStore, "_pid_alive", staticmethod(lambda pid: False))
    assert store.cleanup_temp_files() == 1
    assert not staging.exists()


def test_dashboard_reads_profile_gray_band_and_infers_linear_runtime():
    block = build_operational_stat_block(
        "demo",
        catalog_row={
            "default_profile": "recall",
            "model_file": "head.json",
            "profiles": [
                {
                    "profile": "recall",
                    "low": 0.15,
                    "high": 0.85,
                    "preferred_error": "false_positive",
                }
            ],
            "precheck": {"caught": 4, "pass_to_hc": 12},
        },
    )
    assert block["target_perf_range"]["gray_low"] == 0.15
    assert block["target_perf_range"]["gray_high"] == 0.85
    assert block["target_perf_range"]["preferred_error"] == "false_positive"
    assert block["precheck"]["caught"] == 4
    assert block["bundle_runtime"]["model_file"] == "head.json"
    assert block["bundle_runtime"]["runtime"] == "blas_linear"
    assert block["bundle_runtime"]["target"] == "cpu"


def test_release_workflow_publishes_hc_runtime():
    text = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "build_runtime:" in text
    assert "publish_hc_runtime:" in text
    assert "dist-runtime" in text
    assert "runtime_pkg" in text
