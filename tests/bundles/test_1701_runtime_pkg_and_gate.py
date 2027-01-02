"""tests for card #1701: standalone hc-runtime packaging split, hc_gate.sh, and slim container."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.bundles.transposition import read_parity_fixtures
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.artifacts import ArtifactStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_bundle(tmp_path: Path) -> Path:
    store = ArtifactStore(tmp_path / "artifacts", "gate_clf")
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
            default_band=ThresholdBand(low=0.35, high=0.65),
            preferred_error="balanced",
        )
    }
    version = store.save_and_promote(head, profiles)
    out = tmp_path / "bundle"
    export_standalone_bundle(store.root / version, out, target="cpu", license_id="LicenseRef-test")
    return out


def test_runtime_pkg_pyproject_has_zero_hc_dependency_and_scripts() -> None:
    pyproject = REPO_ROOT / "runtime_pkg" / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "hc-runtime"
    assert project["dependencies"] == []
    assert "hybrid-classifier" not in str(project["dependencies"])
    assert "signing" in project["optional-dependencies"]
    assert "onnx" in project["optional-dependencies"]
    assert project["scripts"]["hc-runtime"] == "hc_runtime.cli:main"
    assert project["scripts"]["hc-artifactd"] == "hc_runtime.daemon:main"
    readme = (REPO_ROOT / "runtime_pkg" / "README.md").read_text(encoding="utf-8")
    assert "never" in readme.lower() and "wheels" in readme.lower()


def test_build_runtime_pkg_sync_is_self_contained_without_hybrid_classifier(tmp_path: Path) -> None:
    # Build into an isolated copy of the repo layout so the working tree stays clean.
    stage = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "runtime_pkg", stage / "runtime_pkg")
    shutil.copytree(REPO_ROOT / "src" / "hybrid_classifier" / "bundles", stage / "src" / "hybrid_classifier" / "bundles")
    (stage / "tools").mkdir(exist_ok=True)
    shutil.copy2(REPO_ROOT / "tools" / "build_runtime_pkg.py", stage / "tools" / "build_runtime_pkg.py")
    # Run the sync script directly in the isolated tree
    proc = subprocess.run(
        [sys.executable, str(stage / "tools" / "build_runtime_pkg.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    synced = stage / "runtime_pkg" / "src" / "hc_runtime" / "_bundles"
    assert (synced / "daemon.py").is_file()
    for py_file in synced.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "hybrid_classifier" not in content, f"leaked hybrid_classifier import in {py_file.name}"

    # Verify standalone hc_runtime CLI runs with ONLY runtime_pkg/src on PYTHONPATH (no hybrid_classifier).
    bundle = _make_bundle(tmp_path)
    # Keep the child isolated to runtime_pkg/src, but preserve OS variables
    # Windows needs to start Python (SYSTEMROOT) and locate executables.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(stage / "runtime_pkg" / "src")
    env.pop("PYTHONHOME", None)
    verify_proc = subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", "verify", str(bundle), "--allow-unsigned"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert json.loads(verify_proc.stdout)["ok"] is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell wrapper test runs on POSIX")
def test_hc_gate_sh_exit_codes_and_fail_closed_unsigned(tmp_path: Path) -> None:
    gate_sh = REPO_ROOT / "tools" / "hc_gate.sh"
    assert gate_sh.is_file()
    bundle = _make_bundle(tmp_path)
    fixtures = read_parity_fixtures(bundle)
    by_dec = {}
    for row in fixtures:
        by_dec.setdefault(row["expected"]["decision"], row)
    assert {"accept", "reject", "gray"} <= set(by_dec)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    # Force python fallback via a tiny shim script pointing to sys.executable
    shim = tmp_path / "hc-shim"
    shim.write_text(
        f"#!/usr/bin/env sh\nexec '{sys.executable}' -m hybrid_classifier.cli.main \"$@\"\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    env["HC_GATE_BIN"] = str(shim)

    # Zero args -> exit 4
    p_empty = subprocess.run(["sh", str(gate_sh)], env=env, capture_output=True, text=True, check=False)
    assert p_empty.returncode == 4

    # Unsigned bundle without --allow-unsigned -> exit 3 (fail-closed)
    p_untrusted = subprocess.run(
        ["sh", str(gate_sh), "--bundle", str(bundle), "--features", json.dumps(by_dec["accept"]["features"])],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_untrusted.returncode == 3

    # Accept -> 0, Reject -> 1, Gray -> 2, Gray + --fail-on-gray -> 1
    for dec, expected_rc in (("accept", 0), ("reject", 1), ("gray", 2)):
        p = subprocess.run(
            [
                "sh",
                str(gate_sh),
                "--bundle",
                str(bundle),
                "--allow-unsigned",
                "--features",
                json.dumps(by_dec[dec]["features"]),
                "--format",
                "json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == expected_rc, f"{dec}: rc={p.returncode} stderr={p.stderr}"

    p_fg = subprocess.run(
        [
            "sh",
            str(gate_sh),
            "--bundle",
            str(bundle),
            "--allow-unsigned",
            "--fail-on-gray",
            "--features",
            json.dumps(by_dec["gray"]["features"]),
            "--format",
            "json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_fg.returncode == 1


def test_dockerfile_artifactd_slim_offline_pubkey_target() -> None:
    text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS artifactd" in text
    assert "./runtime_pkg" in text
    assert 'ENTRYPOINT ["hc-artifactd"]' in text
    assert "/etc/hc/keyring.json" in text
    assert "127.0.0.1" in text
    stage = text.split("FROM python:3.12-slim AS artifactd", 1)[1]
    run_lines = [ln for ln in stage.splitlines() if not ln.strip().startswith("#")]
    assert "tensorrt" not in "\n".join(run_lines).lower()


def _shift_fixture_logits(bundle: Path, delta: float) -> None:
    import hashlib

    fixtures_path = bundle / "parity_fixtures.jsonl"
    rows = [json.loads(line) for line in fixtures_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        logits = row["expected"]["logits"]
        for label in logits:
            logits[label] = float(logits[label]) + delta
    fixtures_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = fixtures_path.read_bytes()
    for entry in manifest["files"]:
        if entry["path"] == "parity_fixtures.jsonl":
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            entry["size_bytes"] = len(data)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


def _run_runtime_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT / "runtime_pkg" / "src"), str(REPO_ROOT / "src")])
    env["AED_TELEMETRY_PATH"] = "off"
    return subprocess.run(
        [sys.executable, "-m", "hc_runtime.cli", *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_runtime_parity_default_eps_is_2e5_and_passes_1_22e5_diff(tmp_path: Path) -> None:
    help_proc = _run_runtime_cli(["parity", "--help"])
    assert help_proc.returncode == 0, help_proc.stderr
    assert "default 2e-5" in help_proc.stdout

    bundle = _make_bundle(tmp_path)
    _shift_fixture_logits(bundle, 1.22e-5)

    strict = _run_runtime_cli(["parity", str(bundle), "--allow-unsigned", "--eps", "1e-5"])
    assert strict.returncode == 1, strict.stdout + strict.stderr
    assert json.loads(strict.stdout)["eps"] == pytest.approx(1e-5)

    default = _run_runtime_cli(["parity", str(bundle), "--allow-unsigned"])
    assert default.returncode == 0, default.stdout + default.stderr
    payload = json.loads(default.stdout)
    assert payload["ok"] is True
    assert payload["eps"] == pytest.approx(2e-5)
