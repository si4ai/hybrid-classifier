"""regression tests for the hc 0.3.1 dogfood fixes carried into 0.3.3."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.bundles.manifest import LABEL_SOURCES, AdvisoryStatBlock
from hybrid_classifier.bundles.transposition import onnxruntime_available
from hybrid_classifier.cli.main import _load_jsonl_items

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"

BINARY_CONFIG = """\
[runtime]
artifact_dir = "artifacts"
state_dir = "state"
max_workers = 1

[classifiers.setup_issue]
task = "binary"
labels = ["setup_issue"]
default_profile = "balanced"
active_profiles = ["balanced"]
"""


def _cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    env.pop("PYTHONWARNINGS", None)
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args],
        cwd=str(cwd or REPO),
        env=env,
        capture_output=True,
        text=True,
    )


def _rows(label_key: str) -> list[dict]:
    rows = []
    for i in range(60):
        positive = i % 2 == 0
        text = (
            f"pip install failed wheel build error setup env {i}"
            if positive
            else f"null pointer crash in scheduler core runtime {i}"
        )
        row: dict = {"id": f"r{i}", "text": text}
        if label_key == "label":
            row["label"] = "setup_issue" if positive else "core_runtime_bug"
        else:
            row["labels"] = ["setup_issue"] if positive else []
        rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _bias(work: Path) -> float:
    head = json.loads((work / "artifacts" / "setup_issue" / "v0001" / "head.json").read_text())
    return float(head["biases"]["setup_issue"])


# ---------------------------------------------------------------- bug 1: "label" vs "labels"


def test_loader_reads_label_string_when_labels_missing(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "rows.jsonl", _rows("label"))
    _, gold = _load_jsonl_items(path)
    assert gold[0] == ["setup_issue"]
    assert gold[1] == ["core_runtime_bug"]


def test_loader_prefers_labels_list_and_keeps_unlabeled_rows(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "rows.jsonl",
        [
            {"id": "a", "text": "x", "labels": [], "label": "setup_issue"},
            {"id": "b", "text": "y"},
        ],
    )
    _, gold = _load_jsonl_items(path)
    assert gold == [[], []]


def test_loader_rejects_non_list_labels(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "rows.jsonl", [{"id": "a", "text": "x", "labels": "setup_issue"}])
    with pytest.raises(ValueError, match="'labels' must be a list"):
        _load_jsonl_items(path)


def test_train_and_eval_with_label_string_match_labels_list(tmp_path: Path) -> None:
    results = {}
    for key in ("label", "labels"):
        work = tmp_path / key
        work.mkdir()
        (work / "hc.toml").write_text(BINARY_CONFIG, encoding="utf-8")
        data = _write_jsonl(work / "rows.jsonl", _rows(key))
        proc = _cli(
            "train", "--config", "hc.toml", "--classifier", "setup_issue",
            "--input", str(data), "--json", cwd=work,
        )
        assert proc.returncode == 0, proc.stderr
        proc = _cli(
            "train", "--eval-only", "--config", "hc.toml", "--classifier", "setup_issue",
            "--input", str(data), "--json", cwd=work,
        )
        assert proc.returncode == 0, proc.stderr
        metrics = json.loads(proc.stdout)["test_eval"]["by_profile"]["balanced"]
        results[key] = (_bias(work), metrics["n_items"], metrics["micro_f1"])
    assert results["label"][1] == 60
    assert results["label"][0] != -20.0
    assert results["label"] == pytest.approx(results["labels"])


# ---------------------------------------------------------------- bug 2: export --format with --json


def test_export_format_linear_with_json_is_not_a_conflict(tmp_path: Path) -> None:
    work = tmp_path
    (work / "hc.toml").write_text(BINARY_CONFIG, encoding="utf-8")
    data = _write_jsonl(work / "rows.jsonl", _rows("labels"))
    assert _cli("train", "--config", "hc.toml", "--classifier", "setup_issue", "--input", str(data), cwd=work).returncode == 0
    proc = _cli(
        "export", "--license", "Apache-2.0", "--classifier", "setup_issue", "--artifact-dir", "artifacts",
        "--output", "bundle", "--format", "linear", "--json", cwd=work,
    )
    assert proc.returncode == 0, proc.stderr
    assert "conflicting output format" not in proc.stderr
    assert (work / "bundle" / "head_linear.json").is_file()


# ---------------------------------------------------------------- stat_block labels parity fixtures as synthetic


def test_export_stat_block_marks_parity_fixtures_synthetic(tmp_path: Path) -> None:
    work = tmp_path
    (work / "hc.toml").write_text(BINARY_CONFIG, encoding="utf-8")
    data = _write_jsonl(work / "rows.jsonl", _rows("labels"))
    assert _cli("train", "--config", "hc.toml", "--classifier", "setup_issue", "--input", str(data), cwd=work).returncode == 0
    out = work / "bundle"
    export_standalone_bundle(work / "artifacts" / "setup_issue" / "v0001", out, target="cpu", license_id="Apache-2.0")
    stat = json.loads((out / "manifest.json").read_text())["stat_block"]
    assert stat["eval_split"] == "parity_fixtures"
    assert stat["label_source"] == "synthetic"
    assert stat["metrics"] == {}
    assert "synthetic" in LABEL_SOURCES
    assert AdvisoryStatBlock.from_dict(stat).label_source == "synthetic"
    proc = _cli("bundle", "verify", str(out), "--allow-unsigned", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------- bug 3: --bundle and valid_options


@pytest.fixture()
def linear_bundle(tmp_path: Path) -> Path:
    (tmp_path / "hc.toml").write_text(BINARY_CONFIG, encoding="utf-8")
    data = _write_jsonl(tmp_path / "rows.jsonl", _rows("labels"))
    assert _cli("train", "--config", "hc.toml", "--classifier", "setup_issue", "--input", str(data), cwd=tmp_path).returncode == 0
    out = tmp_path / "bundle"
    export_standalone_bundle(tmp_path / "artifacts" / "setup_issue" / "v0001", out, target="cpu", license_id="Apache-2.0")
    return out


def _dims(bundle: Path) -> int:
    return int(json.loads((bundle / "head_linear.json").read_text())["dims"])


@pytest.mark.parametrize("action", ["verify", "parity"])
def test_bundle_flag_accepted_by_verify_and_parity(linear_bundle: Path, action: str) -> None:
    proc = _cli("bundle", action, "--bundle", str(linear_bundle), "--allow-unsigned", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


def test_bundle_flag_accepted_by_score(linear_bundle: Path) -> None:
    feats = json.dumps([0.5] * _dims(linear_bundle))
    positional = _cli("bundle", "score", str(linear_bundle), "--allow-unsigned", "--features", feats, "--json")
    flagged = _cli("bundle", "score", "--bundle", str(linear_bundle), "--allow-unsigned", "--features", feats, "--json")
    assert flagged.returncode == positional.returncode, flagged.stderr
    assert json.loads(flagged.stdout)["decision"] == json.loads(positional.stdout)["decision"]


def test_bundle_path_twice_is_rejected(linear_bundle: Path) -> None:
    proc = _cli("bundle", "verify", str(linear_bundle), "--bundle", str(linear_bundle.parent), "--allow-unsigned")
    assert proc.returncode == 2
    assert "not both" in proc.stderr


def test_missing_bundle_path_names_both_forms(linear_bundle: Path) -> None:
    proc = _cli("bundle", "verify", "--allow-unsigned")
    assert proc.returncode == 2
    assert "--bundle" in proc.stderr


def test_bundle_verify_usage_error_lists_subcommand_options() -> None:
    proc = _cli("bundle", "verify", "some-bundle", "--bogus", "--json")
    assert proc.returncode == 2
    err = json.loads(proc.stderr.strip().splitlines()[-1])
    assert err["command"] == "hc bundle verify"
    assert "--bundle" in err["valid_options"]
    assert "--allow-unsigned" in err["valid_options"]


# ---------------------------------------------------------------- bug 4: onnx fallback and runtime errors


@pytest.fixture()
def onnx_bundle(linear_bundle: Path, tmp_path: Path) -> Path:
    out = tmp_path / "onnx_bundle"
    export_standalone_bundle(
        linear_bundle.parent / "artifacts" / "setup_issue" / "v0001", out, target="cpu", license_id="Apache-2.0", export_format="onnx"
    )
    assert (out / "model.onnx").is_file()
    return out


def test_unknown_runtime_lists_valid_runtimes(onnx_bundle: Path) -> None:
    proc = _cli("bundle", "parity", str(onnx_bundle), "--allow-unsigned", "--runtime", "onnx", "--json")
    assert proc.returncode == 2
    assert "not registered" in proc.stderr
    for name in ("blas_linear", "onnxruntime-cpu", "onnxruntime-gpu"):
        assert name in proc.stderr


needs_no_ort = pytest.mark.skipif(onnxruntime_available(), reason="onnxruntime installed")


@needs_no_ort
def test_onnx_bundle_does_not_silently_fall_back_to_blas_linear(onnx_bundle: Path) -> None:
    proc = _cli("bundle", "parity", str(onnx_bundle), "--allow-unsigned", "--json")
    assert proc.returncode == 2, proc.stdout
    assert "blas_linear would not execute model.onnx" in proc.stderr
    assert "onnxruntime is not installed" in proc.stderr
    assert "--runtime blas_linear" in proc.stderr


def test_explicit_blas_linear_still_runs_on_onnx_bundle(onnx_bundle: Path) -> None:
    proc = _cli(
        "bundle", "parity", str(onnx_bundle), "--allow-unsigned", "--runtime", "blas_linear", "--json"
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["runtime_used"] == "blas_linear"


@needs_no_ort
def test_explicit_onnxruntime_names_missing_package(onnx_bundle: Path) -> None:
    proc = _cli(
        "bundle", "parity", str(onnx_bundle), "--allow-unsigned", "--runtime", "onnxruntime-cpu", "--json"
    )
    assert proc.returncode == 2
    assert "onnxruntime is not installed" in proc.stderr


def test_onnxruntime_on_linear_bundle_names_missing_model(linear_bundle: Path) -> None:
    proc = _cli(
        "bundle", "parity", str(linear_bundle), "--allow-unsigned", "--runtime", "onnxruntime-cpu", "--json"
    )
    assert proc.returncode == 2
    assert ("onnxruntime is not installed" in proc.stderr) or ("no model.onnx" in proc.stderr)


# ---------------------------------------------------------------- all-zero input guard


def _force_positive_bias(bundle: Path) -> None:
    """make the zero vector a confident accept, then refresh the manifest digest."""
    import hashlib

    head_path = bundle / "head_linear.json"
    head = json.loads(head_path.read_text())
    for label in head["biases"]:
        head["biases"][label] = 5.0
    head_path.write_text(json.dumps(head, sort_keys=True), encoding="utf-8")
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    data = head_path.read_bytes()
    for entry in manifest["files"]:
        if entry["path"] == "head_linear.json":
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            entry["size_bytes"] = len(data)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


def test_all_zero_features_do_not_accept(linear_bundle: Path) -> None:
    _force_positive_bias(linear_bundle)
    zero = json.dumps([0.0] * _dims(linear_bundle))
    for action in ("score", "gate"):
        proc = _cli("bundle", action, str(linear_bundle), "--allow-unsigned", "--features", zero, "--json")
        assert proc.returncode == 2, (action, proc.stdout, proc.stderr)
        payload = json.loads(proc.stdout)
        assert payload["decision"] == "gray"
        assert set(payload["label_decisions"].values()) == {"gray"}


def test_nonzero_features_still_accept(linear_bundle: Path) -> None:
    _force_positive_bias(linear_bundle)
    feats = json.dumps([0.25] * _dims(linear_bundle))
    proc = _cli("bundle", "score", str(linear_bundle), "--allow-unsigned", "--features", feats, "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["decision"] == "accept"


def test_parity_still_checks_zero_fixture_raw_decision(linear_bundle: Path) -> None:
    _force_positive_bias(linear_bundle)
    proc = _cli("bundle", "parity", str(linear_bundle), "--allow-unsigned", "--json")
    # parity fixtures were generated before the bias edit? no: fixtures unchanged, head changed,
    # so parity must fail on the digest or on the drift, never silently pass through the guard.
    assert proc.returncode != 0
