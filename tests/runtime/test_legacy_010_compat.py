"""Backward compatibility with artifacts written by 0.1.0 (no manifest_sha256)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config import load_config
from hybrid_classifier.daemon.server import build_server
from hybrid_classifier.runtime import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.telemetry.violations import ManifestHashMismatchError

REPO = Path(__file__).resolve().parents[2]
EXAMPLE_INPUT = REPO / "examples" / "rco_concepts.labeled.jsonl"

TRAIN_ROWS = [
    {"id": "t1", "text": "http api rest endpoint json handler", "labels": ["layer.api"], "group": "g1"},
    {"id": "t2", "text": "fastapi route controller api request", "labels": ["layer.api"], "group": "g2"},
    {"id": "t3", "text": "graphql api schema resolver endpoint", "labels": ["layer.api"], "group": "g3"},
    {"id": "t4", "text": "react button dom widget ui view", "labels": ["layer.ui"], "group": "g4"},
    {"id": "t5", "text": "css modal stylesheet view ui layout", "labels": ["layer.ui"], "group": "g5"},
    {"id": "t6", "text": "html template ui component widget", "labels": ["layer.ui"], "group": "g6"},
]


def _write_config(tmp_path: Path) -> Path:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"
max_workers = 2

[classifiers.demo]
labels = ["layer.api", "layer.ui"]
default_profile = "recall"
active_profiles = ["recall", "balanced", "precision"]
preload = true

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64
""",
        encoding="utf-8",
    )
    return cfg_path


def _write_rows(path: Path) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in TRAIN_ROWS) + "\n", encoding="utf-8")
    return path


def _legacy_store(tmp_path: Path, cfg_path: Path) -> tuple[ArtifactStore, Path]:
    """train with 0.1.1, then rewrite v0001 into the exact 0.1.0 manifest shape."""

    rows = _write_rows(tmp_path / "seed.jsonl")
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    root = tmp_path / "artifacts" / "demo"
    manifest_path = root / "v0001" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("manifest_sha256", "files", "status"):
        manifest.pop(key, None)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    history = root / "promotions.json"
    if history.exists():
        history.unlink()
    assert "manifest_sha256" not in manifest and "files" not in manifest
    return ArtifactStore(tmp_path / "artifacts", "demo"), manifest_path


def test_legacy_010_artifact_verifies_and_loads(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    store, _ = _legacy_store(tmp_path, cfg_path)
    manifest = store.verify_version("v0001")
    assert "manifest_sha256" not in manifest
    version, head, profiles = store.load_current()
    assert version == "v0001"
    assert head.labels
    assert profiles


def test_legacy_010_null_manifest_sha256_is_accepted(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    store, manifest_path = _legacy_store(tmp_path, cfg_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["manifest_sha256"] = None
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    assert store.verify_version("v0001")["version"] == "v0001"


def test_legacy_010_missing_or_corrupt_files_fail_closed(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    store, _ = _legacy_store(tmp_path, cfg_path)
    head_path = store.root / "v0001" / "head.json"
    original = head_path.read_text(encoding="utf-8")
    head_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestHashMismatchError):
        store.verify_version("v0001")
    head_path.write_text(original, encoding="utf-8")
    (store.root / "v0001" / "profiles.json").unlink()
    with pytest.raises(ManifestHashMismatchError):
        store.verify_version("v0001")








@pytest.mark.parametrize("bad", ["", "0" * 64, "not-a-hash", 123, ["x"]])
def test_hashed_artifact_with_bad_manifest_sha256_fails_closed(tmp_path: Path, bad: object) -> None:
    cfg_path = _write_config(tmp_path)
    rows = _write_rows(tmp_path / "seed.jsonl")
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    manifest_path = store.root / "v0001" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "manifest_sha256" in manifest and "files" in manifest
    manifest["manifest_sha256"] = bad
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ManifestHashMismatchError):
        store.verify_version("v0001")
    assert main(["predict", "--config", str(cfg_path), "--classifier", "demo", "--text", "api", "--json"]) == 2


def test_hashed_artifact_stripped_digest_fails_closed(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    rows = _write_rows(tmp_path / "seed.jsonl")
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    manifest_path = store.root / "v0001" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("manifest_sha256")
    assert "files" in manifest
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ManifestHashMismatchError):
        store.verify_version("v0001")


def test_hashed_artifact_tampered_file_fails_closed(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    rows = _write_rows(tmp_path / "seed.jsonl")
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    head_path = store.root / "v0001" / "head.json"
    head_path.write_text(head_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ManifestHashMismatchError):
        store.verify_version("v0001")
