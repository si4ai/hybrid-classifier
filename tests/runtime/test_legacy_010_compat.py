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


def test_legacy_010_cli_predict_train_loop_and_serve(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_config(tmp_path)
    store, _ = _legacy_store(tmp_path, cfg_path)
    capsys.readouterr()
    rows = tmp_path / "seed.jsonl"

    assert main(["predict", "--config", str(cfg_path), "--classifier", "demo", "--text", "http api", "--json"]) == 0
    pred = json.loads(capsys.readouterr().out)
    assert pred[0]["artifact_version"] == "v0001"

    server = build_server(ClassifierCatalog(load_config(cfg_path)), host="127.0.0.1", port=0)
    try:
        assert server.service.catalog.get("demo").artifact_version == "v0001"
    finally:
        server.server_close()

    # hc train loads current first; it must succeed and publish a hashed v0002.
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["version"] == "v0002"
    v2 = json.loads((store.root / "v0002" / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(v2.get("manifest_sha256"), str) and len(v2["manifest_sha256"]) == 64
    assert store.current_version() == "v0002"
    store.verify_version("v0002")

    assert (
        main(["loop", "rollback", "--config", str(cfg_path), "--classifier", "demo", "--to-version", "v0001", "--json"])
        == 0
    )
    capsys.readouterr()
    assert store.current_version() == "v0001"

    assert main(["predict", "--config", str(cfg_path), "--classifier", "demo", "--text", "css ui", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["artifact_version"] == "v0001"


def test_legacy_010_loop_run_succeeds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = _write_config(tmp_path)
    store, _ = _legacy_store(tmp_path, cfg_path)
    capsys.readouterr()
    data = tmp_path / "loop.jsonl"
    if EXAMPLE_INPUT.is_file():
        shutil.copy(EXAMPLE_INPUT, data)
    else:
        _write_rows(data)
    rc = main(["loop", "run", "--config", str(cfg_path), "--classifier", "demo", "--input", str(data), "--json"])
    out = capsys.readouterr()
    assert rc == 0, out
    assert store.current_version() is not None


def test_legacy_010_default_rollback_to_legacy_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _write_config(tmp_path)
    store, _ = _legacy_store(tmp_path, cfg_path)
    rows = tmp_path / "seed.jsonl"
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(rows), "--json"]) == 0
    assert store.current_version() == "v0002"
    capsys.readouterr()
    assert main(["loop", "rollback", "--config", str(cfg_path), "--classifier", "demo", "--json"]) == 0
    assert store.current_version() == "v0001"
    assert main(["predict", "--config", str(cfg_path), "--classifier", "demo", "--text", "api", "--json"]) == 0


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
