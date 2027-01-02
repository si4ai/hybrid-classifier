"""tests for standalone bundle export, runtime transposition, and format transposition."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hybrid_classifier.bundles.export import export_standalone_bundle
from hybrid_classifier.bundles.manifest import BundleManifest
from hybrid_classifier.bundles.signing import Ed25519Provider, SignaturePolicy, TrustAnchor, TrustKeyring
from hybrid_classifier.bundles.transposition import (
    BlasLinearRuntime,
    BundleScorer,
    BundleVerificationFailed,
    CanonicalDecision,
    ConsumerPolicy,
    OnnxRuntimeAdapter,
    RuntimeRegistry,
    TranspositionError,
    decision_exit_code,
    format_decision,
    onnxruntime_available,
    run_parity_check,
)
from hybrid_classifier.bundles import transposition as transposition_module

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
UNSIGNED = SignaturePolicy(allow_unsigned=True)


def _cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    env.pop("PYTHONWARNINGS", None)
    return subprocess.run(
        [sys.executable, "-m", "hybrid_classifier.cli.main", *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    work = tmp_path_factory.mktemp("trained")
    proc = subprocess.run(
        [
            sys.executable, "-m", "hybrid_classifier.cli.main", "train",
            "--config", str(REPO / "examples" / "hybrid-classifier.toml"),
            "--classifier", "rco_concepts",
            "--input", str(REPO / "examples" / "rco_concepts.labeled.jsonl"),
        ],
        cwd=str(work),
        env=dict(os.environ, PYTHONPATH=str(SRC)),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return work / "artifacts" / "rco_concepts" / "v0001"


@pytest.fixture()
def bundle(trained, tmp_path):
    out = tmp_path / "bundle"
    export_standalone_bundle(trained, out, target="cpu", license_id="Apache-2.0")
    return out


def _fixtures(bundle: Path) -> list[dict]:
    return [json.loads(line) for line in (bundle / "parity_fixtures.jsonl").read_text().splitlines() if line.strip()]


class FakeGpuRuntime:
    """gpu stand-in for multi-target tests; perturb shifts every logit."""

    runtime_name = "fake-gpu"
    provider = "gpu"

    def __init__(self, perturb: float = 0.0) -> None:
        self.perturb = perturb
        self.inner = BlasLinearRuntime()

    def supports(self, loaded) -> bool:
        return self.inner.supports(loaded)

    def logits(self, loaded, features):
        return {k: v + self.perturb for k, v in self.inner.logits(loaded, features).items()}


# ---------------------------------------------------------------- runtime adapters


def _runtime_params():
    params = ["blas_linear"]
    if onnxruntime_available():
        params.append("onnxruntime-cpu")
    return params


@pytest.mark.parametrize("runtime", _runtime_params())
def test_runtime_adapter_parity_and_decisions(bundle, runtime):
    if runtime == "onnxruntime-cpu" and not (bundle / "model.onnx").is_file():
        pytest.skip("linear bundle has no model.onnx")
    result = run_parity_check(bundle, runtime, keyring=[], policy=UNSIGNED)
    assert result.ok, result.failures
    assert result.fixtures > 0
    decisions = {row["expected"]["decision"] for row in _fixtures(bundle)}
    assert decisions == {"accept", "reject", "gray"}


def test_parity_detects_expected_drift(bundle):
    rows = _fixtures(bundle)
    rows[0]["expected"]["decision"] = "gray" if rows[0]["expected"]["decision"] != "gray" else "accept"
    (bundle / "parity_fixtures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # fixture file digest no longer matches the manifest, so verification fails first
    with pytest.raises(BundleVerificationFailed) as exc:
        run_parity_check(bundle, "blas_linear", keyring=[], policy=UNSIGNED)
    assert exc.value.stage == "files"


def test_consumer_policy_overrides_manifest_runtime_hint(bundle):
    manifest_path = bundle / "manifest.json"
    raw = json.loads(manifest_path.read_text())
    raw["runtime_hint"] = "onnxruntime-gpu"
    manifest_path.write_text(json.dumps(raw))
    scorer = BundleScorer.open(bundle, [], policy=UNSIGNED, consumer_policy=ConsumerPolicy(require_provider="cpu"))
    assert scorer.adapter.provider == "cpu"
    assert scorer.adapter.runtime_name != "onnxruntime-gpu"
    with pytest.raises(TranspositionError):
        BundleScorer.open(
            bundle,
            [],
            policy=UNSIGNED,
            consumer_policy=ConsumerPolicy(require_provider="cpu"),
            runtime="onnxruntime-gpu",
        )


def test_registry_rejects_runtime_outside_allowed_list(bundle):
    with pytest.raises(TranspositionError):
        BundleScorer.open(
            bundle,
            [],
            policy=UNSIGNED,
            consumer_policy=ConsumerPolicy(require_provider="any", allowed_runtimes=("onnxruntime-cpu",)),
            runtime="blas_linear",
        )


def test_fail_closed_before_runtime_load(bundle, monkeypatch):
    calls: list[str] = []
    original = BlasLinearRuntime.logits

    def spy(self, loaded, features):
        calls.append("logits")
        return original(self, loaded, features)

    monkeypatch.setattr(BlasLinearRuntime, "logits", spy)
    (bundle / "head_linear.json").write_bytes((bundle / "head_linear.json").read_bytes() + b" ")
    with pytest.raises(BundleVerificationFailed) as exc:
        run_parity_check(bundle, "blas_linear", keyring=[], policy=UNSIGNED)
    assert exc.value.stage == "files"
    assert calls == []


def test_unsigned_bundle_rejected_by_default(bundle):
    with pytest.raises(BundleVerificationFailed) as exc:
        BundleScorer.open(bundle, [])
    assert exc.value.stage == "signatures"


def test_signed_bundle_scores_with_pinned_key(trained, tmp_path):
    pytest.importorskip("cryptography")
    private, public = Ed25519Provider.generate_keypair()
    key_path = tmp_path / "signing.key"
    key_path.write_bytes(private)
    out = tmp_path / "signed"
    result = export_standalone_bundle(trained, out, signing_key=key_path, key_id="creator", license_id="MIT")
    assert result.signed
    keyring = TrustKeyring([TrustAnchor.from_public_key("creator", "ed25519", public)])
    scorer = BundleScorer.open(out, keyring)
    row = _fixtures(out)[0]
    decision = scorer.score(row["features"], operating_profile=row["operating_profile"])
    assert decision.decision == row["expected"]["decision"]
    assert decision.artifact_digest
    manifest = BundleManifest.from_dict(json.loads((out / "manifest.json").read_text()))
    assert manifest.license.identifier == "MIT"
    assert manifest.signatures[0].key_id == "creator"
    wrong = TrustKeyring([TrustAnchor.from_public_key("creator", "ed25519", Ed25519Provider.generate_keypair()[1])])
    with pytest.raises(BundleVerificationFailed) as exc:
        BundleScorer.open(out, wrong)
    assert exc.value.stage == "signatures"


# ---------------------------------------------------------------- export targets


def test_export_cpu_bundle_layout(bundle):
    names = sorted(p.name for p in bundle.iterdir())
    assert names == ["calibration.json", "head_linear.json", "manifest.json", "parity_fixtures.jsonl"]
    manifest = BundleManifest.from_dict(json.loads((bundle / "manifest.json").read_text()))
    assert manifest.target == "cpu"
    assert manifest.artifact_type == "linear_classifier"
    assert manifest.stat_block.hardware_target == "cpu-fp32"
    calibration = json.loads((bundle / "calibration.json").read_text())
    assert "profiles" in calibration and "calibrator" in calibration


def test_target_both_matching_targets_emit_dual(trained, tmp_path):
    registry = RuntimeRegistry([BlasLinearRuntime(), FakeGpuRuntime(0.0)])
    out = tmp_path / "both"
    result = export_standalone_bundle(trained, out, target="both", license_id="Apache-2.0", gpu_runtime="fake-gpu", registry=registry)
    assert result.dual is True
    assert result.bundles == {"dual": str(out)}
    manifest = BundleManifest.from_dict(json.loads((out / "manifest.json").read_text()))
    assert manifest.target == "dual"
    assert not (tmp_path / "both-cpu").exists()


def test_target_both_diverging_targets_emit_siblings(trained, tmp_path):
    registry = RuntimeRegistry([BlasLinearRuntime(), FakeGpuRuntime(5.0)])
    out = tmp_path / "both"
    result = export_standalone_bundle(trained, out, target="both", license_id="Apache-2.0", gpu_runtime="fake-gpu", registry=registry)
    assert result.dual is False
    cpu = tmp_path / "both-cpu"
    gpu = tmp_path / "both-gpu"
    assert result.bundles == {"cpu": str(cpu), "gpu": str(gpu)}
    assert not out.exists()
    cpu_manifest = BundleManifest.from_dict(json.loads((cpu / "manifest.json").read_text()))
    gpu_manifest = BundleManifest.from_dict(json.loads((gpu / "manifest.json").read_text()))
    assert cpu_manifest.target == "cpu" and gpu_manifest.target == "gpu"
    assert cpu_manifest.sibling_bundles == ("both-gpu",)
    assert gpu_manifest.sibling_bundles == ("both-cpu",)


def test_target_both_without_gpu_emits_siblings(trained, tmp_path):
    out = tmp_path / "both"
    result = export_standalone_bundle(trained, out, target="both", license_id="Apache-2.0")
    assert result.dual is False
    assert (tmp_path / "both-cpu" / "manifest.json").is_file()
    assert (tmp_path / "both-gpu" / "manifest.json").is_file()


# ---------------------------------------------------------------- format transposition


def _decision(kind: str) -> CanonicalDecision:
    return CanonicalDecision(
        logits={"a": 0.25},
        calibrated_scores={"a": 0.5625},
        decision=kind,  # type: ignore[arg-type]
        margins={"a": 0.0625},
        operating_profile="balanced",
        artifact_digest="d" * 64,
        runtime_used="blas_linear",
    )


@pytest.mark.parametrize("fmt", ["json", "md", "markdown", "jsonl"])
def test_format_transposition_does_not_mutate(fmt):
    items = [_decision("accept"), _decision("gray"), _decision("reject")]
    before = [item.to_dict() for item in items]
    text = format_decision(items, fmt)
    assert [item.to_dict() for item in items] == before
    assert text
    if fmt == "json":
        parsed = json.loads(text)
        assert [row["decision"] for row in parsed] == ["accept", "gray", "reject"]
        assert parsed[0]["calibrated_scores"] == {"a": 0.5625}
    elif fmt == "jsonl":
        lines = [json.loads(line) for line in text.splitlines()]
        assert [row["decision"] for row in lines] == ["accept", "gray", "reject"]
        assert lines[1]["margins"] == {"a": 0.0625}
    else:
        assert "| decision |" in text
        assert "| gray |" in text
    single = format_decision(items[0], fmt)
    assert "accept" in single


def test_decision_exit_codes():
    assert decision_exit_code("accept") == 0
    assert decision_exit_code("reject") == 1
    assert decision_exit_code("gray") == 2
    assert decision_exit_code([_decision("accept"), _decision("accept")]) == 0
    assert decision_exit_code([_decision("accept"), _decision("gray")]) == 2
    assert decision_exit_code([_decision("gray"), _decision("reject")]) == 1
    with pytest.raises(TranspositionError):
        decision_exit_code("maybe")
    with pytest.raises(TranspositionError):
        format_decision(_decision("accept"), "xml")


# ---------------------------------------------------------------- cli


def test_cli_help_is_self_describing():
    for args in (("export", "--help"), ("bundle", "verify", "--help"), ("bundle", "parity", "--help"), ("bundle", "score", "--help")):
        proc = _cli(*args)
        assert proc.returncode == 0, proc.stderr
        assert "Exit codes" in proc.stdout
    score_help = _cli("bundle", "score", "--help").stdout
    assert "jsonl" in score_help


def test_cli_export_verify_parity(trained, tmp_path):
    out = tmp_path / "cli-bundle"
    proc = _cli("export", "--artifact", str(trained), "--output", str(out), "--license", "Apache-2.0", "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["bundles"]["cpu"] == str(out)
    assert "error" not in proc.stderr

    proc = _cli("bundle", "verify", str(out), "--allow-unsigned", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["ok"] is True

    proc = _cli("bundle", "verify", str(out), "--json")
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "pubkey-file" in proc.stderr

    proc = _cli("bundle", "parity", str(out), "--allow-unsigned", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["runtime_used"] == "blas_linear"

    (out / "calibration.json").write_text("{}")
    proc = _cli("bundle", "verify", str(out), "--allow-unsigned", "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["stage"] == "files"


def test_cli_score_formats_exit_codes_and_stream_separation(bundle, tmp_path):
    rows = _fixtures(bundle)
    by_decision = {}
    for row in rows:
        by_decision.setdefault(row["expected"]["decision"], row)
    assert set(by_decision) == {"accept", "reject", "gray"}
    expected_codes = {"accept": 0, "reject": 1, "gray": 2}
    for kind, row in by_decision.items():
        outputs = {}
        for fmt in ("json", "md", "jsonl"):
            proc = _cli(
                "bundle", "score", str(bundle), "--allow-unsigned",
                "--features", json.dumps(row["features"]),
                "--profile", row["operating_profile"],
                "--format", fmt,
            )
            assert proc.returncode == expected_codes[kind], (kind, fmt, proc.stdout, proc.stderr)
            assert "error" not in proc.stderr
            outputs[fmt] = proc.stdout
        assert json.loads(outputs["json"])["decision"] == kind
        assert json.loads(outputs["jsonl"])["decision"] == kind
        assert f"| {kind} |" in outputs["md"]

    bad = _cli("bundle", "score", str(bundle), "--allow-unsigned", "--features", "[1, 2]")
    assert bad.returncode == 4
    assert bad.stdout == ""
    assert "error" in bad.stderr


def test_cli_export_signed_and_verify_with_pubkey(trained, tmp_path):
    pytest.importorskip("cryptography")
    private, public = Ed25519Provider.generate_keypair()
    key_path = tmp_path / "k.bin"
    key_path.write_bytes(private)
    import base64

    pub_path = tmp_path / "keys.json"
    pub_path.write_text(json.dumps({"keys": [{"key_id": "creator", "alg": "ed25519", "pubkey_b64": base64.b64encode(public).decode()}]}))
    out = tmp_path / "signed-cli"
    proc = _cli("export", "--artifact", str(trained), "--output", str(out), "--license", "Apache-2.0", "--signing-key", str(key_path), "--key-id", "creator", "--json")
    assert proc.returncode == 0, proc.stderr
    proc = _cli("bundle", "verify", str(out), "--pubkey-file", str(pub_path), "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["verified_key_ids"] == ["creator"]
