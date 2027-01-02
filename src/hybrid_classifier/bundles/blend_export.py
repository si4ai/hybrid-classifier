"""export, verify, and optionally sign blend-onnx standalone bundles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from hybrid_classifier import __version__
from hybrid_classifier.bundles.manifest import (
    BUNDLE_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    AdvisoryStatBlock,
    ArtifactLicense,
    BundleError,
    BundleFileEntry,
    BundleManifest,
    FeatureSpec,
    assert_finite_floats,
    canonical_json_bytes,
    sha256_file,
)
from hybrid_classifier.bundles.signing import (
    Ed25519Provider,
    SignaturePolicy,
    TrustKeyring,
    sign_manifest,
)
from hybrid_classifier.bundles.transposition import (
    BLEND_CONFIG_FILE,
    CALIBRATION_FILE,
    PARITY_FIXTURES_FILE,
    BundleScorer,
    ConsumerPolicy,
    run_parity_check,
)
from hybrid_classifier.bundles.verify import BLEND_COMBINE_MODES, verify_bundle


@dataclass(frozen=True)
class BlendMemberSpec:
    """one ONNX member in a blend-onnx ensemble."""

    onnx_path: Path
    weight: float
    platt_a: float = 1.0
    platt_b: float = 0.0
    sha256: str | None = None
    bundle_name: str | None = None


@dataclass(frozen=True)
class BlendExportResult:
    bundle_dir: Path
    manifest_digest: str
    combine: str
    member_count: int
    signed: bool
    parity_ok: bool
    parity_fixtures: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_dir": str(self.bundle_dir),
            "manifest_digest": self.manifest_digest,
            "combine": self.combine,
            "member_count": self.member_count,
            "signed": self.signed,
            "parity_ok": self.parity_ok,
            "parity_fixtures": self.parity_fixtures,
        }


def _atomic_publish_dir(dest: Path, populate: Any, *, overwrite: bool = True) -> None:
    import uuid
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        populate(staging)
        if dest.exists():
            if not overwrite:
                raise FileExistsError(f"destination already exists: {dest}")
            shutil.rmtree(dest)
        staging.replace(dest)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _default_stat_block(operating_profile: str, n_samples: int) -> AdvisoryStatBlock:
    return AdvisoryStatBlock(
        hardware_target="cpu",
        operating_profile=operating_profile,
        label_source="gold",
        n_samples=max(1, n_samples),
        label_coverage=1.0,
        metrics={"micro_f1": 0.0},
        routing_rates={"accept": 0.5, "reject": 0.5, "gray": 0.0},
        gray_band={"low": 0.42, "high": 0.58},
        eval_set_digest=f"sha256:{hashlib.sha256(b'blend_onnx').hexdigest()}",
        eval_split="grouped_oof",
        model_backend="onnxruntime-cpu",
    )


def _member_input_dim(onnx_path: Path) -> int:
    """return the fixed feature width of a blend member ONNX input."""

    try:
        import onnxruntime
    except ImportError as exc:
        raise BundleError(
            "blend_onnx parity fixtures need onnxruntime; install with: pip install 'hybrid-classifier[onnx]'"
        ) from exc
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    shape = session.get_inputs()[0].shape
    dim = shape[-1] if shape else None
    if not isinstance(dim, int) or dim <= 0:
        raise BundleError(f"blend member {onnx_path.name} has no fixed input feature width: {shape!r}")
    return int(dim)


def default_blend_parity_inputs(dim: int, count: int) -> list[list[float]]:
    """deterministic reference feature vectors (zeros, ones, alternating, basis) of width dim."""

    count = max(1, int(count))
    rows: list[list[float]] = [[0.0] * dim]
    if count > 1:
        rows.append([1.0] * dim)
    if count > 2:
        rows.append([1.0 if i % 2 == 0 else -1.0 for i in range(dim)])
    if count > 3:
        rows.append([-0.5 if i % 2 == 0 else 0.5 for i in range(dim)])
    i = 0
    while len(rows) < count:
        vec = [0.0] * dim
        vec[i % dim] = 1.0 if (i // dim) % 2 == 0 else -1.0
        if dim > 1:
            vec[(i + 1) % dim] = 0.25
        rows.append(vec)
        i += 1
    return rows[:count]


def export_blend_onnx_bundle(
    *,
    output_dir: str | Path,
    classifier_id: str,
    version: str,
    members: Sequence[BlendMemberSpec],
    combine: str,
    calibration: Mapping[str, Any],
    feature_schema: Sequence[FeatureSpec] | None = None,
    parity_inputs: Sequence[Sequence[float] | Mapping[str, Any]] = (),
    parity_samples: int = 16,
    operating_profile: str = "balanced",
    license_spdx: str = "Apache-2.0",
    signing_key_bytes: bytes | None = None,
    key_id: str | None = None,
    keyring: TrustKeyring | Mapping[str, Any] | None = None,
    stat_block: AdvisoryStatBlock | None = None,
    overwrite: bool = True,
) -> BlendExportResult:
    """package multi-member ONNX models into a verified blend_onnx standalone bundle."""

    if combine not in BLEND_COMBINE_MODES:
        raise BundleError(f"combine must be one of {sorted(BLEND_COMBINE_MODES)}, got {combine!r}")
    if not members:
        raise BundleError("blend-onnx export requires at least one member")
    if license_spdx not in ("Apache-2.0", "MIT"):
        raise BundleError(f"license must be Apache-2.0 or MIT, got {license_spdx!r}")

    out_path = Path(output_dir)
    sb = stat_block or _default_stat_block(operating_profile, len(parity_inputs))

    def _populate(staging: Path) -> None:
        members_dir = staging / "members"
        members_dir.mkdir(parents=True, exist_ok=True)
        blend_members: list[dict[str, Any]] = []
        file_entries: list[BundleFileEntry] = []

        for idx, member in enumerate(members):
            src = Path(member.onnx_path)
            if not src.is_file():
                raise BundleError(f"blend member ONNX file not found: {src}")
            actual_sha = sha256_file(src)
            if member.sha256 is not None and actual_sha != member.sha256:
                raise BundleError(
                    f"blend member {src.name} sha256 mismatch: expected {member.sha256}, actual {actual_sha}"
                )
            dest_name = member.bundle_name or f"member_{idx:02d}.onnx"
            if not dest_name.lower().endswith(".onnx"):
                dest_name += ".onnx"
            rel_path = f"members/{dest_name}"
            dest = members_dir / dest_name
            shutil.copyfile(src, dest)
            blend_members.append(
                {
                    "onnx": rel_path,
                    "sha256": actual_sha,
                    "weight": float(member.weight),
                    "platt_a": float(member.platt_a),
                    "platt_b": float(member.platt_b),
                }
            )
            file_entries.append(
                BundleFileEntry(path=rel_path, sha256=actual_sha, size_bytes=dest.stat().st_size)
            )

        blend_payload = {
            "schema_version": "hc.blend.v1",
            "combine": combine,
            "members": blend_members,
        }
        assert_finite_floats(blend_payload, path="blend.json")
        blend_file = staging / BLEND_CONFIG_FILE
        blend_file.write_bytes(canonical_json_bytes(blend_payload) + b"\n")
        file_entries.append(
            BundleFileEntry(
                path=BLEND_CONFIG_FILE,
                sha256=sha256_file(blend_file),
                size_bytes=blend_file.stat().st_size,
            )
        )

        cal_payload = dict(calibration)
        assert_finite_floats(cal_payload, path="calibration.json")
        cal_file = staging / CALIBRATION_FILE
        cal_file.write_bytes(canonical_json_bytes(cal_payload) + b"\n")
        file_entries.append(
            BundleFileEntry(
                path=CALIBRATION_FILE,
                sha256=sha256_file(cal_file),
                size_bytes=cal_file.stat().st_size,
            )
        )

        def _write_manifest(entries: list[BundleFileEntry], *, sign: bool) -> None:
            manifest = BundleManifest(
                schema_version=BUNDLE_SCHEMA_VERSION,
                artifact_type="blend_onnx",
                classifier=classifier_id,
                artifact_version=version,
                license=ArtifactLicense(identifier=license_spdx),
                stat_block=sb,
                files=tuple(entries),
                target="cpu",
                runtime_hint="onnxruntime-cpu",
                feature_schema=tuple(feature_schema) if feature_schema else None,
                min_runner_version=__version__,
            )
            if sign and signing_key_bytes is not None:
                if not key_id:
                    raise BundleError("key_id is required when signing_key_bytes is provided")
                manifest = sign_manifest(
                    manifest,
                    provider=Ed25519Provider(),
                    private_key=signing_key_bytes,
                    key_id=key_id,
                )
            (staging / MANIFEST_FILENAME).write_bytes(canonical_json_bytes(manifest.to_dict()) + b"\n")

        _write_manifest(file_entries, sign=False)

        fixtures_lines: list[str] = []
        fixture_rows: list[Any] = list(parity_inputs)
        if not fixture_rows:
            # Always ship reference parity fixtures so runtime parity passes out of the box.
            first_member = sorted((staging / "members").glob("*.onnx"))[0]
            fixture_rows = list(default_blend_parity_inputs(_member_input_dim(first_member), parity_samples))
        if fixture_rows:
            scorer = BundleScorer.open(
                staging,
                keyring=TrustKeyring([]),
                policy=SignaturePolicy(allow_unsigned=True),
                consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
            )
            for row in fixture_rows:
                dec = scorer.score(row, operating_profile=operating_profile)
                fixtures_lines.append(
                    json.dumps(
                        {
                            "features": list(row) if not isinstance(row, Mapping) else dict(row),
                            "operating_profile": operating_profile,
                            "expected": {
                                "decision": dec.decision,
                                "logits": dict(dec.logits),
                                "calibrated_scores": dict(dec.calibrated_scores),
                                "margins": dict(dec.margins),
                            },
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
        parity_file = staging / PARITY_FIXTURES_FILE
        if not fixtures_lines:
            raise BundleError("blend_onnx export produced no parity fixtures")
        parity_file.write_text("\n".join(fixtures_lines) + "\n", encoding="utf-8")
        file_entries.append(
            BundleFileEntry(
                path=PARITY_FIXTURES_FILE,
                sha256=sha256_file(parity_file),
                size_bytes=parity_file.stat().st_size,
            )
        )

        _write_manifest(file_entries, sign=signing_key_bytes is not None)

    _atomic_publish_dir(out_path, _populate, overwrite=overwrite)

    verify_keyring = keyring if keyring is not None else TrustKeyring([])
    verify_policy = (
        SignaturePolicy(allow_unsigned=False)
        if signing_key_bytes is not None and keyring is not None
        else SignaturePolicy(allow_unsigned=True)
    )
    ver = verify_bundle(out_path, verify_keyring, policy=verify_policy)
    if not ver.ok:
        raise BundleError(f"exported blend_onnx bundle failed verification at {ver.stage}: {ver.errors}")

    pr = run_parity_check(
        out_path,
        "onnxruntime-cpu",
        keyring=verify_keyring,
        policy=verify_policy,
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
    )
    parity_ok = pr.ok
    parity_count = pr.fixtures
    if not pr.ok or pr.fixtures < 1:
        raise BundleError(f"exported blend_onnx bundle failed parity: {pr.failures}")

    return BlendExportResult(
        bundle_dir=out_path,
        manifest_digest=sha256_file(out_path / MANIFEST_FILENAME),
        combine=combine,
        member_count=len(members),
        signed=signing_key_bytes is not None,
        parity_ok=parity_ok,
        parity_fixtures=parity_count,
    )
