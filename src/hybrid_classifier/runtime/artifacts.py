"""per-classifier versioned artifact store with staged writes, hashes, and atomic swap."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping
import uuid

from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.governor.slots import pid_alive
from hybrid_classifier.calibration.strategies import calibrator_from_dict
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.heads.prototype import PrototypeHead
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.protocols import HeadStrategy
from hybrid_classifier.telemetry.bundles import fsync_directory
from hybrid_classifier.telemetry.violations import ManifestHashMismatchError


def sha256_file(path: Path) -> str:
    """compute lowercase hex sha256 of a file on disk."""

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """compute canonical sha256 of manifest JSON excluding the manifest_sha256 field."""

    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fsync_file(path: Path) -> None:
    # Windows os.fsync requires a writable handle (otherwise errno 9 EBADF).
    flags = os.O_RDWR if _is_windows() else os.O_RDONLY
    fd = os.open(str(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _is_windows() -> bool:
    return os.name == "nt"


def _is_junction(path: Path) -> bool:
    """true when path is a Windows directory junction (Python 3.12+ reports it)."""

    check = getattr(os.path, "isjunction", None)
    if check is None:
        return False
    try:
        return bool(check(path))
    except OSError:
        return False


def _is_link_like(path: Path) -> bool:
    return path.is_symlink() or _is_junction(path)


def _remove_link(path: Path) -> None:
    """remove a symlink or directory junction without touching its target."""

    if _is_junction(path):
        os.rmdir(path)
    else:
        path.unlink()


def _make_dir_link(target_name: str, link_path: Path, root: Path) -> None:
    """point link_path at sibling directory target_name.

    POSIX and Windows with symlink privilege use os.symlink. Windows without
    admin rights or Developer Mode falls back to a directory junction, which
    needs no privilege and which os.readlink resolves like a symlink.
    """

    if not _is_windows():
        os.symlink(target_name, link_path)
        return
    try:
        os.symlink(target_name, link_path, target_is_directory=True)
        return
    except OSError:
        pass
    import _winapi

    _winapi.CreateJunction(str((root / target_name).resolve()), str(link_path))  # type: ignore[attr-defined]


def _replace_link(tmp_link: Path, current_link: Path) -> None:
    """atomically move tmp_link onto current_link.

    Windows refuses os.replace when current_link is an existing directory
    junction (WinError 5). In that case remove the old junction (rmdir drops
    the link, not its target) and rename the new one in.
    """

    try:
        os.replace(tmp_link, current_link)
    except PermissionError:
        if not _is_windows() or not _is_link_like(current_link):
            raise
        _remove_link(current_link)
        os.rename(tmp_link, current_link)


def _load_head(v_dir: Path) -> HeadStrategy:
    """load a saved head by the type recorded in head.json."""

    payload = json.loads((v_dir / "head.json").read_text(encoding="utf-8"))
    head_type = payload.get("type")
    if head_type == PrototypeHead.name:
        return PrototypeHead.load(v_dir)
    if head_type == "pairwise_similarity":
        from hybrid_classifier.tasks.pairwise.head import PairwiseSimilarityHead

        return PairwiseSimilarityHead.load(v_dir)
    return LinearLogisticHead.load(v_dir)


def _serialize_profiles(profiles: Mapping[str, OperatingProfile]) -> dict[str, Any]:
    profiles_payload: dict[str, Any] = {}
    for name, prof in profiles.items():
        profiles_payload[name] = {
            "name": prof.name,
            "preset": prof.preset,
            "default_band": {
                "low": prof.default_band.low,
                "high": prof.default_band.high,
                "source": prof.default_band.source,
            },
            "class_bands": {
                lbl: {"low": b.low, "high": b.high, "source": b.source}
                for lbl, b in prof.class_bands.items()
            },
            "gray_fallback": prof.gray_fallback,
            "preferred_error": prof.preferred_error,
            "rationale": prof.rationale,
            "source_field": prof.source_field,
            "source_bands": {
                src: {"low": b.low, "high": b.high, "source": b.source}
                for src, b in prof.source_bands.items()
            },
            "source_oof_fallback_min_positives": prof.source_oof_fallback_min_positives,
            "source_oof_percentile": prof.source_oof_percentile,
            "tail_block_max_score": prof.tail_block_max_score,
        }
    return profiles_payload


def _deserialize_profiles(raw_profiles: Mapping[str, Any]) -> dict[str, OperatingProfile]:
    profiles: dict[str, OperatingProfile] = {}
    for name, item in raw_profiles.items():
        db = item["default_band"]
        default_band = ThresholdBand(low=db["low"], high=db["high"], source=db.get("source", "artifact"))
        class_bands = {
            lbl: ThresholdBand(low=b["low"], high=b["high"], source=b.get("source", "artifact"))
            for lbl, b in item.get("class_bands", {}).items()
        }
        source_bands = {
            src: ThresholdBand(low=b["low"], high=b["high"], source=b.get("source", "artifact"))
            for src, b in item.get("source_bands", {}).items()
        }
        profiles[name] = OperatingProfile(
            name=item["name"],
            preset=item["preset"],
            default_band=default_band,
            class_bands=class_bands,
            gray_fallback=item.get("gray_fallback", "undecided"),
            preferred_error=item.get("preferred_error", "equal"),
            rationale=item.get("rationale", ""),
            source_field=item.get("source_field"),
            source_bands=source_bands,
            source_oof_fallback_min_positives=int(
                item.get("source_oof_fallback_min_positives", 10)
            ),
            source_oof_percentile=item.get("source_oof_percentile"),
            tail_block_max_score=item.get("tail_block_max_score"),
        )
    return profiles


class ArtifactStore:
    """manages artifacts/<classifier>/vNNNN directories and an atomic current symlink."""

    def __init__(self, base_dir: str | Path, classifier: str, *, default_license: str | None = None) -> None:
        self.base_dir = Path(base_dir)
        self.classifier = classifier
        self.root = self.base_dir / classifier
        self.current_link = self.root / "current"
        self.default_license = default_license

    def list_versions(self) -> list[str]:
        if not self.root.exists():
            return []
        versions = [
            p.name
            for p in self.root.iterdir()
            if p.is_dir() and not _is_link_like(p) and p.name.startswith("v") and p.name[1:].isdigit()
        ]
        return sorted(versions, key=lambda v: int(v[1:]))

    def read_current_target(self) -> str | None:
        """lock-free single os.readlink of the current symlink."""

        try:
            target = os.readlink(self.current_link)
        except FileNotFoundError:
            return None
        except OSError:
            if not self.current_link.exists():
                return None
            return self.current_link.resolve().name
        return Path(target).name

    def current_version(self) -> str | None:
        target = self.read_current_target()
        if target is None:
            return None
        if not (self.root / target).is_dir():
            return None
        return target

    def _next_version(self) -> str:
        existing = self.list_versions()
        if not existing:
            return "v0001"
        last_num = int(existing[-1][1:])
        return f"v{last_num + 1:04d}"

    def _swap_current(self, version: str) -> None:
        target = self.root / version
        if not target.is_dir():
            raise FileNotFoundError(
                f"Artifact version {version!r} does not exist for {self.classifier!r}"
            )
        self.root.mkdir(parents=True, exist_ok=True)
        tmp_link = self.root / f".current.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        _make_dir_link(version, tmp_link, self.root)
        try:
            _replace_link(tmp_link, self.current_link)
            fsync_directory(self.root)
        except Exception:
            if _is_link_like(tmp_link) or tmp_link.exists():
                try:
                    _remove_link(tmp_link)
                except OSError:
                    pass
            raise

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        # os.kill(pid, 0) raises a bare OSError for dead pids on Windows, so use the
        # governor's cross-platform probe (OpenProcess on Windows).
        return pid_alive(pid)

    def cleanup_temp_files(self, *, keep: set[str] | None = None) -> int:
        """remove leftover .staging.* (dead pids), .current.tmp.*, and .promotions.tmp.* files."""

        if not self.root.exists():
            return 0
        keep_names = keep or set()
        cleaned = 0
        for child in list(self.root.iterdir()):
            name = child.name
            if name in keep_names:
                continue
            should_remove = False
            if name.startswith(".current.tmp.") or name.startswith(".promotions.tmp."):
                # Created only under writer lock, so always leftover when another writer holds the lock.
                should_remove = True
            elif name.startswith(".staging."):
                parts = name.split(".")
                if len(parts) >= 3 and parts[2].isdigit():
                    should_remove = not self._pid_alive(int(parts[2]))
                else:
                    should_remove = True
            if should_remove:
                try:
                    if _is_link_like(child):
                        _remove_link(child)
                    elif child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                    cleaned += 1
                except OSError:
                    pass
        if cleaned:
            fsync_directory(self.root)
        return cleaned

    def stage_version(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        *,
        profiles_payload: Mapping[str, Any] | None = None,
        calibrator: ProbabilityCalibrator | None = None,
    ) -> tuple[Path, dict[str, str]]:
        """W1: write head.json and profiles.json into an isolated .staging dir and fsync.

        profiles_payload, when given, is written as profiles.json verbatim (used by
        estimator mode, whose policy is not a classification threshold profile).
        """

        self.root.mkdir(parents=True, exist_ok=True)
        staging_dir = self.root / f".staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        staging_dir.mkdir(parents=True, exist_ok=False)
        try:
            head.save(staging_dir)
            profiles_path = staging_dir / "profiles.json"
            payload = (
                dict(profiles_payload)
                if profiles_payload is not None
                else _serialize_profiles(profiles)
            )
            profiles_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            head_path = staging_dir / "head.json"
            _fsync_file(head_path)
            _fsync_file(profiles_path)
            file_hashes = {
                "head.json": sha256_file(head_path),
                "profiles.json": sha256_file(profiles_path),
            }
            if calibrator is not None and calibrator.name != "none":
                cal_path = staging_dir / "calibrator.json"
                cal_path.write_text(
                    json.dumps(calibrator.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                _fsync_file(cal_path)
                file_hashes["calibrator.json"] = sha256_file(cal_path)
            return staging_dir, file_hashes
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def publish_staged(
        self,
        staging_dir: Path,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        file_hashes: Mapping[str, str],
        *,
        status: str = "promoted",
        manifest_extra: Mapping[str, Any] | None = None,
    ) -> str:
        """write manifest.json with hashes, fsync, and atomically rename staging dir to vNNNN."""

        self.root.mkdir(parents=True, exist_ok=True)
        version = self._next_version()
        default_profile = "balanced" if "balanced" in profiles else (sorted(profiles.keys())[0] if profiles else None)
        manifest: dict[str, Any] = {
            "classifier": self.classifier,
            "version": version,
            "head_type": head.name,
            "model_backend": head.name,
            "labels": list(head.labels),
            "profiles": sorted(profiles.keys()),
            "status": status,
            "files": dict(sorted(file_hashes.items())),
        }
        if default_profile is not None:
            manifest["operating_profile"] = default_profile
        if self.default_license is not None:
            manifest["license"] = self.default_license
        if manifest_extra:
            manifest.update(manifest_extra)
        manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
        manifest_path = staging_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _fsync_file(manifest_path)
        fsync_directory(staging_dir)

        v_dir = self.root / version
        os.rename(staging_dir, v_dir)
        fsync_directory(self.root)
        return version

    def verify_version(self, version: str) -> dict[str, Any]:
        """verify manifest_sha256 and all listed file hashes; hard-refuse on any mismatch.

        A legacy 0.1.0 manifest without manifest_sha256 (absent or null) and without a
        files hash map is accepted when head.json and profiles.json exist and load.
        """

        v_dir = self.root / version
        manifest_path = v_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ManifestHashMismatchError(f"{self.classifier}/{version}: manifest.json missing")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: unreadable manifest.json: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: manifest.json must be a JSON object"
            )
        if "manifest_sha256" not in manifest or manifest["manifest_sha256"] is None:
            # Legacy 0.1.0 artifacts carry no manifest_sha256 and no files hash map.
            # Accept them only when the required files exist and load cleanly.
            return self._verify_legacy_unhashed(version, v_dir, manifest)
        recorded_digest = manifest["manifest_sha256"]
        if not isinstance(recorded_digest, str) or not recorded_digest:
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: manifest_sha256 missing"
            )
        expected_digest = compute_manifest_sha256(manifest)
        if recorded_digest != expected_digest:
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: manifest_sha256 mismatch "
                f"(recorded={recorded_digest}, actual={expected_digest})"
            )
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: manifest files hash map missing"
            )
        for rel_name, expected_hash in files.items():
            target_file = v_dir / rel_name
            if not target_file.is_file():
                raise ManifestHashMismatchError(
                    f"{self.classifier}/{version}: listed file {rel_name!r} missing"
                )
            actual_hash = sha256_file(target_file)
            if actual_hash != expected_hash:
                raise ManifestHashMismatchError(
                    f"{self.classifier}/{version}: hash mismatch for {rel_name!r} "
                    f"(recorded={expected_hash}, actual={actual_hash})"
                )
        return manifest

    def save_and_promote(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        *,
        manifest_extra: Mapping[str, Any] | None = None,
    ) -> str:
        staging_dir, file_hashes = self.stage_version(head, profiles)
        version = self.publish_staged(
            staging_dir,
            head,
            profiles,
            file_hashes,
            status="promoted",
            manifest_extra=manifest_extra,
        )
        self._swap_current(version)
        return version

    def _verify_legacy_unhashed(
        self, version: str, v_dir: Path, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        """accept a legacy 0.1.0 manifest (no manifest_sha256) if its files load cleanly."""

        if "files" in manifest:
            # 0.1.0 never wrote a files hash map; a hashed-era manifest that lost
            # its digest is treated as tampered and fails closed.
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: manifest_sha256 missing"
            )
        for rel_name in ("head.json", "profiles.json"):
            if not (v_dir / rel_name).is_file():
                raise ManifestHashMismatchError(
                    f"{self.classifier}/{version}: legacy artifact file {rel_name!r} missing"
                )
        try:
            _load_head(v_dir)
            raw_profiles = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
            _deserialize_profiles(raw_profiles)
        except Exception as exc:
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: legacy artifact files unreadable: {exc}"
            ) from exc
        return manifest

    def read_manifest(self, version: str | None = None) -> dict[str, Any] | None:
        """read manifest.json for a version (or current target); return None if absent."""

        resolved = version if version is not None else self.read_current_target()
        if not resolved:
            return None
        manifest_path = self.root / resolved / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def includes_top_level_signals(self, version: str | None = None) -> bool:
        """return True only when the artifact explicitly opted into top-level signals merging."""

        manifest = self.read_manifest(version)
        if not isinstance(manifest, Mapping):
            return False
        return bool(manifest.get("include_top_level_signals", False))

    def load_calibrator(self, version: str) -> ProbabilityCalibrator | None:
        """load optional calibrator.json for an already-verified version."""

        cal_path = self.root / version / "calibrator.json"
        if not cal_path.is_file():
            return None
        raw = json.loads(cal_path.read_text(encoding="utf-8"))
        cal = calibrator_from_dict(raw)
        return None if cal.name == "none" else cal

    def load_version_verified(
        self, version: str
    ) -> tuple[str, HeadStrategy, dict[str, OperatingProfile]]:
        """verify manifest and file hashes, then load head and profiles for version."""

        self.verify_version(version)
        v_dir = self.root / version
        head = _load_head(v_dir)
        raw_profiles = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        return version, head, _deserialize_profiles(raw_profiles)

    def load_estimator_verified(self, version: str) -> tuple[str, Any, dict[str, Any]]:
        """verify hashes, then load an estimator model (head.json) and policy (profiles.json)."""

        from hybrid_classifier.estimators.ridge import RidgeEnsemble

        self.verify_version(version)
        v_dir = self.root / version
        try:
            model = RidgeEnsemble.load(v_dir)
            policy = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise ManifestHashMismatchError(
                f"{self.classifier}/{version}: estimator artifact unreadable: {exc}"
            ) from exc
        if not isinstance(policy, dict) or policy.get("task") != "estimator":
            raise ValueError(
                f"{self.classifier}/{version}: artifact is not an estimator artifact"
            )
        return version, model, policy

    def load_current_estimator(self) -> tuple[str, Any, dict[str, Any]]:
        version = self.current_version()
        if version is None:
            raise FileNotFoundError(f"No current artifact promoted for estimator {self.classifier!r}")
        return self.load_estimator_verified(version)

    def load_current(self) -> tuple[str, HeadStrategy, dict[str, OperatingProfile]]:
        version = self.current_version()
        if version is None:
            raise FileNotFoundError(f"No current artifact promoted for classifier {self.classifier!r}")
        return self.load_version_verified(version)

    def rollback(self, target_version: str | None = None) -> str:
        versions = self.list_versions()
        if not versions:
            raise RuntimeError(f"No artifact versions available for {self.classifier!r}")
        if target_version is None:
            current = self.current_version()
            if current is None or current not in versions:
                target_version = versions[-1]
            else:
                idx = versions.index(current)
                if idx == 0:
                    raise RuntimeError(
                        f"Cannot rollback {self.classifier!r}: already at earliest version {current}"
                    )
                target_version = versions[idx - 1]
        self._swap_current(target_version)
        return target_version
