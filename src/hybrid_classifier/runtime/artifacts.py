"""Per-classifier versioned artifact store with atomic current pointer promotion."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.heads.prototype import PrototypeHead
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.protocols import HeadStrategy


def _load_head(v_dir: Path) -> HeadStrategy:
    """Load a saved head by the type recorded in head.json."""

    payload = json.loads((v_dir / "head.json").read_text(encoding="utf-8"))
    if payload.get("type") == PrototypeHead.name:
        return PrototypeHead.load(v_dir)
    return LinearLogisticHead.load(v_dir)


class ArtifactStore:
    """Manages artifacts/<classifier>/vNNN directories and an atomic current symlink."""

    def __init__(self, base_dir: str | Path, classifier: str) -> None:
        self.base_dir = Path(base_dir)
        self.classifier = classifier
        self.root = self.base_dir / classifier
        self.current_link = self.root / "current"

    def list_versions(self) -> list[str]:
        if not self.root.exists():
            return []
        versions = [
            p.name
            for p in self.root.iterdir()
            if p.is_dir() and not p.is_symlink() and p.name.startswith("v") and p.name[1:].isdigit()
        ]
        return sorted(versions, key=lambda v: int(v[1:]))

    def current_version(self) -> str | None:
        if not self.current_link.exists():
            return None
        return self.current_link.resolve().name

    def _next_version(self) -> str:
        existing = self.list_versions()
        if not existing:
            return "v0001"
        last_num = int(existing[-1][1:])
        return f"v{last_num + 1:04d}"

    def _swap_current(self, version: str) -> None:
        target = self.root / version
        if not target.is_dir():
            raise FileNotFoundError(f"Artifact version {version!r} does not exist for {self.classifier!r}")
        tmp_link = self.root / f".current.tmp.{os.getpid()}"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(version, tmp_link)
        os.replace(tmp_link, self.current_link)

    def save_and_promote(
        self,
        head: HeadStrategy,
        profiles: dict[str, OperatingProfile],
        *,
        manifest_extra: dict[str, Any] | None = None,
    ) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        version = self._next_version()
        v_dir = self.root / version
        v_dir.mkdir(parents=True, exist_ok=False)

        head.save(v_dir)

        profiles_payload = {}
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
            }
        (v_dir / "profiles.json").write_text(
            json.dumps(profiles_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        manifest = {
            "classifier": self.classifier,
            "version": version,
            "head_type": head.name,
            "labels": list(head.labels),
            "profiles": sorted(profiles.keys()),
        }
        if manifest_extra:
            manifest.update(manifest_extra)
        (v_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        self._swap_current(version)
        return version

    def load_current(self) -> tuple[str, HeadStrategy, dict[str, OperatingProfile]]:
        version = self.current_version()
        if version is None:
            raise FileNotFoundError(f"No promoted artifact found for classifier {self.classifier!r}")
        v_dir = self.root / version
        head = _load_head(v_dir)
        raw_profiles = json.loads((v_dir / "profiles.json").read_text(encoding="utf-8"))
        profiles: dict[str, OperatingProfile] = {}
        for name, p in raw_profiles.items():
            db = p["default_band"]
            default_band = ThresholdBand(
                low=float(db["low"]),
                high=float(db["high"]),
                source=str(db.get("source", "artifact")),
            )
            class_bands = {
                lbl: ThresholdBand(
                    low=float(cb["low"]),
                    high=float(cb["high"]),
                    source=str(cb.get("source", "artifact")),
                )
                for lbl, cb in p.get("class_bands", {}).items()
            }
            profiles[name] = OperatingProfile(
                name=str(p["name"]),
                preset=p["preset"],
                default_band=default_band,
                class_bands=class_bands,
                gray_fallback=p["gray_fallback"],
                preferred_error=p["preferred_error"],
                rationale=str(p.get("rationale", "")),
            )
        return version, head, profiles

    def rollback(self, target_version: str | None = None) -> str:
        versions = self.list_versions()
        if len(versions) < 2 and target_version is None:
            raise RuntimeError(f"Cannot rollback {self.classifier!r}: fewer than two versions exist")
        if target_version is None:
            cur = self.current_version()
            if cur in versions:
                idx = versions.index(cur)
                if idx == 0:
                    raise RuntimeError(f"Already at earliest version {cur!r}")
                target_version = versions[idx - 1]
            else:
                target_version = versions[-1]
        self._swap_current(target_version)
        return target_version
