"""persist the winning hc search champion as a reloadable artifact version.

The champion is refit exactly as its trial was (same train rows, encoder,
head, calibration, and tuned bands) and written through ArtifactStore as a
new version directory. The version is published with status
"search_champion" and the current pointer is left untouched, so search never
changes what hc serve or hc predict load; a later promotion can point current
at the saved version without retraining. A fine-tuned encoder checkpoint is
copied into the version directory (encoder_checkpoint/) and covered by the
manifest file hashes.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

from hybrid_classifier.encoders.finetune import FineTunedEncoder
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.protocols import HeadStrategy
from hybrid_classifier.runtime.artifacts import ArtifactStore, sha256_file
from hybrid_classifier.search.protocol import TrialSpec

CHAMPION_STATUS = "search_champion"
ENCODER_CHECKPOINT_DIR = "encoder_checkpoint"
RECIPE_FILE = "recipe.json"


@dataclass(frozen=True)
class FittedCandidate:
    """a search recipe refit on the train split, ready to score or persist."""

    encoder: Any
    head: HeadStrategy
    profiles: Mapping[str, OperatingProfile]
    profile_name: str
    calibrator: Any
    fit_split: str


@dataclass(frozen=True)
class ChampionArtifact:
    """location and identity of a persisted search champion."""

    trial_id: str
    version: str
    path: str
    encoder_checkpoint: str | None
    current_unchanged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "version": self.version,
            "path": self.path,
            "encoder_checkpoint": self.encoder_checkpoint,
            "status": CHAMPION_STATUS,
            "current_unchanged": self.current_unchanged,
        }


def _hash_tree(root: Path, base: Path) -> dict[str, str]:
    return {
        p.relative_to(base).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def persist_champion(
    *,
    artifact_dir: str | Path,
    classifier: str,
    spec: TrialSpec,
    fitted: FittedCandidate,
    seed: int,
) -> ChampionArtifact:
    """write the fitted champion into artifacts/<classifier>/vNNNN without swapping current."""

    store = ArtifactStore(artifact_dir, classifier)
    current_before = store.read_current_target()
    calibrator = fitted.calibrator
    staging_dir, file_hashes = store.stage_version(
        fitted.head,
        fitted.profiles,
        calibrator=calibrator if getattr(calibrator, "name", "none") != "none" else None,
    )
    hashes = dict(file_hashes)
    checkpoint_rel: str | None = None
    try:
        if isinstance(fitted.encoder, FineTunedEncoder):
            ckpt_dir = staging_dir / ENCODER_CHECKPOINT_DIR
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            fitted.encoder.save(ckpt_dir)
            hashes.update(_hash_tree(ckpt_dir, staging_dir))
            checkpoint_rel = ENCODER_CHECKPOINT_DIR
        recipe = {
            "trial_id": spec.trial_id,
            "config_key": spec.config_key,
            "seed": int(seed),
            "trial_seed": int(spec.seed),
            "data_fraction": float(spec.data_fraction),
            "encoder": dict(spec.encoder),
            "head": dict(spec.head),
            "profile": spec.profile,
            "operating_profile": fitted.profile_name,
            "hyperparams": dict(spec.hyperparams),
            "calibration_fit_split": fitted.fit_split,
            "encoder_checkpoint": checkpoint_rel,
        }
        recipe_path = staging_dir / RECIPE_FILE
        recipe_path.write_text(json.dumps(recipe, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        hashes[RECIPE_FILE] = sha256_file(recipe_path)
        version = store.publish_staged(
            staging_dir,
            fitted.head,
            fitted.profiles,
            hashes,
            status=CHAMPION_STATUS,
            manifest_extra={
                "source": "search",
                "trial_id": spec.trial_id,
                "encoder_checkpoint": checkpoint_rel,
            },
        )
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    current_after = store.read_current_target()
    return ChampionArtifact(
        trial_id=spec.trial_id,
        version=version,
        path=str(store.root / version),
        encoder_checkpoint=str(store.root / version / checkpoint_rel) if checkpoint_rel else None,
        current_unchanged=current_before == current_after,
    )
