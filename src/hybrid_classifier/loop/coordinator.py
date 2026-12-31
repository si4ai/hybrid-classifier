"""outer-loop coordinator for the strict two-loop contract (n_shards=1..N)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
import uuid

from hybrid_classifier.governor import HostGovernor, ResourceReservation
from hybrid_classifier.loop.manifests import (
    MANIFEST_SCHEMA_VERSION,
    ArtifactFileRef,
    LineageEnvelope,
    ShardManifest,
    ShardVerdict,
    WaveManifest,
    build_shard_manifest_from_loop_result,
    thin_ledger_entry,
)


@dataclass(frozen=True)
class ShardContext:
    """what the outer loop hands one inner shard."""

    wave_id: str
    shard_id: str
    classifier: str
    task_type: str
    parent_run_id: str
    lease_id: str | None
    env_id: str | None
    host_class: str | None
    promote: bool = False
    shadow_only: bool = False
    paused_for_debug: bool = False


ShardRunner = Callable[[ShardContext], Any]


class TwoLoopCoordinator:
    """runs n_shards=1 or n_shards=N through one WaveManifest lifecycle.

    For every shard: admit a host governor slot, run the inner shard with
    promote=False, record its ShardManifest, and release the slot. Inner shards
    never self-promote inside a wave; promotion belongs to the collate barrier.
    """

    def __init__(
        self,
        governor: HostGovernor,
        wave_dir: str | Path,
        *,
        lease_ttl_s: float = 300.0,
    ) -> None:
        self.governor = governor
        self.wave_dir = Path(wave_dir)
        self.lease_ttl_s = float(lease_ttl_s)

    def wave_manifest_path(self, wave_id: str) -> Path:
        return self.wave_dir / wave_id / "wave_manifest.json"

    def shard_manifest_path(self, wave_id: str, shard_id: str) -> Path:
        return self.wave_dir / wave_id / "shards" / f"{shard_id}.json"

    def new_wave(
        self,
        *,
        classifier: str,
        task_type: str,
        n_shards: int = 1,
        wave_id: str | None = None,
        quorum_min_shards: int | None = None,
        strict_quorum: bool = True,
        shadow_only: bool = False,
        frozen_val_ref: ArtifactFileRef | None = None,
        frozen_test_ref: ArtifactFileRef | None = None,
        group_col: str | None = None,
        cv_strategy: str | None = None,
    ) -> WaveManifest:
        wid = wave_id or f"wave-{uuid.uuid4().hex[:12]}"
        expected = tuple(f"shard-{i:03d}" for i in range(n_shards))
        return WaveManifest(
            wave_id=wid,
            classifier=classifier,
            task_type=task_type,
            n_shards=n_shards,
            expected_shard_ids=expected,
            quorum_min_shards=quorum_min_shards,
            strict_quorum=strict_quorum,
            shadow_only=shadow_only,
            frozen_val_ref=frozen_val_ref,
            frozen_test_ref=frozen_test_ref,
            group_col=group_col,
            cv_strategy=cv_strategy,
            lineage=LineageEnvelope(
                run_id=f"coord-{uuid.uuid4().hex[:12]}",
                artifact_version=None,
                schema_version=MANIFEST_SCHEMA_VERSION,
                producer_loop="wave_coordinator",
                wave_id=wid,
            ),
        )

    def _verdict_for(self, wave: WaveManifest, paused_for_debug: bool) -> ShardVerdict | None:
        if wave.shadow_only:
            return "shadow_only"
        if paused_for_debug:
            return "paused_for_debug"
        return None

    def _to_shard(
        self,
        output: Any,
        ctx: ShardContext,
        wave: WaveManifest,
        verdict: ShardVerdict | None,
    ) -> ShardManifest:
        if isinstance(output, ShardManifest):
            shard = output
            if verdict is not None and shard.status == "completed":
                shard.status = verdict
            shard.lease_id = shard.lease_id or ctx.lease_id
            shard.validate()
            return shard
        return build_shard_manifest_from_loop_result(
            output,
            wave_id=wave.wave_id,
            shard_id=ctx.shard_id,
            task_type=wave.task_type,
            producer_loop=None if wave.task_type not in (
                "binary", "multiclass", "estimator", "ranker", "pairwise"
            ) else wave.task_type,
            parent_run_id=ctx.parent_run_id,
            status=verdict,
            lease_id=ctx.lease_id,
            env_id=ctx.env_id,
            host_class=ctx.host_class,
            group_col=wave.group_col,
            cv_strategy=wave.cv_strategy,
        )

    def run_wave(
        self,
        shard_runner: ShardRunner,
        *,
        classifier: str,
        task_type: str,
        n_shards: int = 1,
        wave_id: str | None = None,
        shadow_only: bool = False,
        paused_for_debug: bool = False,
        reservation: ResourceReservation | None = None,
        shard_ids: Sequence[str] | None = None,
        **wave_options: Any,
    ) -> WaveManifest:
        """execute one wave and persist wave_manifest.json plus per-shard manifests."""

        wave = self.new_wave(
            classifier=classifier,
            task_type=task_type,
            n_shards=n_shards,
            wave_id=wave_id,
            shadow_only=shadow_only,
            **wave_options,
        )
        if shard_ids is not None:
            wave.expected_shard_ids = tuple(shard_ids)
            wave.validate()
        verdict = self._verdict_for(wave, paused_for_debug)
        parent_run_id = wave.lineage.run_id

        for shard_id in wave.expected_shard_ids:
            admission = self.governor.admit(
                classifier,
                reservation=reservation,
                ttl_s=self.lease_ttl_s,
                shard_id=shard_id,
            )
            lease = admission.lease
            ctx = ShardContext(
                wave_id=wave.wave_id,
                shard_id=shard_id,
                classifier=classifier,
                task_type=task_type,
                parent_run_id=parent_run_id,
                lease_id=None if lease is None else lease.lease_id,
                env_id=None if lease is None else lease.env_id,
                host_class=None if lease is None else lease.host_class,
                promote=False,
                shadow_only=wave.shadow_only,
                paused_for_debug=paused_for_debug,
            )
            if lease is None:
                shard = ShardManifest(
                    wave_id=wave.wave_id,
                    shard_id=shard_id,
                    classifier=classifier,
                    task_type=task_type,
                    status="quarantined",
                    lineage=LineageEnvelope(
                        run_id=f"refused-{uuid.uuid4().hex[:12]}",
                        artifact_version=None,
                        schema_version=MANIFEST_SCHEMA_VERSION,
                        producer_loop=task_type,
                        wave_id=wave.wave_id,
                        parent_run_id=parent_run_id,
                    ),
                    error=f"governor {admission.decision.action}: {admission.decision.reason}",
                )
            else:
                try:
                    output = shard_runner(ctx)
                    shard = self._to_shard(output, ctx, wave, verdict)
                except Exception as exc:  # a crashed shard is an explicit failure
                    shard = ShardManifest(
                        wave_id=wave.wave_id,
                        shard_id=shard_id,
                        classifier=classifier,
                        task_type=task_type,
                        status="failed",
                        lineage=LineageEnvelope(
                            run_id=f"failed-{uuid.uuid4().hex[:12]}",
                            artifact_version=None,
                            schema_version=MANIFEST_SCHEMA_VERSION,
                            producer_loop=task_type,
                            wave_id=wave.wave_id,
                            parent_run_id=parent_run_id,
                        ),
                        lease_id=lease.lease_id,
                        env_id=lease.env_id,
                        host_class=lease.host_class,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                finally:
                    self.governor.release_slot(lease)
            shard.save(self.shard_manifest_path(wave.wave_id, shard_id))
            wave.record_shard(shard)

        wave.save(self.wave_manifest_path(wave.wave_id))
        return wave

    def ledger_entry(self, wave_id: str, *, ledger_root: str | Path | None = None) -> dict[str, Any]:
        return thin_ledger_entry(self.wave_manifest_path(wave_id), ledger_root=ledger_root)
