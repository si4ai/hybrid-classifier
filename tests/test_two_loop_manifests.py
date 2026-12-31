"""tests for the strict two-loop contract, wave/shard manifests, and lineage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from hybrid_classifier.governor import HostGovernor, ResourceLimits
from hybrid_classifier.loop.coordinator import ShardContext, TwoLoopCoordinator
from hybrid_classifier.loop.manifests import (
    MANIFEST_SCHEMA_VERSION,
    ArtifactFileRef,
    LineageEnvelope,
    ProbabilityArtifactSet,
    ShardManifest,
    WaveManifest,
    thin_ledger_entry,
)
from hybrid_classifier.models import ResourceSnapshot

SHA_A = "a" * 64
SHA_B = "b" * 64


def _ref(rel: str = "shards/shard-000/oof.jsonl", sha: str = SHA_A) -> ArtifactFileRef:
    return ArtifactFileRef(rel_path=rel, sha256=sha, size_bytes=12)


def _lineage(wave_id: str = "wave-1", producer: str = "binary", run_id: str = "run-1") -> LineageEnvelope:
    return LineageEnvelope(
        run_id=run_id,
        artifact_version="v0003",
        schema_version=MANIFEST_SCHEMA_VERSION,
        producer_loop=producer,
        wave_id=wave_id,
    )


def _shard(status: str = "completed", shard_id: str = "shard-000", wave_id: str = "wave-1") -> ShardManifest:
    return ShardManifest(
        wave_id=wave_id,
        shard_id=shard_id,
        classifier="demo",
        task_type="binary",
        status=status,  # type: ignore[arg-type]
        lineage=_lineage(wave_id),
        n_samples=10,
        label_coverage=0.9,
        metrics={"micro_f1": 0.8},
        prob_files=ProbabilityArtifactSet(oof=_ref(), val=_ref("shards/shard-000/val.jsonl", SHA_B)),
        artifact_refs=[_ref("artifacts/model.json")],
    )


def _wave(n: int = 1) -> WaveManifest:
    return WaveManifest(
        wave_id="wave-1",
        classifier="demo",
        task_type="binary",
        n_shards=n,
        expected_shard_ids=tuple(f"shard-{i:03d}" for i in range(n)),
        lineage=_lineage(producer="wave_coordinator", run_id="coord-1"),
        frozen_val_ref=_ref("frozen/val.jsonl"),
        frozen_test_ref=_ref("frozen/test.jsonl", SHA_B),
        group_col="repo",
        cv_strategy="leave_one_group_out",
    )


def _snapshot(stage: str, classifier: str | None) -> ResourceSnapshot:
    return ResourceSnapshot(
        stage=stage,
        classifier=classifier,
        cpu_percent=5.0,
        ram_used_mb=100.0,
        ram_total_mb=16000.0,
        disk_free_gb=50.0,
        open_fds=1,
        fd_limit=100,
    )


def test_shard_and_wave_manifest_round_trip(tmp_path: Path) -> None:
    shard = _shard()
    shard_path = shard.save(tmp_path / "shard.json")
    assert ShardManifest.load(shard_path).to_dict() == shard.to_dict()
    assert not list(tmp_path.glob(".*.tmp"))

    wave = _wave(2)
    wave.record_shard(_shard(shard_id="shard-000"))
    wave_path = wave.save(tmp_path / "wave_manifest.json")
    loaded = WaveManifest.load(wave_path)
    assert loaded.to_dict() == wave.to_dict()
    assert loaded.missing_shard_ids() == ("shard-001",)
    assert loaded.quorum_min_shards == 2
    assert loaded.strict_quorum is True

    with pytest.raises(ValueError):
        _wave(0)


@pytest.mark.parametrize(
    "bad",
    ["../escape.json", "a/../../b.json", "/abs/path.json", "C:/win/path.json", "C:\\win.json", "a\\\\b.json", "./a.json", "a//b.json", ""],
)
def test_artifact_ref_rejects_non_posix_relative_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        ArtifactFileRef(rel_path=bad, sha256=SHA_A, size_bytes=1)


def test_artifact_ref_from_file_is_posix_relative(tmp_path: Path) -> None:
    target = tmp_path / "waves" / "w1" / "oof.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text('{"p": 0.5}\n', encoding="utf-8")
    ref = ArtifactFileRef.from_file(target, root=tmp_path)
    assert ref.rel_path == "waves/w1/oof.jsonl"
    assert ref.size_bytes == target.stat().st_size
    with pytest.raises(ValueError):
        ArtifactFileRef(rel_path="ok.json", sha256="not-a-hash", size_bytes=1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_shard_manifest_rejects_non_finite_floats(bad: float, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ShardManifest(
            wave_id="wave-1",
            shard_id="shard-000",
            classifier="demo",
            task_type="binary",
            status="completed",
            lineage=_lineage(),
            metrics={"auc": bad},
        )
    with pytest.raises(ValueError):
        ShardManifest(
            wave_id="wave-1",
            shard_id="shard-000",
            classifier="demo",
            task_type="binary",
            status="completed",
            lineage=_lineage(),
            label_coverage=bad,
        )
    # tampered file with NaN literal is rejected on load
    path = _shard().save(tmp_path / "s.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["metrics"]["micro_f1"] = "nan-placeholder"
    path.write_text(json.dumps(raw).replace('"nan-placeholder"', "NaN"), encoding="utf-8")
    with pytest.raises(ValueError):
        ShardManifest.load(path)


def test_shard_verdicts_include_shadow_and_paused_for_debug() -> None:
    for verdict in ("completed", "failed", "quarantined", "shadow_only", "paused_for_debug"):
        assert _shard(status=verdict).status == verdict
    with pytest.raises(ValueError):
        _shard(status="promoted")


def _results():
    from hybrid_classifier.estimators.loop import EstimatorLoopResult
    from hybrid_classifier.loop.pipeline import LoopResult
    from hybrid_classifier.tasks.multiclass_task import MulticlassLoopResult
    from hybrid_classifier.tasks.ranker_task import RankerLoopResult

    split = {"train_items": 80, "heldout_items": 20, "manifest_hash": "h"}
    return {
        "binary": LoopResult(
            run_id="run-bin", classifier="demo", decision="promote",
            candidate_version="v1", incumbent_version=None, current_version="v1",
            trainer="linear", split=split, candidate_eval={"micro_f1": 0.7, "note": "x"},
        ),
        "estimator": EstimatorLoopResult(
            run_id="run-est", classifier="demo", task="estimator", decision="promote",
            candidate_version="v2", incumbent_version=None, current_version="v2",
            profile="balanced", split=split, candidate_eval={"mae": 0.2},
        ),
        "multiclass": MulticlassLoopResult(
            run_id="run-mc", classifier="demo", task="multiclass", decision="promote",
            candidate_version="v3", incumbent_version=None, current_version="v3",
            profile="balanced", split=split, candidate_eval={"macro_f1": 0.6},
        ),
        "ranker": RankerLoopResult(
            run_id="run-rk", classifier="demo", task="ranker", decision="promote",
            candidate_version="v4", incumbent_version=None, current_version="v4",
            profile="balanced", split=split, candidate_eval={"top1_accuracy": 0.5},
        ),
        "pairwise": LoopResult(
            run_id="run-pw", classifier="demo", decision="promote",
            candidate_version="v5", incumbent_version=None, current_version="v5",
            trainer="pairwise", split=split, candidate_eval={"auc": 0.9},
        ),
    }


def test_all_five_task_loops_emit_shard_manifests_with_lineage(tmp_path: Path) -> None:
    from hybrid_classifier.estimators.loop import EstimatorLoop
    from hybrid_classifier.loop.pipeline import LoopPipeline
    from hybrid_classifier.tasks.multiclass_task import MulticlassLoop
    from hybrid_classifier.tasks.pairwise.loop import PairwiseLoop
    from hybrid_classifier.tasks.ranker_task import RankerLoop

    loops = {
        "binary": LoopPipeline,
        "estimator": EstimatorLoop,
        "multiclass": MulticlassLoop,
        "ranker": RankerLoop,
        "pairwise": PairwiseLoop,
    }
    results = _results()
    for producer, result in results.items():
        loop = loops[producer].__new__(loops[producer])
        lineage = loop.lineage(result, wave_id="wave-7", parent_run_id="coord-7")
        shard = loop.to_shard_manifest(result, wave_id="wave-7", shard_id="shard-000", parent_run_id="coord-7")
        assert isinstance(shard, ShardManifest)
        assert shard.lineage.join_key() == lineage.join_key()
        assert lineage.producer_loop == producer
        assert lineage.wave_id == "wave-7"
        assert lineage.parent_run_id == "coord-7"
        assert lineage.schema_version == MANIFEST_SCHEMA_VERSION
        assert lineage.run_id == result.run_id
        assert lineage.artifact_version == result.candidate_version
        assert shard.n_samples == 100
        assert shard.label_coverage == 1.0
        assert shard.status == "completed"
        assert all(isinstance(v, float) for v in shard.metrics.values())
        loaded = ShardManifest.load(shard.save(tmp_path / f"{producer}.json"))
        assert loaded.lineage.join_key() == lineage.join_key()
        # result-level methods agree with loop-level methods
        assert result.to_shard_manifest(
            wave_id="wave-7", shard_id="shard-000", producer_loop=producer, parent_run_id="coord-7"
        ).lineage.join_key() == lineage.join_key()


def _coordinator(tmp_path: Path, max_workers: int = 4) -> TwoLoopCoordinator:
    gov = HostGovernor(
        ResourceLimits(max_workers=max_workers),
        snapshot_provider=_snapshot,
        env_id="env-test",
        state_dir=tmp_path / "gov",
    )
    return TwoLoopCoordinator(gov, tmp_path / "waves")


def _runner_from_results(producer: str = "binary"):
    seen: list[ShardContext] = []

    def run(ctx: ShardContext):
        seen.append(ctx)
        assert ctx.promote is False
        result = _results()[producer]
        result.run_id = f"{result.run_id}-{ctx.shard_id}"
        return result

    return run, seen


@pytest.mark.parametrize("n_shards", [1, 3])
def test_coordinator_runs_single_and_multi_shard_waves(tmp_path: Path, n_shards: int) -> None:
    coord = _coordinator(tmp_path)
    runner, seen = _runner_from_results("multiclass")
    wave = coord.run_wave(
        runner, classifier="demo", task_type="multiclass", n_shards=n_shards, wave_id=f"wave-n{n_shards}"
    )
    assert wave.n_shards == n_shards
    assert len(seen) == n_shards
    assert set(wave.shards) == set(wave.expected_shard_ids)
    assert wave.missing_shard_ids() == ()
    for shard_id, shard in wave.shards.items():
        assert shard.status == "completed"
        assert shard.lease_id is not None
        assert shard.lineage.producer_loop == "multiclass"
        assert shard.lineage.parent_run_id == wave.lineage.run_id
        assert coord.shard_manifest_path(wave.wave_id, shard_id).exists()
    assert wave.lineage.producer_loop == "wave_coordinator"
    loaded = WaveManifest.load(coord.wave_manifest_path(wave.wave_id))
    assert loaded.to_dict() == wave.to_dict()
    assert coord.governor.list_active_slots() == []

    entry = coord.ledger_entry(wave.wave_id, ledger_root=tmp_path)
    assert entry["schema"] == "hc-loops-ledger/1"
    assert entry["wave_manifest_path"] == f"waves/wave-n{n_shards}/wave_manifest.json"
    assert entry["recorded_shards"] == n_shards
    assert entry["missing_shards"] == 0
    assert "shards" not in entry
    assert thin_ledger_entry(coord.wave_manifest_path(wave.wave_id))["wave_id"] == wave.wave_id


def test_coordinator_records_shadow_and_paused_for_debug_first_class(tmp_path: Path) -> None:
    coord = _coordinator(tmp_path)
    runner, _ = _runner_from_results("ranker")
    shadow = coord.run_wave(
        runner, classifier="demo", task_type="ranker", n_shards=2, wave_id="wave-shadow", shadow_only=True
    )
    assert shadow.shadow_only is True
    assert {s.status for s in shadow.shards.values()} == {"shadow_only"}

    paused = coord.run_wave(
        runner, classifier="demo", task_type="ranker", n_shards=1, wave_id="wave-paused", paused_for_debug=True
    )
    assert {s.status for s in paused.shards.values()} == {"paused_for_debug"}
    assert WaveManifest.load(coord.wave_manifest_path("wave-paused")).shards["shard-000"].status == "paused_for_debug"


def test_coordinator_records_failed_and_refused_shards_explicitly(tmp_path: Path) -> None:
    coord = _coordinator(tmp_path, max_workers=1)

    def boom(ctx: ShardContext):
        raise RuntimeError("shard crashed")

    wave = coord.run_wave(boom, classifier="demo", task_type="binary", n_shards=2, wave_id="wave-fail")
    assert {s.status for s in wave.shards.values()} == {"failed"}
    assert all("shard crashed" in (s.error or "") for s in wave.shards.values())
    assert coord.governor.list_active_slots() == []

    coord.governor.set_drain(True)
    drained = coord.run_wave(
        boom, classifier="demo", task_type="binary", n_shards=1, wave_id="wave-drain"
    )
    shard = drained.shards["shard-000"]
    assert shard.status == "quarantined"
    assert "drain" in (shard.error or "")
