# two-loop manifests and lineage

This document specifies the strict two-loop contract used by hybrid-classifier
training waves, and the `WaveManifest` and `ShardManifest` records that carry
lineage between the outer coordinator and the inner shard loops.

## two-loop contract

Every training job runs through the same two loops:

- The outer loop (`TwoLoopCoordinator` in `loop/coordinator.py`) writes a
  `WaveManifest`, admits one host governor slot per shard, runs the inner
  shard, records its `ShardManifest`, and releases the slot.
- The inner loop is one of the five task loops: `LoopPipeline` (binary),
  `EstimatorLoop`, `MulticlassLoop`, `RankerLoop`, and `PairwiseLoop`.

`n_shards=1` is the standard single-shard path for small or one-shot jobs.
`n_shards=N` is a multi-shard wave. Both use the same lifecycle:

```
WaveManifest -> HostGovernor.admit(...) -> inner shard -> ShardManifest
```

Inner shards never self-promote inside a wave. Each loop's `run(...)` accepts
`promote=False`, which stages the candidate but leaves the current version
untouched and reports `decision="shadow"` when the gate would have promoted.
The shard context handed to a runner always carries `promote=False`.
promotion belongs to the collate barrier (a later change).

The host governor (`governor/`) sits outside both loops and is the only
admission gate. A shard refused by the governor is recorded as
`quarantined` with the governor reason; a shard that raises is recorded as
`failed`. A missing shard is listed by `WaveManifest.missing_shard_ids()`
and is never treated as zero errors.

## lineage envelope

`LineageEnvelope` is the join key shared by wave and shard records:

| field | meaning |
|---|---|
| `run_id` | id of the producing run |
| `artifact_version` | candidate or current artifact version, if any |
| `schema_version` | manifest schema, currently `two-loop-manifest/1` |
| `producer_loop` | `binary`, `multiclass`, `estimator`, `ranker`, `pairwise`, or `wave_coordinator` |
| `wave_id` | wave the record belongs to |
| `parent_run_id` | coordinator run id for shard records, optional |

Each loop result type and each loop class exposes `lineage(...)` and
`to_shard_manifest(...)`. `build_shard_manifest_from_loop_result(...)` adapts
any of the five result types.

## file references

`ArtifactFileRef` stores `rel_path`, `sha256`, and `size_bytes`.
`rel_path` must be a normalized POSIX relative path: `/` separators only,
never absolute, never a Windows drive path, and never `.`, `..`, or empty
segments. This keeps manifests portable when shards sync between Linux and
Windows hosts.

`ProbabilityArtifactSet` holds optional refs for the standardized `oof`,
`val`, and `test` probability or score files (JSONL or JSON), so collate can
blend heterogeneous shards.

## shard manifest

`ShardManifest` fields: `schema_version`, `wave_id`, `shard_id`,
`classifier`, `task_type`, `status`, `n_samples`, `label_coverage`,
`metrics`, `lease_id`, `env_id`, `host_class`, `group_col`,
`cv_strategy`, `lineage`, `prob_files`, `artifact_refs`, `error`,
`created_at`.

`status` is one of:

- `completed`: shard finished normally.
- `failed`: shard raised or errored.
- `quarantined`: shard was refused admission or excluded.
- `shadow_only`: non-promoting shadow run, recorded first-class.
- `paused_for_debug`: non-promoting run held for debugging (for example a
  non-positive delta versus the champion), recorded first-class rather than
  as a failure.

`save(path)` writes atomically (temp file, fsync, replace). `save` and
`load` reject non-finite metric values and invalid paths.

## wave manifest

`WaveManifest` fields: `schema_version`, `wave_id`, `classifier`,
`task_type`, `n_shards` (>= 1), `expected_shard_ids`,
`quorum_min_shards`, `strict_quorum` (default true), `frozen_val_ref`,
`frozen_test_ref`, `shadow_only`, `group_col`, `cv_strategy`,
`lineage`, `shards`, `created_at`, `updated_at`.

The frozen validation ref is the split used for later threshold
recalibration; the frozen test ref is scored once. `group_col` and
`cv_strategy` record grouped or leave-one-group-out cross validation.

## ledger rollup

`WaveManifest` and `ShardManifest` are the per-wave mechanical record.
The cross-wave operational ledger (`hc-loops-ledger/1`) stays a thin rollup.
`thin_ledger_entry(wave_manifest_path)` returns `wave_id`, `classifier`,
`loop`, `n_shards`, `shadow_only`, `wave_manifest_path`, shard counts,
status counts, and lineage, without duplicating per-shard state. Pass
`ledger_root` to store `wave_manifest_path` as a POSIX relative path.
