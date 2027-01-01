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

`HostGovernor.admit()` also enforces a cpu thread budget under the host lock:
the sum of `reserved_cpu_threads` on active leases plus
`ResourceReservation.cpu_threads` must not exceed
`ResourceLimits.max_cpu_threads`. An excess request is denied with bottleneck
`cpu_threads`, even when worker slots remain. If `max_cpu_threads` is omitted,
the budget is the host cpu count (or 1 if unknown). Explicit reservations and
configured budgets must be integers >= 1; the legacy default
`cpu_threads=0` reserves no explicit cpu threads. Releasing a lease, or
reaping an expired lease or one whose process died, restores its cpu threads.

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

## collate barrier

`hc collate --wave-manifest PATH` runs the outer-loop collate barrier
(`hybrid_classifier.loop.collate_barrier`). Shards never promote themselves.

Quorum and quarantine:

- every `expected_shard_id` must be present. Under `strict_quorum` (default
  true, `--strict-quorum` / `--no-strict-quorum`) a missing shard is an
  explicit failure and is listed in `missing_shards` and `quarantined_shards`.
  It is never treated as zero errors.
- `--no-strict-quorum` admits the wave when admitted shards reach
  `quorum_min_shards`.
- shards with status `failed` or `quarantined`, zero label coverage, a missing
  artifact, or a sha256 or size mismatch are quarantined with a reason.
- status `shadow_only` yields verdict `shadow_only`. Status `paused_for_debug`
  yields verdict `paused_for_debug`. `--shadow-only` forces `shadow_only`.

Frozen-validation recalibration:

- probabilities are recalibrated with `none`, `temperature` (default), or
  `platt`. isotonic calibration is not allowed.
- `ThresholdBand` is fitted for profiles `recall`, `balanced`, and `precision`
  strictly on the frozen validation split (`frozen_val_ref`).
- final metrics are scored on the separate frozen test split
  (`frozen_test_ref`). No parameter is fitted on the test holdout.
- `source_vs_class_precedence` chooses the band when a row has both a
  per-source band and a per-class band: `source_overrides_class` (default,
  matching hc 0.2.4 where source_bands overrides class_bands),
  `class_overrides_source`, or `most_conservative` (the higher accept edge).

Cross-host reload check:

- `--require-reload-zero` compares reloaded scores (`--reload-scores`, default
  `reload_scores.jsonl` beside the wave manifest) with the recorded frozen
  validation scores. The max absolute difference must be within tolerance
  `0.0`. A mismatch or a missing reload file fails closed with verdict
  `rejected`.

The barrier writes a `CollateSummary` to `--json-out` with `wave_id`,
`quorum_passed`, `admitted_shards`, `quarantined_shards`, `missing_shards`,
`winner_shard_id`, `calibration_method`, `recalibrated_profiles`,
`drift_gate_report`, `verdict` (`promote`, `shadow_only`, `paused_for_debug`,
or `rejected`), and `lineage`.

## deterministic drift floor gates

`hybrid_classifier.loop.drift_gates` applies exact rules, never a learned
model. Each check returns an explicit pass or fail record. Missing evidence
fails closed (`missing_slice`, `missing_lineage`, `missing_history`,
`missing_metric`) rather than passing silently. A failed drift gate holds the
wave as `paused_for_debug` instead of promoting it.

- holdout floor: frozen test `micro_f1` must be at least
  `--min-holdout-metric`.
- max step delta: the largest absolute step in `--history` must not exceed
  `--max-step-delta`.
- flip-flop: over `flip_flop_window` (default 3) recent deltas, alternating
  signs (`+`, `-`, `+` or `-`, `+`, `-`) fail.
- routing envelope: `accept`, `gray`, and `reject` rates must stay inside the
  configured bounds.
- slice gates: repeatable `--slice-gate NAME:METRIC:MIN_DELTA`, including
  stratified `gold` and `llm_judge` slices and custom named slices. The
  candidate slice metric minus the baseline slice metric (`--baseline-slices`)
  must be at least `MIN_DELTA`. A missing slice fails as `missing_slice`.
- lineage join: when `require_lineage_join` is true (default), each admitted
  shard lineage must join the wave lineage on `schema_version`,
  `artifact_version`, and `wave_id`, and `parent_run_id` must match the wave
  `run_id` when set. An absent wave or incomplete lineage fails as
  `missing_lineage`. The collate barrier excludes failed and quarantined
  shards from this check because they do not contribute to the result. A
  direct call to `evaluate_drift_gates` checks every present expected shard
  unless `admitted_shard_ids` is passed.

Stance: quorum and drift gates block promotion, so they prefer a false hold
(paused or rejected) over a false promotion. Slice discovery is not the goal
here; the gates are precision-biased toward refusing incomplete evidence.
