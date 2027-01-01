# three-layer concurrent loop (0.2.1)

This page describes the 0.2.1 loop code and the SPIN model that checks its
concurrency rules. The pointer and scheduler diagrams below are SPIN-verified by
protocol C, `docs/protocol/hc_loop.pml`, which `verify/spin/run.sh` checks. The CI
job `protocol_conformance` runs that script, plus the code-to-protocol tests in
`tests/loop/test_loop_3layer_concurrency.py`, whenever a protocol, loop, or scheduler
path changes (selected by `protocol_select`).

The loop primitives are library API (`hybrid_classifier.loop`). There is no
`hc loop` subcommand for tracks, the scheduler, the allocator, or the governor;
`hc loop run` and `hc loop rollback` still run the five-stage pipeline.

## 1. three layers

Each classifier owns its own tracks, dataset snapshots, and pointers, so pausing
one classifier's training does not stop another classifier. The outer scheduler
picks which classifiers train next. Each host runs its own resource governor.

```mermaid
flowchart TB
    subgraph OUTER["outer layer: MultiClassifierScheduler"]
        SCH["rank classifiers<br/>fresh dataset_vN, gain per hour, gap to target<br/>aging bonus, starvation guard"]
        SKIP["skip paused_for_debug<br/>skip unchanged and at target"]
    end

    subgraph HOST["per-machine layer: ResourceGovernor"]
        GOV["CPU, RAM, VRAM, disk headroom<br/>tier tight | normal | burst<br/>recommended workers"]
        LEASE["multi-host lease files<br/>O_CREAT | O_EXCL, TTL, reap expired"]
    end

    subgraph PER["per-classifier layer: 3 concurrent tracks"]
        direction LR
        A["track A<br/>serve v_live<br/>score v_shadow"]
        B["track B<br/>collect and curate<br/>publish dataset_v(N+1)"]
        C["track C<br/>search, train, calibrate<br/>diagnose, gate"]
    end

    ALLOC["StrategyAllocator<br/>explore | balanced | exploit<br/>exponential backoff + regime reset"]

    SCH --> GOV
    GOV -->|"allowed workers"| C
    GOV --> LEASE
    SKIP -.-> SCH
    ALLOC --> C
    B -->|"immutable dataset_vN"| C
    C -->|"gate: paused_for_debug"| SKIP
    C -->|"candidate -> v_shadow"| A
    A -->|"gray-zone and shadow disagreements"| B
```

Layer summary, from the code:

| layer | code | behavior |
| --- | --- | --- |
| per-classifier | `loop/tracks.py`: `AtomicPointerStore`, `DatasetSnapshot` | tracks A, B, and C share one `pointers.json` per classifier; dataset snapshots are written once to `snapshots/dataset_vN.json` |
| outer scheduler | `loop/scheduler.py`: `MultiClassifierScheduler` | scores each classifier by fresh data (+2.0), gain per hour, gap to target, and an aging bonus (0.5 per waiting cycle); a classifier waiting 3 cycles gets a large boost; skips `paused_for_debug`, and skips classifiers with no fresh data that already meet target |
| per-machine governor | `loop/governor.py`: `ResourceGovernor` | refuses dispatch when disk is below 1.0 GB free or CPU, RAM, or VRAM is at or above 85%; otherwise grants 1 worker at pressure >= 0.75 (tight), up to half of `max_workers` at pressure >= 0.45 (normal), or the requested workers below that (burst); leases use exclusive file creation with a default TTL of 300 s |

The scheduler runs dispatched classifiers one after another and records a
failure per classifier, so one classifier's exception does not stop the others.
When the governor refuses, every eligible classifier is deferred and its waiting
count grows.

## 2. three concurrent tracks and pointer transitions (SPIN-verified)

Tracks A and B never wait for track C. Track C reads one immutable snapshot,
and every pointer change is a compare-and-swap on `pointer_generation`.

```mermaid
stateDiagram-v2
    [*] --> serving
    state "track A: v_live serves, v_shadow scores silently" as serving
    state "track B: dataset_v(N+1) published, active version advanced" as snapshot
    state "track C: v_candidate staged" as staged
    state "v_shadow set, track C idle" as shadow
    state "v_shadow swapped into v_live, previous_live kept" as live
    state "track C paused_for_debug" as paused
    state "track C needs_more_data" as moredata

    serving --> snapshot: track B publish_snapshot
    snapshot --> staged: track C stage_candidate (fresh dataset_version + eval_hash, CAS)
    staged --> shadow: gate promote_shadow: promote_to_shadow (CAS)
    shadow --> live: gate promote_live after shadow passes: promote_shadow_to_live (CAS)
    live --> serving: track A reads new v_live
    staged --> paused: gate paused_for_debug: set_track_c_state
    staged --> moredata: gate needs_more_data: set_track_c_state
    paused --> serving: tracks A and B keep running
    paused --> staged: resume_track_c -> idle
    moredata --> snapshot: track B adds labels or hard negatives
    moredata --> staged: resume_track_c -> idle
    live --> serving: rollback_live restores previous_live (CAS)
```

Rules enforced by `AtomicPointerStore`:

- `publish_snapshot` requires `dataset_version` to be exactly the active version
  plus 1, and refuses to overwrite an existing `dataset_vN.json`. It works while
  track C is `paused_for_debug`.
- `stage_candidate` and `promote_to_shadow` reject a bundle whose
  `dataset_version` or `eval_hash` differs from the active snapshot
  (`StaleBundleError`), and raise when track C is `paused_for_debug`.
- Every writer takes the per-classifier lock and, when given
  `expected_generation`, fails with `PointerConflictError` if
  `pointer_generation` moved. `promote_shadow_to_live` can also require
  `expected_shadow`.
- `promote_shadow_to_live` moves `v_shadow` into `v_live`, clears `v_shadow`,
  and stores the old live version in `previous_live`. `rollback_live` restores
  `previous_live` (or a named target) and clears `v_shadow` by default.
- Track C states are `idle`, `running`, `paused_for_debug`, and
  `needs_more_data`. Only `paused_for_debug` blocks staging and shadow
  promotion in the pointer store. `resume_track_c` returns track C to `idle`.
- Track A reads `read_serving_pointers`, one atomic JSON snapshot of
  `v_live`, `v_shadow`, and `pointer_generation`.

### what protocol C checks

`docs/protocol/hc_loop.pml` models a track A reader, a track B snapshot
publisher, a track C trainer and promoter, a rollback and pause writer, and a
two-classifier outer scheduler. Its invariants:

| invariant | meaning |
| --- | --- |
| C1 | no torn pointer swap; the reader sees valid versions and a non-decreasing generation |
| C2 | dataset snapshots are immutable, and stale bundles are rejected |
| C3 | `paused_for_debug` halts track C only; tracks A and B continue |
| C4 | a stale promotion cannot overwrite a rollback |
| C5 | the outer scheduler does not starve the slower classifier (aging guard) |

Liveness properties: `c_track_a_liveness` (a track A read always finishes) and
`c_no_starvation` (the slower classifier eventually runs). Four mutation
switches must fail: `MUT_SKIP_CAS`, `MUT_ALLOW_STALE_BUNDLE`,
`MUT_PAUSE_BLOCKS_TRACK_A`, and `MUT_NO_STARVATION_AGING`.

Local run of `bash verify/spin/run.sh` on `release/0.2.1` (`af311ab`): 21 checks
matched their expectation, 0 mismatches, including all 7 protocol C checks.

Model limits: the model abstracts versions to small integers, bounds datasets
to 2 new snapshots and the scheduler to 2 classifiers and 3 cycles, and does not
model `v_candidate`, `needs_more_data`, the governor, or the allocator. Those
are covered by the code-to-protocol tests in
`tests/loop/test_loop_3layer_concurrency.py`.

## 3. cycle derivatives and the track C gate

`compute_cycle_progress` reports, per cycle, the first derivative
(`delta_metric`), gain per compute-hour (`rate_per_hour`), the second
derivative (`acceleration`), and the train-eval gap. `evaluate_cycle_gate`
then returns one action:

| action | condition |
| --- | --- |
| `needs_more_data` | `min_class_support` is below the floor (default 5) |
| `promote_live` | shadow verified, and the metric clears the target or improved |
| `promote_shadow` | metric clears the target and did not drop below `min_delta` |
| `paused_for_debug` | diverse exploration is exhausted, and the metric regressed or stayed flat for `max_flat_cycles` (default 2) |
| `continue` | otherwise |

`evaluate_profiles_single_pass` scores `recall`, `balanced`, and
`precision` from one set of scores. `resolve_profile_thresholds` lets a CLI
profile override the `.toml` profile.

## 4. explore-vs-exploit allocation and exponential backoff

`StrategyAllocator` picks strategies from the gap between the target and the
current metric, and from the governor's resource tier.

| mode | gap to target | strategy pool | strategies by tier (tight / normal / burst) |
| --- | --- | --- | --- |
| `exploit` | <= 0.02 | `local_search`, `bayesian` | 1 / 2 / 2 |
| `balanced` | between 0.02 and 0.10 | `halving`, `bayesian`, `bandit`, `local_search`, `monte_carlo` | 2 / 4 / all in pool |
| `explore` | >= 0.10 | all 8, least-run first | 2 / 5 / all 8 |

A strategy that neither improves the top K nor adds complementary coverage backs
off: its wait grows 1 -> 2 -> 4 -> 8 cycles, capped by `max_backoff` (default 8).
It is never dropped for good, and deferred strategies still count down so a
periodic probe fires. A winner resets its wait to 1. All backoffs reset when the
regime changes: dataset rows grow by at least 20%, a class or hard negative is
added, the feature signature changes, or a debug pause is resumed.
