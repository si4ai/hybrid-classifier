# SPIN models of the hybrid-classifier concurrency and safety protocols

Small models of the `hybrid-classifier` concurrency, verification, and wave-collation protocols, written in the `spin` input language and checked with the `spin` model checker.
A test checks the cases someone wrote down. A model check tries every order in which the steps of the model can interleave, inside the stated bounds.

CI runs these checks automatically in the `protocol_conformance` job of `.github/workflows/ci.yml` whenever protocol, concurrency, or `verify/spin/**` files change. You can also run them locally on demand with `./verify/spin/run.sh`.

| File | What it models |
| :--- | :--- |
| `budget_ledger.pml` | Protocol A, the cross-process judge budget ledger (`docs/specs/concurrency-protocols.md`): transitions T0-T7, the `reserved` and `dispatched` sub-states, pre-send and post-send failure, crash and lease expiry, idempotent replays, and the one-shot `reserved -> dispatched` claim. Safety covers S1-S5 and S6 (at most one provider send per attempt). Liveness covers L1 (lease progress) and L2 (lock release). Bounds: 3 callers plus a sweeper, 3 rows, `CAP_TOKENS=2`, `CAP_CALLS=2`. |
| `promotion_store.pml` | Protocol B, the `PromotionStore` atomic swap (`docs/specs/concurrency-protocols.md`): transitions W1-W7 and R1, the cross-process writer lock, staging, hash and gate checks, the `current` swap, history reconciliation, writer crashes, and lock-free readers. Safety covers P1-P3 and P5. Liveness covers P4 (a reader never waits on the writer lock). Bounds: 2 writers, 2 readers, 3 version slots, history of at most 5 entries. |
| `../../docs/protocol/hc_loop.pml` | Protocol C, the three-track per-classifier loop and outer multi-classifier scheduler (`docs/protocol/three-layer-loop.md`): lock-free serving reader (Track A), immutable dataset snapshot publisher (Track B), CAS candidate promoter (Track C), concurrent rollback writer, and fairness scheduler with aging anti-starvation guard. Safety covers C1-C5; liveness covers Track A progress under Track C pause and no starvation. |
| `host_governor.pml` | Protocol D, `HostGovernor` and `HostSlotTable` (`src/hybrid_classifier/governor/host_governor.py`, `slots.py`, PR #104): cross-process `governor.lock` mutual exclusion, atomic `admit()` (reap + drain check + worker/RAM/GPU capacity check + slot write), `heartbeat_slot()` (reap-before-renew preventing zombie resurrection), `release_slot()`, `set_drain()`, TTL expiry, and dead/reused PID reaping. Safety covers G1-G5; liveness covers GL1 (lock release) and GL2 (expired/dead-PID lease reclamation). Bounds: 3 callers (2 GPU + 1 CPU), `MAX_WORKERS=2`, `MAX_RAM=2`, `MAX_GPU=1`, drain controller, reaper. |
| `bundle_verify.pml` | Protocol E, signed standalone bundle verification stage ordering (`src/hybrid_classifier/bundles/verify.py`, PR #105): strict prefix ordering across `manifest -> signatures -> artifact_type -> files -> contents -> complete`, ensuring signatures are checked against the out-of-band keyring before touching any other file and `files[]` containment/sha256 passes before parsing calibration or static ONNX inspection. Safety covers V1-V3 across all 32 stage pass/fail combinations. |
| `wave_collate.pml` | Protocol F, `TwoLoopCoordinator` wave/shard lifecycle plus `CollateBarrier` and deterministic `DriftGates` (`src/hybrid_classifier/loop/coordinator.py`, `collate_barrier.py`, `drift_gates.py`, PR #108 and PR #110): governor slot release on shard success or exception, shard quarantine (missing, failed, zero-coverage, corrupted ref), strict vs non-strict quorum, winner selection restricted to admitted `completed` shards, frozen val/test/reload `fit_ok`, fail-closed drift gates, and exact verdict precedence (`rejected -> shadow_only -> paused_for_debug -> promote`). Safety covers W1-W5 across 2 shards. |
| `run.sh` | Runs all 38 checks one after another with fixed flags, compares each result with its expectation, and exits nonzero on any difference. Removes temporary `pan*`, `*.trail`, and `_spin_nvr.tmp` files on exit. |

Each model also has compile-time mutation switches that break one rule on purpose. A switch whose check is expected to fail shows that the property can catch that mistake, so a passing check is not vacuous.

## Run

From the repository root:

```
./verify/spin/run.sh
```

Needs `spin` 6.5.x and a C compiler. The run below used Spin Version 6.5.1 (20 December 2019).

## Results

Last full run: 2026-12-31, on `release/0.3.0` base `d684840` (PRs #104, #105, #107, #108, #109, #110 merged).
38 checks matched their expectation, 0 mismatches.

| Check | Model | States | Depth | Errors | Expect | Result |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| A: safety (S1-S5 + 1-dispatch) | `budget_ledger.pml` | 114541 | 47 | 0 | pass | OK |
| A: liveness L1 (lease progress) | `budget_ledger.pml` | 189626 | 91 | 0 | pass | OK |
| A: liveness L2 (lock release) | `budget_ledger.pml` | 114541 | 91 | 0 | pass | OK |
| A-mut: MUT_SKIP_ADMISSION | `budget_ledger.pml` | 2572 | 45 | 1 | fail | OK |
| A-mut: MUT_POSTSEND_FREE | `budget_ledger.pml` | 123 | 32 | 1 | fail | OK |
| A-spec: MUT_SPEC_DOUBLECOUNT | `budget_ledger.pml` | 2255 | 42 | 1 | fail | OK |
| A-spec: MUT_SPEC_REPLAY_DISPATCH | `budget_ledger.pml` | 21581 | 46 | 1 | fail | OK |
| B: safety (P1-P3, P5) | `promotion_store.pml` | 1361583 | 278 | 0 | pass | OK |
| B: liveness P4 (lock-free read) | `promotion_store.pml` | 3220055 | 358 | 0 | pass | OK |
| B-mut: MUT_SAVE_CANDIDATE_010 | `promotion_store.pml` | 114 | 213 | 1 | fail | OK |
| B-mut: MUT_SKIP_LOCK | `promotion_store.pml` | 445 | 210 | 1 | fail | OK |
| B-mut: MUT_SKIP_GATE_IN_PROMOTE | `promotion_store.pml` | 118 | 210 | 1 | fail | OK |
| B-mut: MUT_W7_APPEND_OLD | `promotion_store.pml` | 745 | 210 | 1 | fail | OK |
| B-mut: MUT_SKIP_BASELINE_CAS | `promotion_store.pml` | 963 | 257 | 1 | fail | OK |
| C: safety (C1-C5) | `../../docs/protocol/hc_loop.pml` | 75686 | 48 | 0 | pass | OK |
| C: liveness track A unblocked | `../../docs/protocol/hc_loop.pml` | 108189 | 78 | 0 | pass | OK |
| C: liveness no starvation | `../../docs/protocol/hc_loop.pml` | 55673 | 65 | 0 | pass | OK |
| C-mut: MUT_SKIP_CAS | `../../docs/protocol/hc_loop.pml` | 5881 | 48 | 1 | fail | OK |
| C-mut: MUT_ALLOW_STALE_BUNDLE | `../../docs/protocol/hc_loop.pml` | 1059 | 47 | 1 | fail | OK |
| C-mut: MUT_PAUSE_BLOCKS_TRACK_A | `../../docs/protocol/hc_loop.pml` | 25 | 64 | 1 | fail | OK |
| C-mut: MUT_NO_STARVATION_AGING | `../../docs/protocol/hc_loop.pml` | 7 | 9 | 1 | fail | OK |
| D: safety (G1-G5) | `host_governor.pml` | 313142 | 852 | 0 | pass | OK |
| D: liveness GL1 (lock release) | `host_governor.pml` | 578830 | 933 | 0 | pass | OK |
| D: liveness GL2 (reap dead/exp) | `host_governor.pml` | 533184 | 933 | 0 | pass | OK |
| D-mut: MUT_GOV_SKIP_LOCK | `host_governor.pml` | 1701 | 1109 | 1 | fail | OK |
| D-mut: MUT_GOV_IGNORE_DRAIN | `host_governor.pml` | 70968 | 858 | 1 | fail | OK |
| D-mut: MUT_GOV_ZOMBIE_HEARTBEAT | `host_governor.pml` | 145 | 821 | 1 | fail | OK |
| D-mut: MUT_GOV_SKIP_REAP_DEAD_PID | `host_governor.pml` | 201 | 1649 | 1 | fail | OK |
| E: safety (V1-V3 stage order) | `bundle_verify.pml` | 1123 | 86 | 0 | pass | OK |
| E-mut: MUT_VERIFY_FILES_BEFORE_SIG | `bundle_verify.pml` | 353 | 25 | 1 | fail | OK |
| E-mut: MUT_VERIFY_ONNX_BEFORE_FILES | `bundle_verify.pml` | 874 | 55 | 1 | fail | OK |
| E-mut: MUT_VERIFY_OK_ON_PARTIAL | `bundle_verify.pml` | 1032 | 75 | 1 | fail | OK |
| F: safety (W1-W5 wave+collate) | `wave_collate.pml` | 97322 | 70 | 0 | pass | OK |
| F-mut: MUT_WAVE_LEAK_LEASE_ON_CRASH | `wave_collate.pml` | 1225 | 66 | 1 | fail | OK |
| F-mut: MUT_COLLATE_PROMOTE_NO_QUORUM | `wave_collate.pml` | 25779 | 70 | 1 | fail | OK |
| F-mut: MUT_COLLATE_PROMOTE_DRIFT_FAIL | `wave_collate.pml` | 430 | 65 | 1 | fail | OK |
| F-mut: MUT_COLLATE_PROMOTE_SHADOW | `wave_collate.pml` | 3571 | 70 | 1 | fail | OK |
| F-mut: MUT_COLLATE_STRICT_ALLOW_MISSING | `wave_collate.pml` | 48818 | 69 | 1 | fail | OK |

"Expect" is the outcome the check must produce. "OK" means the outcome matched it. For a check that expects `fail`, the violation is the point.

## Alignment with `release/0.3.0` (`d684840`)

- **Protocol A, B and C:** unchanged and still aligned with `budget_ledger.py`, `promotion_store.py`, and the three-track loop; all 21 checks pass.
- **Protocol D (`host_governor.pml`, PR #104):** matches `HostGovernor.admit`, `HostSlotTable.heartbeat_slot`, `release_slot`, `reap_locked`, and `set_drain`. Note: `ResourceReservation.cpu_threads` is recorded on `HostLease` as metadata and not enforced as a capacity ceiling in `_decide()` / `_check_incoming()`; worker, RAM, VRAM, and GPU slot caps are enforced under `governor.lock`.
- **Protocol E (`bundle_verify.pml`, PR #105):** matches `verify_bundle()` in `src/hybrid_classifier/bundles/verify.py`. All 5 stages execute in strict prefix order and fail closed.
- **Protocol F (`wave_collate.pml`, PR #108 and PR #110):** matches `TwoLoopCoordinator.run_wave()`, `CollateBarrier.run()`, and `evaluate_drift_gates()`. Note: `_check_lineage()` in `drift_gates.py` iterates over all recorded shards in `wave.shards` (including quarantined/failed shards whose `artifact_version` is `None`), so a wave with a non-`None` `artifact_version` and a quarantined failed shard fails the lineage join and holds at `paused_for_debug` (fail-closed).
- **not yet modelled (open PR):** PR #112 (`hc-artifactd` verify-before-load `/reload` atomic swap/rollback, `WebhookDispatcher` bounded queue dropping newest, and `bundles/cli.py` exit codes 0-4) is still open and not yet merged to `release/0.3.0`; it will be modelled in a follow-up SPIN pass once merged.
