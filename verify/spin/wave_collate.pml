/*
 * Protocol F: TwoLoopCoordinator wave/shard lifecycle + CollateBarrier + DriftGates.
 *
 * Models src/hybrid_classifier/loop/coordinator.py (PR #108),
 *        src/hybrid_classifier/loop/collate_barrier.py and drift_gates.py (PR #110).
 *
 * Phase 1 (TwoLoopCoordinator.run_wave, N=2 expected shards):
 *   - For each shard: governor.admit() -> if denied, record SHARD_FAILED;
 *     if admitted, hold lease, run shard (completed / shadow_only / paused_for_debug / crash->failed),
 *     and release_slot() in finally. Also models a missing shard (not recorded) or a shard with
 *     corrupted ref / zero label coverage (quarantined at barrier).
 *
 * Phase 2 (CollateBarrier.run + evaluate_drift_gates):
 *   - Quarantines missing, failed, quarantined, zero-coverage, or hash-corrupted shards.
 *   - Quorum: if strict_quorum && missing > 0 -> fail; else admitted >= quorum_min.
 *   - Winner: chosen only among admitted shards with status == SHARD_COMPLETED.
 *   - Fit/reload: frozen_val_ref + frozen_test_ref + reload_zero -> fit_ok.
 *   - Drift gates: fail-closed deterministic checks (holdout, step delta, flip-flop, routing,
 *     slices, lineage join) -> drift_passed.
 *   - Verdict precedence:
 *       1. !quorum_passed || !fit_ok           -> VERDICT_REJECTED
 *       2. shadow (wave or shard shadow_only)  -> VERDICT_SHADOW_ONLY
 *       3. paused (any admitted paused shard)  -> VERDICT_PAUSED
 *       4. !drift_passed                       -> VERDICT_PAUSED
 *       5. !champion_beaten                    -> VERDICT_PAUSED
 *       6. !winner_found                       -> VERDICT_PAUSED
 *       7. else                                -> VERDICT_PROMOTE
 *
 * Safety invariants:
 *   W1: no leaked governor lease after wave completes
 *   W2: fail-closed promotion (VERDICT_PROMOTE requires quorum, fit_ok, !shadow, !paused,
 *       drift_passed, champion_beaten, winner_found, and no missing shards under strict quorum)
 *   W3: winning shard must be admitted and SHARD_COMPLETED (never quarantined/failed/missing)
 *   W4: strict_quorum with any missing shard always produces VERDICT_REJECTED
 *   W5: failed fit/reload always produces VERDICT_REJECTED; failed drift never promotes
 *
 * Compile-time mutation flags (each must fail verification):
 *   -DMUT_WAVE_LEAK_LEASE_ON_CRASH     : omits release_slot on shard exception (breaks W1)
 *   -DMUT_COLLATE_PROMOTE_NO_QUORUM    : promotes when quorum_passed == 0 (breaks W2)
 *   -DMUT_COLLATE_PROMOTE_DRIFT_FAIL   : promotes when drift_passed == 0 (breaks W2/W5)
 *   -DMUT_COLLATE_PROMOTE_SHADOW       : promotes when shadow == 1 (breaks W2)
 *   -DMUT_COLLATE_STRICT_ALLOW_MISSING : strict quorum ignores missing shard (breaks W4)
 */

#define N_SHARDS 2

/* shard statuses */
#define SHARD_MISSING    0
#define SHARD_COMPLETED  1
#define SHARD_SHADOW     2
#define SHARD_PAUSED     3
#define SHARD_FAILED     4

/* collate verdicts */
#define VERDICT_NONE        0
#define VERDICT_PROMOTE     1
#define VERDICT_SHADOW_ONLY 2
#define VERDICT_PAUSED      3
#define VERDICT_REJECTED    4

/* wave config */
bit  strict_quorum = 0;
byte quorum_min = 1;
bit  wave_shadow = 0;

/* shard state */
byte shard_status[N_SHARDS];
bit  shard_corrupt_or_zero[N_SHARDS];
bit  lease_held[N_SHARDS];
bit  shard_admitted[N_SHARDS];

/* barrier inputs & outputs */
bit  fit_ok = 0;
bit  drift_passed = 0;
bit  champion_beaten = 0;

bit  wave_done = 0;
bit  quorum_passed = 0;
byte missing_count = 0;
byte admitted_count = 0;
bit  any_paused = 0;
bit  any_shadow = 0;
bit  winner_found = 0;
byte winner_id = 0;
byte verdict = VERDICT_NONE;
bit  barrier_done = 0;

inline check_w_invariants() {
  /* W1: no leaked lease after wave finishes */
  if
  :: wave_done == 1 ->
       assert(lease_held[0] == 0 && lease_held[1] == 0)
  :: else -> skip
  fi;

  if
  :: barrier_done == 1 ->
       /* W2: fail-closed promotion */
       assert(verdict != VERDICT_PROMOTE || (
         quorum_passed == 1 &&
         fit_ok == 1 &&
         any_shadow == 0 &&
         any_paused == 0 &&
         drift_passed == 1 &&
         champion_beaten == 1 &&
         winner_found == 1 &&
         (!strict_quorum || missing_count == 0)
       ));
       /* W3: winner must be admitted and completed */
       assert(!winner_found || (shard_admitted[winner_id] == 1 && shard_status[winner_id] == SHARD_COMPLETED));
       /* W4: strict quorum with missing shard always rejects */
       assert(!(strict_quorum == 1 && missing_count > 0) || verdict == VERDICT_REJECTED);
       /* W5: failed fit/reload always rejects; failed drift never promotes */
       assert(fit_ok == 1 || verdict == VERDICT_REJECTED);
       assert(drift_passed == 1 || verdict != VERDICT_PROMOTE)
  :: else -> skip
  fi;
}

proctype WaveAndBarrier() {
  byte i = 0;

  /* Wave configuration */
  if :: strict_quorum = 0 :: strict_quorum = 1 fi;
  if :: quorum_min = 1    :: quorum_min = 2    fi;
  if :: wave_shadow = 0   :: wave_shadow = 1   fi;

  /* Phase 1: TwoLoopCoordinator.run_wave() */
  i = 0;
  do
  :: i < N_SHARDS ->
       if
       :: /* shard missing (never recorded in wave) */
          shard_status[i] = SHARD_MISSING;
          shard_corrupt_or_zero[i] = 0
       :: /* governor denies admission */
          shard_status[i] = SHARD_FAILED;
          shard_corrupt_or_zero[i] = 0
       :: /* governor admits shard */
          lease_held[i] = 1;
          if
          :: shard_status[i] = SHARD_COMPLETED;
             lease_held[i] = 0
          :: shard_status[i] = SHARD_SHADOW;
             lease_held[i] = 0
          :: shard_status[i] = SHARD_PAUSED;
             lease_held[i] = 0
          :: /* shard raises exception -> recorded failed; finally releases lease */
             shard_status[i] = SHARD_FAILED;
#ifndef MUT_WAVE_LEAK_LEASE_ON_CRASH
             lease_held[i] = 0
#endif
          fi;
          if :: shard_corrupt_or_zero[i] = 0 :: shard_corrupt_or_zero[i] = 1 fi
       fi;
       i++
  :: else -> break
  od;
  wave_done = 1;
  check_w_invariants();

  /* Phase 2: CollateBarrier.run() */
  missing_count = 0;
  admitted_count = 0;
  any_paused = 0;
  any_shadow = wave_shadow;
  winner_found = 0;

  i = 0;
  do
  :: i < N_SHARDS ->
       if
       :: shard_status[i] == SHARD_MISSING ->
            missing_count++;
            shard_admitted[i] = 0
       :: shard_status[i] == SHARD_FAILED || shard_corrupt_or_zero[i] == 1 ->
            shard_admitted[i] = 0
       :: else ->
            shard_admitted[i] = 1;
            admitted_count++;
            if
            :: shard_status[i] == SHARD_PAUSED -> any_paused = 1
            :: shard_status[i] == SHARD_SHADOW -> any_shadow = 1
            :: shard_status[i] == SHARD_COMPLETED ->
                 if
                 :: !winner_found -> winner_found = 1; winner_id = i
                 :: else -> skip
                 fi
            :: else -> skip
            fi
       fi;
       i++
  :: else -> break
  od;

  /* quorum check */
#ifdef MUT_COLLATE_STRICT_ALLOW_MISSING
  if
  :: admitted_count >= quorum_min -> quorum_passed = 1
  :: else -> quorum_passed = 0
  fi;
#else
  if
  :: strict_quorum == 1 && missing_count > 0 -> quorum_passed = 0
  :: else ->
       if
       :: admitted_count >= quorum_min -> quorum_passed = 1
       :: else -> quorum_passed = 0
       fi
  fi;
#endif

  /* fit_ok (frozen val/test + reload_zero), drift gates, champion delta */
  if :: fit_ok = 0          :: fit_ok = 1          fi;
  if :: drift_passed = 0    :: drift_passed = 1    fi;
  if :: champion_beaten = 0 :: champion_beaten = 1 fi;

  /* verdict precedence (deterministic if/elif matching CollateBarrier.run) */
  if
#ifdef MUT_COLLATE_PROMOTE_NO_QUORUM
  :: fit_ok == 0 -> verdict = VERDICT_REJECTED
#else
  :: quorum_passed == 0 || fit_ok == 0 -> verdict = VERDICT_REJECTED
#endif
  :: else ->
       if
#ifndef MUT_COLLATE_PROMOTE_SHADOW
       :: any_shadow == 1 -> verdict = VERDICT_SHADOW_ONLY
       :: else ->
#else
       :: true ->
#endif
            if
            :: any_paused == 1 -> verdict = VERDICT_PAUSED
            :: else ->
                 if
#ifndef MUT_COLLATE_PROMOTE_DRIFT_FAIL
                 :: drift_passed == 0 -> verdict = VERDICT_PAUSED
                 :: else ->
#else
                 :: true ->
#endif
                      if
                      :: champion_beaten == 0 -> verdict = VERDICT_PAUSED
                      :: else ->
                           if
                           :: winner_found == 0 -> verdict = VERDICT_PAUSED
                           :: else -> verdict = VERDICT_PROMOTE
                           fi
                      fi
                 fi
            fi
       fi
  fi;

  barrier_done = 1;
  check_w_invariants();
}

init {
  run WaveAndBarrier();
}
