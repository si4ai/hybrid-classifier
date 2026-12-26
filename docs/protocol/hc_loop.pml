/*
 * protocol c: three-track per-classifier loop and outer multi-classifier scheduler.
 *
 * models:
 *   - track a: lock-free serving reader observing (v_live, v_shadow, pointer_gen)
 *   - track b: immutable dataset_v(n+1) snapshot publisher (active even when track c pauses)
 *   - track c: candidate trainer and cas promoter rejecting stale (dataset_version, eval_hash)
 *   - rollbackwriter: concurrent cas rollback racing against track c promotion
 *   - outerscheduler: 2-classifier fairness scheduler with aging anti-starvation guard
 *
 * invariants:
 *   c1: no torn pointer swap; reader always sees valid published model versions and
 *       monotonically non-decreasing pointer_gen
 *   c2: immutable dataset snapshots (never overwritten) and stale bundles rejected
 *   c3: paused_for_debug halts track c only; track a and track b continue unblocked
 *   c4: cas generation prevents a stale promotion from overwriting a rollback
 *   c5: outer scheduler prevents starvation of slower classifiers via aging guard
 *
 * compile-time mutation flags (each must fail verification):
 *   -dMUT_SKIP_CAS              : track c skips cas generation check (breaks c4)
 *   -dMUT_ALLOW_STALE_BUNDLE    : track c accepts stale dataset_version/eval_hash (breaks c2)
 *   -dMUT_PAUSE_BLOCKS_TRACK_A  : track a blocks when track_c_paused == 1 (breaks c3 ltl)
 *   -dMUT_NO_STARVATION_AGING   : outer scheduler ignores aging guard (breaks c5)
 */

#define DS_MAX     2
#define MAX_STARVE 2
#define CYCLES_MAX 3

/* immutable dataset snapshot state */
bit  ds_written[3] = { 0, 1, 0 }; /* index 1..DS_MAX; v1 initially present */
byte active_ds = 1;
byte active_eval = 1;

/* atomic pointer state */
byte v_live = 1;         /* 1 = initial live model, 2 = promoted model */
byte v_shadow = 0;       /* 0 = none, 2 = shadow candidate */
byte shadow_ds = 0;      /* dataset_version that produced current v_shadow */
byte prev_live = 1;
byte pointer_gen = 1;
bit  ptr_lock = 0;
byte ptr_lock_holders = 0;

/* track c pause state */
bit  track_c_paused = 0;

/* rollback safety witness */
bit  rollback_committed = 0;
byte rollback_gen = 0;
bit  stale_overwrite = 0;

/* track a liveness witness */
bit  reader_active = 0;

/* outer scheduler state for 2 classifiers (0 = fast/high-rate, 1 = slow) */
byte wait_cycles[2];
byte ran_count[2];
byte sched_cycles = 0;

inline check_c_invariants() {
  /* c1: pointer lock exclusion and valid live/shadow pointers */
  assert(ptr_lock_holders <= 1);
  assert(v_live >= 1 && v_live <= 2);
  assert(v_shadow <= 2);
  assert(pointer_gen >= 1);

  /* c2: active dataset snapshot is always written and immutable */
  assert(active_ds >= 1 && active_ds <= DS_MAX);
  assert(ds_written[active_ds] == 1);

  /* c4: rollback is never overwritten by a stale promotion */
  assert(stale_overwrite == 0);

  /* c5: slower classifier wait count never exceeds MAX_STARVE */
  assert(wait_cycles[1] <= MAX_STARVE);
}

active proctype TrackAReader() {
  byte seen_live;
  byte seen_shadow;
  byte seen_gen = 0;
  byte step_i = 0;

  do
  :: step_i < 2 ->
     reader_active = 1;
#ifdef MUT_PAUSE_BLOCKS_TRACK_A
     (track_c_paused == 0);
#endif
     atomic {
       seen_live = v_live;
       seen_shadow = v_shadow;
       assert(seen_live >= 1 && seen_live <= 2);
       assert(seen_shadow <= 2);
       assert(pointer_gen >= seen_gen);
       seen_gen = pointer_gen;
       reader_active = 0;
       check_c_invariants();
     }
     step_i++;
  :: else -> break
  od
}

active proctype TrackBCollector() {
  byte next_ds;

  do
  :: active_ds < DS_MAX ->
     atomic {
       /* track b runs even when track_c_paused == 1 */
       (ptr_lock == 0);
       ptr_lock = 1;
       ptr_lock_holders++;
       next_ds = active_ds + 1;
       assert(ds_written[next_ds] == 0);
       ds_written[next_ds] = 1;
       active_ds = next_ds;
       active_eval = next_ds;
       pointer_gen++;
       check_c_invariants();
       ptr_lock_holders--;
       ptr_lock = 0;
     }
  :: else -> break
  od
}

active proctype TrackCTrainer() {
  byte snap_ds;
  byte snap_eval;
  byte exp_gen;
  byte seen_shadow;
  byte cand_ver = 2;

  /* capture snapshot before training */
  atomic {
    snap_ds = active_ds;
    snap_eval = active_eval;
    exp_gen = pointer_gen;
  }

  /* attempt promotion to shadow */
  atomic {
    (ptr_lock == 0);
    ptr_lock = 1;
    ptr_lock_holders++;
    if
    :: track_c_paused == 1 ->
       /* c3: paused_for_debug blocks track c */
       skip
    :: else ->
#ifdef MUT_ALLOW_STALE_BUNDLE
       v_shadow = cand_ver;
       shadow_ds = snap_ds;
       pointer_gen++;
       assert(shadow_ds == active_ds);
#else
       if
       :: (snap_ds == active_ds && snap_eval == active_eval && pointer_gen == exp_gen) ->
          v_shadow = cand_ver;
          shadow_ds = snap_ds;
          pointer_gen++;
       :: else ->
          /* reject stale bundle or stale cas cleanly */
          skip
       fi
#endif
    fi;
    check_c_invariants();
    ptr_lock_holders--;
    ptr_lock = 0;
  }

  /* capture generation and shadow version before shadow -> live promotion */
  atomic {
    exp_gen = pointer_gen;
    seen_shadow = v_shadow;
  }

  /* attempt promotion of v_shadow -> v_live */
  atomic {
    (ptr_lock == 0);
    ptr_lock = 1;
    ptr_lock_holders++;
    if
    :: seen_shadow != 0 ->
#ifdef MUT_SKIP_CAS
       if
       :: rollback_committed == 1 && exp_gen < rollback_gen ->
          stale_overwrite = 1
       :: else -> skip
       fi;
       prev_live = v_live;
       v_live = seen_shadow;
       v_shadow = 0;
       pointer_gen++;
#else
       if
       :: pointer_gen == exp_gen && v_shadow == seen_shadow ->
          prev_live = v_live;
          v_live = seen_shadow;
          v_shadow = 0;
          pointer_gen++;
       :: else ->
          /* cas mismatch: rollback or newer update won */
          skip
       fi
#endif
    :: else -> skip
    fi;
    check_c_invariants();
    ptr_lock_holders--;
    ptr_lock = 0;
  }
}

active proctype RollbackAndPauseWriter() {
  byte exp_gen;

  /* capture generation and perform cas rollback of v_live */
  atomic {
    exp_gen = pointer_gen;
  }
  atomic {
    (ptr_lock == 0);
    ptr_lock = 1;
    ptr_lock_holders++;
    if
    :: pointer_gen == exp_gen ->
       v_live = prev_live;
       v_shadow = 0;
       pointer_gen++;
       rollback_committed = 1;
       rollback_gen = pointer_gen;
    :: else -> skip
    fi;
    check_c_invariants();
    ptr_lock_holders--;
    ptr_lock = 0;
  }

  /* pause track c for debug while tracks a and b continue */
  atomic {
    (ptr_lock == 0);
    ptr_lock = 1;
    ptr_lock_holders++;
    track_c_paused = 1;
    pointer_gen++;
    check_c_invariants();
    ptr_lock_holders--;
    ptr_lock = 0;
  }
}

active proctype OuterScheduler() {
  do
  :: sched_cycles < CYCLES_MAX ->
     atomic {
#ifdef MUT_NO_STARVATION_AGING
       /* always pick fast classifier 0, starving slow classifier 1 */
       ran_count[0]++;
       wait_cycles[0] = 0;
       wait_cycles[1]++;
#else
       if
       :: wait_cycles[1] >= MAX_STARVE ->
          ran_count[1]++;
          wait_cycles[1] = 0;
          wait_cycles[0]++;
       :: else ->
          ran_count[0]++;
          wait_cycles[0] = 0;
          wait_cycles[1]++;
       fi;
#endif
       sched_cycles++;
       check_c_invariants();
     }
  :: else -> break
  od
}



/* l1: track a reader always finishes without blocking on track c pause */
ltl c_track_a_liveness { [] (reader_active -> <> (!reader_active)) }

/* l2: outer scheduler eventually runs slower classifier 1 (no starvation) */
ltl c_no_starvation { <> (ran_count[1] > 0) }
