/*
 * Protocol B: PromotionStore atomic swap (hybrid-classifier 0.1.1 draft spec)
 *
 * Models transitions W1-W7 + R1, cross-process writer lock (flock on loop.lock),
 * staging + hash + gate check + atomic current pointer swap + history rewrite +
 * writer crashes + lock-free per-request hc serve readers, and invariants P1-P5.
 *
 * Bounds: M=2 writers (LoopOrTrainWriter, RollbackWriter), R=2 Readers,
 * V=3 version slots (1..3), H=5 max history entries.
 *
 * Compile-time mutation / diagnostic flags:
 *   -DMUT_SAVE_CANDIDATE_010   : mimics 0.1.0 save_candidate swapping current before gate (fails P1)
 *   -DMUT_SKIP_LOCK            : writers omit writer_lock (fails P3)
 *   -DMUT_SKIP_GATE_IN_PROMOTE : W3 promote omits gate check and promotes rejected version (fails P1)
 *   -DCHECK_ROLLBACK_HIST_DUP  : asserts W7 reconciliation never creates duplicate history entries
 *                                (exposes rollback-crash + W7 append edge case)
 */

#define V_MAX 3
#define H_MAX 5

/* Version statuses */
#define VS_NONE     0
#define VS_PASSED   1
#define VS_REJECTED 2
#define VS_TRAIN    3

/* Store state */
bit  published[4];   /* index 1..3 */
byte vstatus[4];     /* index 1..3 */
bit  hash_ok[4];     /* index 1..3 */

byte current = 0;    /* artifacts/<classifier>/current symlink target (0 = absent) */
byte history[H_MAX]; /* promotions.json history */
byte hlen = 0;
byte next_ver = 1;

bit  writer_lock = 0;
byte lock_holders = 0;

/* Lock-free reader state */
byte snap[2];
bit  reader_busy[2];

/* Hidden scratch vars */
hidden byte hi;
hidden byte hk;
hidden byte h_isp;

inline in_promoted(v, out) {
  out = (v >= 1 && v <= V_MAX && published[v] == 1 &&
         (vstatus[v] == VS_PASSED || vstatus[v] == VS_TRAIN));
}

inline check_b_invariants() {
  /* P1: current never points to rejected, unstaged, or unverified version */
  if
  :: current != 0 ->
     assert(current >= 1 && current <= V_MAX);
     assert(published[current] == 1);
     assert(hash_ok[current] == 1);
     assert(vstatus[current] == VS_PASSED || vstatus[current] == VS_TRAIN);
  :: else -> skip
  fi;

  /* P2: every active reader snapshot is published, hash-verified, and not rejected */
  hi = 0;
  do
  :: hi < 2 ->
     if
     :: snap[hi] != 0 ->
        assert(published[snap[hi]] == 1);
        assert(hash_ok[snap[hi]] == 1);
        assert(vstatus[snap[hi]] != VS_REJECTED);
     :: else -> skip
     fi;
     hi++;
  :: else -> break
  od;

  /* P3: mutual exclusion on writer lock and valid history entries */
  assert(lock_holders <= 1);
  assert(hlen <= H_MAX);
  hi = 0;
  do
  :: hi < hlen ->
     assert(history[hi] >= 1 && history[hi] <= V_MAX);
     assert(published[history[hi]] == 1);
     assert(vstatus[history[hi]] != VS_REJECTED);
#ifdef CHECK_ROLLBACK_HIST_DUP
     /* Check if any version appears twice in history */
     hk = hi + 1;
     do
     :: hk < hlen ->
        assert(history[hi] != history[hk]);
        hk++;
     :: else -> break
     od;
#endif
     hi++;
  :: else -> break
  od;
}

inline acquire_wlock() {
#ifdef MUT_SKIP_LOCK
  atomic {
    lock_holders++;
    check_b_invariants();
  }
#else
  atomic {
    writer_lock == 0 ->
    writer_lock = 1;
    lock_holders++;
    check_b_invariants();
  }
#endif
}

inline release_wlock() {
#ifdef MUT_SKIP_LOCK
  atomic {
    lock_holders--;
    check_b_invariants();
  }
#else
  atomic {
    lock_holders--;
    writer_lock = 0;
    check_b_invariants();
  }
#endif
}

/* W7 crash: kernel releases flock; verify P5 (current is pre or post, P1 holds) */
inline crash_writer(pre_cur, post_cur) {
  atomic {
    assert(current == pre_cur || current == post_cur);
    lock_holders--;
#ifndef MUT_SKIP_LOCK
    writer_lock = 0;
#endif
    check_b_invariants();
  }
}

/* W7 history reconciliation under lock: append current if in P and not last */
inline reconcile_history() {
  d_step {
    in_promoted(current, h_isp);
    if
    :: h_isp == 1 && (hlen == 0 || history[hlen - 1] != current) ->
       if
       :: hlen < H_MAX ->
          history[hlen] = current;
          hlen++;
       :: else -> skip
       fi
    :: else -> skip
    fi;
    check_b_invariants();
  }
}

/* Writer 1: runs up to 2 publish operations (Loop W1-W3 or Train W6), with W7 crashes */
proctype LoopOrTrainWriter() {
  byte iter = 0;
  byte v = 0;
  byte prev_cur = 0;
  bit  gate_pass = 0;
  bit  is_train = 0;
  bit  crashed = 0;

  do
  :: iter < 2 && crashed == 0 ->
     /* Choose Loop (W1/W2/W3) or Train (W6) */
     if
     :: is_train = 0;
        /* W1/W2: stage outside lock, gate nondeterministically passes or fails */
        if
        :: gate_pass = 1
        :: gate_pass = 0
        fi
     :: is_train = 1;
        gate_pass = 1
     fi;

     acquire_wlock();
     reconcile_history();

     if
     :: next_ver <= V_MAX ->
        /* Publish vNNNN under lock */
        d_step {
          v = next_ver;
          next_ver++;
          prev_cur = current;
          published[v] = 1;
          hash_ok[v] = 1;
          if
          :: is_train == 1 -> vstatus[v] = VS_TRAIN
          :: is_train == 0 && gate_pass == 1 -> vstatus[v] = VS_PASSED
          :: else -> vstatus[v] = VS_REJECTED
          fi;
#ifdef MUT_SAVE_CANDIDATE_010
          /* 0.1.0 bug: save_candidate points current at un-gated candidate transiently */
          current = v;
#endif
          check_b_invariants();
        }

#ifdef MUT_SAVE_CANDIDATE_010
        /* Swap back to prev_cur as 0.1.0 did */
        d_step {
          current = prev_cur;
          check_b_invariants();
        }
#endif

        /* Optional W7 crash right after publish, before promote */
        if
        :: /* Crash after publish */
           crash_writer(prev_cur, prev_cur);
           crashed = 1
        :: /* Continue to W3 PROMOTE / W6 swap */
           if
#ifdef MUT_SKIP_GATE_IN_PROMOTE
           :: true ->
#else
           :: (vstatus[v] == VS_PASSED || vstatus[v] == VS_TRAIN) ->
#endif
              /* Swap current -> v */
              d_step {
                current = v;
                check_b_invariants();
              }
              /* Optional W7 crash between current swap and history rewrite */
              if
              :: crash_writer(prev_cur, v);
                 crashed = 1
              :: d_step {
                   if
                   :: (hlen == 0 || history[hlen - 1] != v) && hlen < H_MAX ->
                      history[hlen] = v;
                      hlen++;
                   :: else -> skip
                   fi;
                   check_b_invariants();
                 }
                 release_wlock()
              fi
           :: else ->
              /* Rejected: current unchanged */
              release_wlock()
           fi
        fi
     :: else ->
        release_wlock()
     fi;
     iter++;
  :: else -> break
  od;
}

/* Writer 2: RollbackWriter (W4 default or W5 explicit --to-version T), with W7 crashes */
proctype RollbackWriter() {
  byte target = 0;
  byte prev_cur = 0;
  byte idx = 0;
  bit  found = 0;
  bit  isp = 0;
  bit  crashed = 0;

  acquire_wlock();
  reconcile_history();

  if
  :: /* W4: default rollback to promoted entry before current */
     d_step {
       prev_cur = current;
       target = 0;
       found = 0;
       /* Walk history backward from hlen-1 */
       if
       :: hlen >= 2 ->
          idx = hlen - 1;
          do
          :: idx > 0 ->
             if
             :: history[idx] == current ->
                /* Previous entry */
                in_promoted(history[idx - 1], isp);
                if
                :: isp == 1 ->
                   target = history[idx - 1];
                   found = 1;
                   break
                :: else -> skip
                fi
             :: else -> skip
             fi;
             idx--;
          :: else -> break
          od
       :: else -> skip
       fi;
     }
     if
     :: found == 1 ->
        d_step {
          assert(vstatus[target] != VS_REJECTED);
          current = target;
          check_b_invariants();
        }
        /* Optional W7 crash between rollback swap and history rewrite */
        if
        :: crash_writer(prev_cur, target);
           crashed = 1;
           /* Next writer acquires lock and runs W7 reconciliation */
           acquire_wlock();
           reconcile_history();
           release_wlock()
        :: d_step {
             /* Truncate history to prefix ending at target */
             hlen = idx;
             check_b_invariants();
           }
           release_wlock()
        fi
     :: else ->
        /* RuntimeError, exit 2, no change */
        release_wlock()
     fi

  :: /* W5: explicit rollback --to-version T (try any T in 1..3) */
     if
     :: target = 1
     :: target = 2
     :: target = 3
     fi;
     d_step {
       prev_cur = current;
       in_promoted(target, isp);
     }
     if
     :: isp == 1 ->
        d_step {
          assert(vstatus[target] != VS_REJECTED);
          current = target;
          check_b_invariants();
        }
        if
        :: crash_writer(prev_cur, target);
           crashed = 1
        :: d_step {
             /* Truncate to T if in history, else append T */
             found = 0;
             idx = 0;
             do
             :: idx < hlen ->
                if
                :: history[idx] == target ->
                   hlen = idx + 1;
                   found = 1;
                   break
                :: else -> idx++
                fi
             :: else -> break
             od;
             if
             :: found == 0 && hlen < H_MAX ->
                history[hlen] = target;
                hlen++;
             :: else -> skip
             fi;
             check_b_invariants();
           }
           release_wlock()
        fi
     :: else ->
        /* FileNotFoundError or ValueError, exit 2, no change */
        release_wlock()
     fi
  fi;
}

/* Lock-free Reader (R1): never acquires writer_lock */
proctype Reader(byte id) {
  byte req = 0;
  byte v = 0;

  do
  :: req < 2 ->
     reader_busy[id] = 1;
     /* Atomic readlink(current) + verify + pin */
     d_step {
       v = current;
       if
       :: v != 0 ->
          assert(published[v] == 1 && hash_ok[v] == 1);
          assert(vstatus[v] != VS_REJECTED);
          snap[id] = v;
       :: else ->
          snap[id] = 0;
       fi;
       check_b_invariants();
     }
     /* Serve request (writers may interleave freely here) */
     d_step {
       if
       :: snap[id] != 0 ->
          /* P2: pinned version remains complete, verified, and un-torn */
          assert(snap[id] == v);
          assert(published[snap[id]] == 1 && hash_ok[snap[id]] == 1);
          assert(vstatus[snap[id]] != VS_REJECTED);
       :: else -> skip
       fi;
       snap[id] = 0;
       v = 0;
       reader_busy[id] = 0;
     }
     req++;
  :: else -> break
  od;
}

init {
  atomic {
    run LoopOrTrainWriter();
    run RollbackWriter();
    run Reader(0);
    run Reader(1);
  }
}

/* P4: Lock-free read progress -- every reader request eventually completes */
ltl p4 {
  [] (reader_busy[0] -> <> !reader_busy[0]) &&
  [] (reader_busy[1] -> <> !reader_busy[1])
}
