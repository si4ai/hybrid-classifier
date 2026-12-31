/*
 * Protocol D: HostGovernor atomic slot-lease admission, heartbeat, drain, and reap.
 *
 * Models src/hybrid_classifier/governor/host_governor.py and slots.py (PR #104).
 *
 * Operations (all serialized under HostSlotTable.locked() cross-process flock):
 *   - admit()          : reap expired/dead leases, check drain + capacity (workers, RAM, GPU),
 *                        atomically write new lease to slots.json.
 *   - heartbeat_slot() : reap expired/dead leases first, renew TTL only if lease is still live.
 *   - release_slot()   : remove lease from slots.json.
 *   - set_drain(0/1)   : toggle governor.drain sentinel; blocks new admissions while allowing
 *                        existing live leases to heartbeat and release.
 *   - clock / crash    : leases may expire by TTL or die via PID crash / PID reuse; reap_locked()
 *                        reclaims both expired and dead-PID leases.
 *
 * Bounds: N=3 callers, MAX_WORKERS=2, MAX_RAM=2, MAX_GPU=1, 1 drain toggler, 1 reaper.
 *
 * Safety invariants:
 *   G1: mutual exclusion on governor.lock (gov_lock_holders <= 1)
 *   G2: live reserved capacity never exceeds host limits (workers <= 2, ram <= 2, gpu <= 1)
 *   G3: no new lease is admitted while drain sentinel is set (admitted_while_draining == 0)
 *   G4: heartbeat never resurrects an expired, dead, or released lease (zombie_renewed == 0)
 *   G5: active slot count never exceeds MAX_WORKERS
 *
 * Liveness invariants:
 *   gl1: governor.lock is always eventually released
 *   gl2: every expired or dead-PID lease is eventually reaped
 *
 * Compile-time mutation flags (each must fail verification):
 *   -DMUT_GOV_SKIP_LOCK          : admit omits governor.lock (breaks G1/G2)
 *   -DMUT_GOV_IGNORE_DRAIN       : admit ignores drain sentinel (breaks G3)
 *   -DMUT_GOV_ZOMBIE_HEARTBEAT   : heartbeat renews without reaping expired leases (breaks G4)
 *   -DMUT_GOV_SKIP_REAP_DEAD_PID : reap_locked ignores dead-PID leases (breaks gl2)
 */

#define N_CALLERS    3
#define MAX_WORKERS  2
#define MAX_RAM      2
#define MAX_GPU      1

/* slot states */
#define S_FREE       0
#define S_LIVE       1
#define S_EXPIRED    2
#define S_DEAD_PID   3

bit  gov_lock = 0;
byte gov_lock_holders = 0;
bit  drain = 0;

/* slot table (one slot per caller id 0..N_CALLERS-1 for clean ownership tracking) */
byte slot_state[N_CALLERS];
byte slot_workers[N_CALLERS];
byte slot_ram[N_CALLERS];
byte slot_gpu[N_CALLERS];
bit  slot_in_table[N_CALLERS];

/* safety violation witnesses */
bit  admitted_while_draining = 0;
bit  zombie_renewed = 0;

/* liveness tracking */
bit  callers_done = 0;
byte finished_callers = 0;

/* hidden scratch variables */
hidden byte hi;
hidden byte h_workers;
hidden byte h_ram;
hidden byte h_gpu;
hidden byte h_active;

inline check_g_invariants() {
  assert(gov_lock_holders <= 1);
  assert(admitted_while_draining == 0);
  assert(zombie_renewed == 0);
  h_workers = 0;
  h_ram = 0;
  h_gpu = 0;
  h_active = 0;
  hi = 0;
  do
  :: hi < N_CALLERS ->
       if
       :: slot_in_table[hi] == 1 && slot_state[hi] == S_LIVE ->
            h_workers = h_workers + slot_workers[hi];
            h_ram = h_ram + slot_ram[hi];
            h_gpu = h_gpu + slot_gpu[hi];
            h_active = h_active + 1
       :: else -> skip
       fi;
       hi++
  :: else -> break
  od;
  assert(h_workers <= MAX_WORKERS);
  assert(h_ram <= MAX_RAM);
  assert(h_gpu <= MAX_GPU);
  assert(h_active <= MAX_WORKERS);
}

inline acquire_gov_lock() {
  atomic {
    gov_lock == 0;
    gov_lock = 1;
    gov_lock_holders++;
    check_g_invariants();
  }
}

inline release_gov_lock() {
  atomic {
    gov_lock_holders--;
    gov_lock = 0;
    check_g_invariants();
  }
}

inline reap_locked_body() {
  hi = 0;
  do
  :: hi < N_CALLERS ->
       if
       :: slot_in_table[hi] == 1 && slot_state[hi] == S_EXPIRED ->
            slot_in_table[hi] = 0;
            slot_state[hi] = S_FREE;
            slot_workers[hi] = 0;
            slot_ram[hi] = 0;
            slot_gpu[hi] = 0
#ifndef MUT_GOV_SKIP_REAP_DEAD_PID
       :: slot_in_table[hi] == 1 && slot_state[hi] == S_DEAD_PID ->
            slot_in_table[hi] = 0;
            slot_state[hi] = S_FREE;
            slot_workers[hi] = 0;
            slot_ram[hi] = 0;
            slot_gpu[hi] = 0
#endif
       :: else -> skip
       fi;
       hi++
  :: else -> break
  od;
}

active [3] proctype Caller() {
  byte cid = _pid; /* 0, 1, 2 */
  byte req_w = 1;
  byte req_ram = 1;
  byte req_gpu = (cid < 2 -> 1 : 0);
  bit admitted = 0;
  byte cur_w = 0;
  byte cur_r = 0;
  byte cur_g = 0;
  byte j = 0;

  /* Step 1: admit() */
#ifdef MUT_GOV_SKIP_LOCK
  /* mutation: skip governor.lock around check-then-write */
  atomic {
    reap_locked_body();
    cur_w = 0; cur_r = 0; cur_g = 0; j = 0;
    do
    :: j < N_CALLERS ->
         if
         :: slot_in_table[j] == 1 ->
              cur_w = cur_w + slot_workers[j];
              cur_r = cur_r + slot_ram[j];
              cur_g = cur_g + slot_gpu[j]
         :: else -> skip
         fi;
         j++
    :: else -> break
    od;
  }
  /* yield point between read and write exposes TOCTOU race */
  if
  :: (drain == 0) && (cur_w + req_w <= MAX_WORKERS) && (cur_r + req_ram <= MAX_RAM) && (cur_g + req_gpu <= MAX_GPU) ->
       atomic {
         slot_in_table[cid] = 1;
         slot_state[cid] = S_LIVE;
         slot_workers[cid] = req_w;
         slot_ram[cid] = req_ram;
         slot_gpu[cid] = req_gpu;
         admitted = 1;
         check_g_invariants();
       }
  :: else ->
       admitted = 0
  fi;
#else
  acquire_gov_lock();
  atomic {
    reap_locked_body();
    cur_w = 0; cur_r = 0; cur_g = 0; j = 0;
    do
    :: j < N_CALLERS ->
         if
         :: slot_in_table[j] == 1 ->
              cur_w = cur_w + slot_workers[j];
              cur_r = cur_r + slot_ram[j];
              cur_g = cur_g + slot_gpu[j]
         :: else -> skip
         fi;
         j++
    :: else -> break
    od;

    if
#ifdef MUT_GOV_IGNORE_DRAIN
    :: (cur_w + req_w <= MAX_WORKERS) && (cur_r + req_ram <= MAX_RAM) && (cur_g + req_gpu <= MAX_GPU) ->
         if
         :: drain == 1 -> admitted_while_draining = 1
         :: else -> skip
         fi;
         slot_in_table[cid] = 1;
         slot_state[cid] = S_LIVE;
         slot_workers[cid] = req_w;
         slot_ram[cid] = req_ram;
         slot_gpu[cid] = req_gpu;
         admitted = 1
#else
    :: (drain == 0) && (cur_w + req_w <= MAX_WORKERS) && (cur_r + req_ram <= MAX_RAM) && (cur_g + req_gpu <= MAX_GPU) ->
         slot_in_table[cid] = 1;
         slot_state[cid] = S_LIVE;
         slot_workers[cid] = req_w;
         slot_ram[cid] = req_ram;
         slot_gpu[cid] = req_gpu;
         admitted = 1
#endif
    :: else ->
         admitted = 0
    fi;
    check_g_invariants();
  }
  release_gov_lock();
#endif

  /* Step 2: if admitted, execute lifecycle: optional expiry/crash, optional heartbeat, then release or stay dead for reap */
  if
  :: admitted == 1 ->
       /* environment may expire TTL or kill PID before heartbeat/release */
       if
       :: true -> skip /* stays live */
       :: true -> atomic {
            if
            :: slot_in_table[cid] == 1 && slot_state[cid] == S_LIVE ->
                 slot_state[cid] = S_EXPIRED
            :: else -> skip
            fi;
          }
       :: true -> atomic {
            if
            :: slot_in_table[cid] == 1 && slot_state[cid] == S_LIVE ->
                 slot_state[cid] = S_DEAD_PID
            :: else -> skip
            fi;
          }
       fi;

       /* optional heartbeat_slot() */
       if
       :: true -> skip
       :: true -> acquire_gov_lock();
          atomic {
#ifdef MUT_GOV_ZOMBIE_HEARTBEAT
            /* mutation: renew without calling reap_locked first */
            if
            :: slot_in_table[cid] == 1 ->
                 if
                 :: slot_state[cid] != S_LIVE -> zombie_renewed = 1
                 :: else -> skip
                 fi;
                 slot_state[cid] = S_LIVE
            :: else -> skip
            fi;
#else
            reap_locked_body();
            if
            :: slot_in_table[cid] == 1 && slot_state[cid] == S_LIVE ->
                 /* renewed in place */
                 skip
            :: else ->
                 /* expired/dead/released lease returns None */
                 skip
            fi;
#endif
            check_g_invariants();
          }
          release_gov_lock()
       fi;

       /* release_slot() if caller did not die via S_DEAD_PID */
       if
       :: slot_state[cid] != S_DEAD_PID ->
            acquire_gov_lock();
            atomic {
              slot_in_table[cid] = 0;
              slot_state[cid] = S_FREE;
              slot_workers[cid] = 0;
              slot_ram[cid] = 0;
              slot_gpu[cid] = 0;
              check_g_invariants();
            }
            release_gov_lock()
       :: else ->
            /* crashed caller cannot call release_slot; reaper must reclaim */
            skip
       fi
  :: else -> skip
  fi;

  atomic {
    finished_callers++;
    if
    :: finished_callers == N_CALLERS -> callers_done = 1
    :: else -> skip
    fi;
  }
}

active proctype DrainController() {
  acquire_gov_lock();
  atomic {
    drain = 1;
    check_g_invariants();
  }
  release_gov_lock();

  acquire_gov_lock();
  atomic {
    drain = 0;
    check_g_invariants();
  }
  release_gov_lock();
}

active proctype Reaper() {
  /* periodic / on-demand reap_locked() until all callers finish and no reapable slots remain */
  do
  :: !callers_done ||
     (slot_in_table[0] == 1 && (slot_state[0] == S_EXPIRED || slot_state[0] == S_DEAD_PID)) ||
     (slot_in_table[1] == 1 && (slot_state[1] == S_EXPIRED || slot_state[1] == S_DEAD_PID)) ||
     (slot_in_table[2] == 1 && (slot_state[2] == S_EXPIRED || slot_state[2] == S_DEAD_PID)) ->
       acquire_gov_lock();
       atomic {
         reap_locked_body();
         check_g_invariants();
       }
       release_gov_lock()
  :: callers_done &&
     !(slot_in_table[0] == 1 && (slot_state[0] == S_EXPIRED || slot_state[0] == S_DEAD_PID)) &&
     !(slot_in_table[1] == 1 && (slot_state[1] == S_EXPIRED || slot_state[1] == S_DEAD_PID)) &&
     !(slot_in_table[2] == 1 && (slot_state[2] == S_EXPIRED || slot_state[2] == S_DEAD_PID)) ->
       break
  od;
}

#define REAPABLE ( \
  (slot_in_table[0] == 1 && (slot_state[0] == S_EXPIRED || slot_state[0] == S_DEAD_PID)) || \
  (slot_in_table[1] == 1 && (slot_state[1] == S_EXPIRED || slot_state[1] == S_DEAD_PID)) || \
  (slot_in_table[2] == 1 && (slot_state[2] == S_EXPIRED || slot_state[2] == S_DEAD_PID)) \
)

ltl gl1 { [] (gov_lock == 1 -> <> (gov_lock == 0)) }
ltl gl2 { [] (REAPABLE -> <> (!REAPABLE)) }
