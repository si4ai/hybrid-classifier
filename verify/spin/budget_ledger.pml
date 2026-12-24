/*
 * Protocol A: Cross-process Judge budget ledger (hybrid-classifier 0.1.1 draft spec)
 *
 * Models transitions T0-T7, reserved vs dispatched sub-states, pre-send vs post-send
 * failure/crash/expiry, idempotent replays, and invariants S1-S5 + liveness L1-L2.
 *
 * Bounds: N=3 callers (Caller0 with 2 attempts on rows 0..1, Caller1 on row 2,
 * Contender replaying row 0) + Sweeper; ROWS=3, CAP_TOKENS=2, CAP_CALLS=2, W=1.
 *
 * Compile-time mutation / spec-bug flags:
 *   -DMUT_SKIP_ADMISSION       : T1 omits cap admission check (fails S1)
 *   -DMUT_POSTSEND_FREE        : T6 expires dispatched -> expired charge 0 (fails S3/S4)
 *   -DMUT_SPEC_DOUBLECOUNT     : verbatim Sec 1.5 spent_committed + unknown_charges (fails S1)
 *   -DMUT_SPEC_REPLAY_DISPATCH : verbatim Sec 1.7 T1/T2 replay on dispatched (fails single-dispatch)
 */

#define ROWS       3
#define CAP_TOKENS 2
#define CAP_CALLS  2
#define W_TOKENS   1

/* Row statuses */
#define ST_ABSENT          0
#define ST_RESERVED        1
#define ST_DISPATCHED      2
#define ST_SETTLED         3
#define ST_RELEASED        4
#define ST_EXPIRED         5
#define ST_EXPIRED_UNKNOWN 6

/* Reserve return codes */
#define RES_NONE               0
#define RES_GRANTED            1
#define RES_REPLAY_ACTIVE      2
#define RES_ALREADY_TERMINAL   3
#define RES_DENIED             4
#define RES_ALREADY_DISPATCHED 5

/* Ledger state (SQLite judge_budget.sqlite3) */
bit  ledger_lock = 0;

byte status[ROWS];
byte actual_tok[ROWS];
bit  tokens_known[ROWS];
byte charge_tok[ROWS];
bit  overage[ROWS];
bit  ever_dispatched[ROWS];

/* Adapter-observed cost-bearing dispatches (external to DB, checks S4 & single-dispatch) */
byte provider_sends[ROWS];

/* Active callers counter for clean Sweeper termination */
byte active_callers = 0;

/* Hidden scratch variables (used only inside d_step; excluded from state vector) */
hidden byte h_i;
hidden byte h_prev;
hidden byte h_spent_known;
hidden byte h_spent_all;
hidden byte h_active_res;
hidden byte h_unk_exp;
hidden byte h_unk_settled;
hidden byte h_sum_overage;
hidden byte h_spent_calls;
hidden byte h_active_calls;
hidden byte h_exp_charge;
hidden byte h_tot_tok;
hidden byte h_tot_calls;

/* Compute derived totals and check S1, S3, S4, and single-dispatch invariant */
inline check_invariants() {
  h_i = 0;
  h_spent_known = 0;
  h_spent_all = 0;
  h_active_res = 0;
  h_unk_exp = 0;
  h_unk_settled = 0;
  h_sum_overage = 0;
  h_spent_calls = 0;
  h_active_calls = 0;
  h_exp_charge = 0;

  do
  :: h_i < ROWS ->
     /* S3: per-row charge derivation */
     if
     :: status[h_i] == ST_ABSENT -> h_exp_charge = 0
     :: status[h_i] == ST_RESERVED || status[h_i] == ST_DISPATCHED -> h_exp_charge = W_TOKENS
     :: status[h_i] == ST_RELEASED || status[h_i] == ST_EXPIRED -> h_exp_charge = 0
     :: status[h_i] == ST_EXPIRED_UNKNOWN -> h_exp_charge = W_TOKENS
     :: status[h_i] == ST_SETTLED && tokens_known[h_i] == 1 -> h_exp_charge = actual_tok[h_i]
     :: status[h_i] == ST_SETTLED && tokens_known[h_i] == 0 -> h_exp_charge = W_TOKENS
     fi;
     assert(charge_tok[h_i] == h_exp_charge);

     /* S4: every adapter-observed dispatch corresponds to a row that reached dispatched */
     if
     :: provider_sends[h_i] > 0 ->
        assert(ever_dispatched[h_i] == 1);
        assert(status[h_i] == ST_DISPATCHED || status[h_i] == ST_SETTLED || status[h_i] == ST_EXPIRED_UNKNOWN);
     :: else -> skip
     fi;

     /* Single provider dispatch per attempt row (no double-billed replay) */
     assert(provider_sends[h_i] <= 1);

     /* Accumulate derived totals */
     if
     :: status[h_i] == ST_RESERVED || status[h_i] == ST_DISPATCHED ->
        h_active_res = h_active_res + W_TOKENS;
        h_active_calls = h_active_calls + 1;
     :: status[h_i] == ST_SETTLED ->
        h_spent_all = h_spent_all + charge_tok[h_i];
        h_spent_calls = h_spent_calls + 1;
        if
        :: tokens_known[h_i] == 1 -> h_spent_known = h_spent_known + actual_tok[h_i]
        :: else -> h_unk_settled = h_unk_settled + W_TOKENS
        fi;
        if
        :: overage[h_i] == 1 ->
           assert(tokens_known[h_i] == 1 && actual_tok[h_i] > W_TOKENS);
           h_sum_overage = h_sum_overage + (actual_tok[h_i] - W_TOKENS);
        :: else -> skip
        fi;
     :: status[h_i] == ST_EXPIRED_UNKNOWN ->
        h_unk_exp = h_unk_exp + W_TOKENS;
        h_spent_calls = h_spent_calls + 1;
     :: else -> skip
     fi;
     h_i++;
  :: else -> break
  od;

  /* S1: No overspend */
#ifdef MUT_SPEC_DOUBLECOUNT
  /* Verbatim Sec 1.5 formula: spent_committed (all settled) + unknown_charges (expired_unknown + settled unknown) */
  assert(h_spent_all + h_active_res + h_unk_exp + h_unk_settled <= CAP_TOKENS + h_sum_overage);
#else
  /* Disjoint partition: settled(known) + active_reserved + expired_unknown + settled(unknown) */
  assert(h_spent_known + h_active_res + h_unk_exp + h_unk_settled <= CAP_TOKENS + h_sum_overage);
#endif
  assert(h_spent_calls + h_active_calls <= CAP_CALLS);
}

/* T1 RESERVE(row r) -> sets res (one BEGIN IMMEDIATE transaction) */
inline t1_reserve(r, res) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    h_tot_tok = 0;
    h_tot_calls = 0;

    if
    :: status[r] == ST_RESERVED ->
       res = RES_REPLAY_ACTIVE;
    :: status[r] == ST_DISPATCHED ->
#ifdef MUT_SPEC_REPLAY_DISPATCH
       /* Verbatim Sec 1.7: returns existing LeaseToken on dispatched */
       res = RES_REPLAY_ACTIVE;
#else
       /* Tightened: already dispatched; caller must not re-send on same attempt */
       res = RES_ALREADY_DISPATCHED;
#endif
    :: status[r] >= ST_SETTLED ->
       res = RES_ALREADY_TERMINAL;
    :: status[r] == ST_ABSENT ->
       h_i = 0;
       do
       :: h_i < ROWS ->
          h_tot_tok = h_tot_tok + charge_tok[h_i];
          if
          :: status[h_i] == ST_RESERVED || status[h_i] == ST_DISPATCHED ||
             status[h_i] == ST_SETTLED || status[h_i] == ST_EXPIRED_UNKNOWN ->
             h_tot_calls = h_tot_calls + 1;
          :: else -> skip
          fi;
          h_i++;
       :: else -> break
       od;

#ifdef MUT_SKIP_ADMISSION
       status[r] = ST_RESERVED;
       actual_tok[r] = 0;
       tokens_known[r] = 0;
       charge_tok[r] = W_TOKENS;
       overage[r] = 0;
       res = RES_GRANTED;
#else
       if
       :: (h_tot_tok + W_TOKENS <= CAP_TOKENS) && (h_tot_calls + 1 <= CAP_CALLS) ->
          status[r] = ST_RESERVED;
          actual_tok[r] = 0;
          tokens_known[r] = 0;
          charge_tok[r] = W_TOKENS;
          overage[r] = 0;
          res = RES_GRANTED;
       :: else ->
          res = RES_DENIED;
       fi;
#endif
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* T2 MARK_DISPATCHED(row r) -> ok = 1 iff caller may proceed to send */
inline t2_mark_dispatched(r, ok) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    if
    :: status[r] == ST_RESERVED ->
       status[r] = ST_DISPATCHED;
       ever_dispatched[r] = 1;
       ok = 1;
    :: status[r] == ST_DISPATCHED ->
#ifdef MUT_SPEC_REPLAY_DISPATCH
       /* Verbatim Sec 1.7: no-op (replay) lets caller proceed to send */
       ok = 1;
#else
       /* Tightened: one-shot claim; second caller must NOT send */
       ok = 0;
#endif
    :: else ->
       ok = 0;
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* T3 SETTLE_SUCCESS / T7 LATE_SETTLE(row r, known, act_tok) */
inline t3_settle_success(r, known, act_tok) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    h_prev = status[r];
    if
    :: h_prev == ST_DISPATCHED || h_prev == ST_EXPIRED_UNKNOWN ->
       status[r] = ST_SETTLED;
       tokens_known[r] = known;
       if
       :: known == 1 ->
          actual_tok[r] = act_tok;
          charge_tok[r] = act_tok;
          if
          :: act_tok > W_TOKENS -> overage[r] = 1
          :: else -> overage[r] = 0
          fi;
       :: else ->
          actual_tok[r] = 0;
          charge_tok[r] = W_TOKENS;
          overage[r] = 0;
       fi;
    :: h_prev == ST_SETTLED ->
       /* S2 & S5: idempotent replay */
       skip;
    :: else ->
       skip;
    fi;
    if
    :: h_prev == ST_SETTLED -> assert(status[r] == ST_SETTLED)
    :: h_prev == ST_RELEASED -> assert(status[r] == ST_RELEASED)
    :: h_prev == ST_EXPIRED -> assert(status[r] == ST_EXPIRED)
    :: else -> skip
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* T4 SETTLE_ERROR pre-send (row r) */
inline t4_settle_error_pre(r) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    h_prev = status[r];
    if
    :: h_prev == ST_RESERVED || h_prev == ST_EXPIRED ->
       status[r] = ST_RELEASED;
       actual_tok[r] = 0;
       tokens_known[r] = 1;
       charge_tok[r] = 0;
       overage[r] = 0;
    :: h_prev == ST_RELEASED ->
       skip;
    :: else ->
       skip;
    fi;
    if
    :: h_prev == ST_SETTLED -> assert(status[r] == ST_SETTLED)
    :: h_prev == ST_RELEASED -> assert(status[r] == ST_RELEASED)
    :: h_prev == ST_EXPIRED_UNKNOWN -> assert(status[r] == ST_EXPIRED_UNKNOWN)
    :: else -> skip
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* T4 SETTLE_ERROR post-send (row r, is_4xx) */
inline t4_settle_error_post(r, is_4xx) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    h_prev = status[r];
    if
    :: h_prev == ST_DISPATCHED || h_prev == ST_EXPIRED_UNKNOWN ->
       status[r] = ST_SETTLED;
       if
       :: is_4xx == 1 ->
          actual_tok[r] = 0;
          tokens_known[r] = 1;
          charge_tok[r] = 0;
       :: else ->
          actual_tok[r] = 0;
          tokens_known[r] = 0;
          charge_tok[r] = W_TOKENS;
       fi;
       overage[r] = 0;
    :: h_prev == ST_SETTLED ->
       skip;
    :: else ->
       skip;
    fi;
    if
    :: h_prev == ST_SETTLED -> assert(status[r] == ST_SETTLED)
    :: h_prev == ST_RELEASED -> assert(status[r] == ST_RELEASED)
    :: h_prev == ST_EXPIRED -> assert(status[r] == ST_EXPIRED)
    :: else -> skip
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* T5 RELEASE_UNSENT(row r) */
inline t5_release_unsent(r) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    if
    :: status[r] == ST_RESERVED ->
       status[r] = ST_RELEASED;
       charge_tok[r] = 0;
    :: else ->
       skip;
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* T6 LEASE_EXPIRE(row r) */
inline t6_lease_expire(r) {
  d_step {
    assert(ledger_lock == 0);
    ledger_lock = 1;
    if
    :: status[r] == ST_RESERVED ->
       status[r] = ST_EXPIRED;
       charge_tok[r] = 0;
    :: status[r] == ST_DISPATCHED ->
#ifdef MUT_POSTSEND_FREE
       /* Mutation: improperly expire dispatched to 0 charge */
       status[r] = ST_EXPIRED;
       charge_tok[r] = 0;
#else
       status[r] = ST_EXPIRED_UNKNOWN;
       actual_tok[r] = 0;
       tokens_known[r] = 0;
       charge_tok[r] = W_TOKENS;
#endif
    :: else ->
       skip;
    fi;
    check_invariants();
    ledger_lock = 0;
  }
}

/* Run one attempt on row r; sets retryable=1 if caller may retry */
inline run_attempt(r, res, ok, retryable) {
  res = RES_NONE;
  ok = 0;
  retryable = 0;

  t1_reserve(r, res);

  if
  :: res == RES_DENIED || res == RES_ALREADY_TERMINAL || res == RES_ALREADY_DISPATCHED ->
     res = RES_NONE
  :: res == RES_GRANTED || res == RES_REPLAY_ACTIVE ->
     res = RES_NONE;
     if
     :: /* Caller crash in reserved (sweeper expires -> ST_EXPIRED) */
        skip
     :: /* T5 release unsent */
        t5_release_unsent(r)
     :: /* T4 pre-send error (connect_error / timeout_pre_send) */
        t4_settle_error_pre(r);
        retryable = 1
     :: /* T2 dispatch path */
        t2_mark_dispatched(r, ok);
        if
        :: ok == 0 ->
           skip
        :: ok == 1 ->
           ok = 0;
           d_step {
             provider_sends[r]++;
             check_invariants();
           }
           if
           :: /* Post-send crash (sweeper expires -> ST_EXPIRED_UNKNOWN) */
              skip
           :: /* T3 success with known usage = W (plus idempotent replay) */
              t3_settle_success(r, 1, W_TOKENS);
              t3_settle_success(r, 1, W_TOKENS)
           :: /* T3 success with provider overage = W + 1 */
              t3_settle_success(r, 1, W_TOKENS + 1)
           :: /* T3 success with unknown usage (tokens_known = 0) */
              t3_settle_success(r, 0, 0)
           :: /* T4 HTTP 4xx (0 tokens, 1 call) */
              t4_settle_error_post(r, 1)
           :: /* T4 HTTP 5xx / timeout_post_send (unknown tokens, retryable) */
              t4_settle_error_post(r, 0);
              retryable = 1
           fi
        fi
     fi
  fi;
}

proctype Caller0() {
  byte res = 0;
  bit ok = 0;
  bit retryable = 0;
  run_attempt(0, res, ok, retryable);
  if
  :: retryable == 1 -> run_attempt(1, res, ok, retryable)
  :: else -> skip
  fi;
  atomic { active_callers--; }
}

proctype Caller1() {
  byte res = 0;
  bit ok = 0;
  bit retryable = 0;
  run_attempt(2, res, ok, retryable);
  atomic { active_callers--; }
}

/* Concurrent caller replaying row 0 (same call_id, attempt 1) */
proctype Contender() {
  byte res = 0;
  bit ok = 0;
  bit retryable = 0;
  run_attempt(0, res, ok, retryable);
  atomic { active_callers--; }
}

/* Sweeper: expires active leases (weakly fair for L1) */
proctype Sweeper() {
  do
  :: status[0] == ST_RESERVED || status[0] == ST_DISPATCHED -> t6_lease_expire(0)
  :: status[1] == ST_RESERVED || status[1] == ST_DISPATCHED -> t6_lease_expire(1)
  :: status[2] == ST_RESERVED || status[2] == ST_DISPATCHED -> t6_lease_expire(2)
  :: active_callers == 0 &&
     status[0] != ST_RESERVED && status[0] != ST_DISPATCHED &&
     status[1] != ST_RESERVED && status[1] != ST_DISPATCHED &&
     status[2] != ST_RESERVED && status[2] != ST_DISPATCHED ->
     break
  od;
}

init {
  atomic {
    active_callers = 3;
    run Caller0();
    run Caller1();
    run Contender();
    run Sweeper();
  }
}

/* L1: Lease progress -- every active row eventually reaches a terminal state */
#define ANY_ACTIVE ((status[0] == ST_RESERVED || status[0] == ST_DISPATCHED) || (status[1] == ST_RESERVED || status[1] == ST_DISPATCHED) || (status[2] == ST_RESERVED || status[2] == ST_DISPATCHED))
#define ALL_DONE   ((status[0] != ST_RESERVED && status[0] != ST_DISPATCHED) && (status[1] != ST_RESERVED && status[1] != ST_DISPATCHED) && (status[2] != ST_RESERVED && status[2] != ST_DISPATCHED))

ltl l1 { [] (ANY_ACTIVE -> <> ALL_DONE) }

/* L2: No deadlock -- ledger lock is always eventually released */
ltl l2 { [] (ledger_lock == 1 -> <> (ledger_lock == 0)) }
