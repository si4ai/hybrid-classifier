# SPIN models of the hybrid-classifier concurrency protocols

Small models of the two concurrency protocols in
`docs/specs/concurrency-protocols.md`, written in the `spin` input language
and checked with the `spin` model checker.
A test checks the cases someone wrote down. A model check tries every order
in which the steps of the model can interleave, inside the stated bounds.

CI runs these checks automatically in the `protocol_conformance` job of `.github/workflows/ci.yml` whenever protocol, concurrency, or `verify/spin/**` files change. You can also run them locally on demand with `./verify/spin/run.sh`.

| File | What it models |
| :--- | :--- |
| `budget_ledger.pml` | protocol A, the cross-process judge budget ledger: transitions T0-T7, the `reserved` and `dispatched` sub-states, pre-send and post-send failure, crash and lease expiry, idempotent replays, and the one-shot `reserved -> dispatched` claim (a replay of a dispatched attempt returns `AlreadyDispatched`). Safety covers S1-S5 and S6 (at most one provider send per attempt). Liveness covers L1 (lease progress) and L2 (the ledger lock is always released). Bounds: 3 callers plus a sweeper, 3 rows, `CAP_TOKENS=2`, `CAP_CALLS=2`, one token reserved per attempt. |
| `promotion_store.pml` | protocol B, the PromotionStore atomic swap: transitions W1-W7 and R1, the cross-process writer lock, staging, hash and gate checks, the `current` swap, the history rewrite, writer crashes, and lock-free per-request readers. Safety covers P1-P3 and P5. Liveness covers P4 (a reader never waits on the writer lock). Bounds: 2 writers (loop or train, and rollback), 2 readers, 3 version slots, history of at most 5 entries. The loop or train writer runs up to 3 publish operations, so a later loop promote can see a baseline recorded before another writer changed `current`. |
| `run.sh` | runs all 14 checks one after another with fixed flags, compares each result with its expectation, and exits nonzero on any difference. It removes its temporary `pan*`, `*.trail` and `_spin_nvr.tmp` files when it exits. |

Each model also has switches that break one rule on purpose. A switch whose
check is expected to fail shows that the property can catch that mistake, so
a passing check is not vacuous. Four of the switches restore a draft-spec bug or omit a guard
that the SPIN pass found before the spec was locked
(`MUT_SPEC_DOUBLECOUNT`, `MUT_SPEC_REPLAY_DISPATCH`, `MUT_W7_APPEND_OLD`, `MUT_SKIP_BASELINE_CAS`).

## Run

From the repository root:

```
./verify/spin/run.sh
```

Needs `spin` 6.5.x and a C compiler. The run below used spin version 6.5.1
(20 december 2019).

## Results

Last full run: 2026-12-24, on `release/0.1.2` base b6b8696 (shipped 0.1.1).
14 checks matched their expectation, 0 mismatches.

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

"expect" is the outcome the check must produce. "OK" means the outcome
matched it. For a check that expects `fail`, the violation is the point.

## Alignment with the locked spec and the 0.1.1 code

- Protocol A: the default model uses the locked rules (one-shot T2 claim,
  disjoint charge sums). The two A-spec switches restore the draft bugs, and
  both still fail as expected.
- Protocol B, W7: the default model follows the shipped truncate rule in
  `PromotionStore._reconcile_unlocked`. If `current` is already in history,
  history is truncated to the last occurrence of `current`; `current` is
  appended only when it is absent. The no-duplicate history assertion is
  always on, and the default safety check passes. `MUT_W7_APPEND_OLD`
  restores the draft append rule and fails that assertion at depth 175.
- Protocol B, W3: the default model records `baseline_version` at W1, before
  the writer lock, and a loop promote applies only when
  `baseline_version == current` under the lock, matching `promote()` when the
  loop passes `baseline_version`. Train publish does not use that guard.
  `MUT_SKIP_BASELINE_CAS` skips the guard and fails the stale-baseline
  assertion at depth 225.
