# SPIN models of the hybrid-classifier concurrency protocols

Small models of the two concurrency protocols in
`docs/specs/concurrency-protocols.md`, written in the `spin` input language
and checked with the `spin` model checker.
A test checks the cases someone wrote down. A model check tries every order
in which the steps of the model can interleave, inside the stated bounds.

These checks run locally, on demand. CI does not run them.

| File | What it models |
| :--- | :--- |
| `budget_ledger.pml` | Protocol A, the cross-process Judge budget ledger: transitions T0-T7, the `reserved` and `dispatched` sub-states, pre-send and post-send failure, crash and lease expiry, idempotent replays, and the one-shot `reserved -> dispatched` claim (a replay of a dispatched attempt returns `AlreadyDispatched`). Safety covers S1-S5 and S6 (at most one provider send per attempt). Liveness covers L1 (lease progress) and L2 (the ledger lock is always released). Bounds: 3 callers plus a sweeper, 3 rows, `CAP_TOKENS=2`, `CAP_CALLS=2`, one token reserved per attempt. |
| `promotion_store.pml` | Protocol B, the PromotionStore atomic swap: transitions W1-W7 and R1, the cross-process writer lock, staging, hash and gate checks, the `current` swap, the history rewrite, writer crashes, and lock-free per-request readers. Safety covers P1-P3 and P5. Liveness covers P4 (a reader never waits on the writer lock). Bounds: 2 writers (loop or train, and rollback), 2 readers, 3 version slots, history of at most 5 entries. |
| `run.sh` | runs all 13 checks one after another with fixed flags, compares each result with its expectation, and exits nonzero on any difference. It removes its temporary `pan*`, `*.trail` and `_spin_nvr.tmp` files when it exits. |

Each model also has switches that break one rule on purpose. A switch whose
check is expected to fail shows that the property can catch that mistake, so
a passing check is not vacuous. Two of the switches restore a draft-spec bug
that the SPIN pass found before the spec was locked
(`MUT_SPEC_DOUBLECOUNT`, `MUT_SPEC_REPLAY_DISPATCH`).

## Run

From the repository root:

```
./verify/spin/run.sh
```

Needs `spin` 6.5.x and a C compiler. The run below used Spin Version 6.5.1
(20 December 2019).

## Results

Last full run: 2026-12-24, on `main` 8ac7ff2 (0.1.1). 13 checks matched
their expectation, 0 mismatches.

| Check | Model | States | Depth | Errors | Expect | Result |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| A: Safety (S1-S5 + 1-dispatch) | `budget_ledger.pml` | 114541 | 47 | 0 | pass | OK |
| A: Liveness L1 (lease progress) | `budget_ledger.pml` | 189626 | 91 | 0 | pass | OK |
| A: Liveness L2 (lock release) | `budget_ledger.pml` | 114541 | 91 | 0 | pass | OK |
| A-mut: MUT_SKIP_ADMISSION | `budget_ledger.pml` | 2572 | 45 | 1 | fail | OK |
| A-mut: MUT_POSTSEND_FREE | `budget_ledger.pml` | 123 | 32 | 1 | fail | OK |
| A-spec: MUT_SPEC_DOUBLECOUNT | `budget_ledger.pml` | 2255 | 42 | 1 | fail | OK |
| A-spec: MUT_SPEC_REPLAY_DISPATCH | `budget_ledger.pml` | 21581 | 46 | 1 | fail | OK |
| B: Safety (P1-P3, P5) | `promotion_store.pml` | 246998 | 174 | 0 | pass | OK |
| B: Liveness P4 (lock-free read) | `promotion_store.pml` | 561850 | 236 | 0 | pass | OK |
| B-mut: MUT_SAVE_CANDIDATE_010 | `promotion_store.pml` | 85 | 142 | 1 | fail | OK |
| B-mut: MUT_SKIP_LOCK | `promotion_store.pml` | 112 | 140 | 1 | fail | OK |
| B-mut: MUT_SKIP_GATE_IN_PROMOTE | `promotion_store.pml` | 90 | 140 | 1 | fail | OK |
| B-spec: CHECK_ROLLBACK_HIST_DUP | `promotion_store.pml` | 254 | 171 | 1 | fail | OK |

"Expect" is the outcome the check must produce. "OK" means the outcome
matched it. For a check that expects `fail`, the violation is the point.

## Alignment with the locked spec and the 0.1.1 code

- Protocol A: the default model uses the locked rules (one-shot T2 claim,
  disjoint charge sums). The two A-spec switches restore the draft bugs, and
  both still fail as expected.
- Protocol B, W7: the model still reconciles history the draft way. Its
  `reconcile_history` appends `current` whenever `current` is not the last
  history entry. The locked spec (section 2, W7) and the shipped code
  (`PromotionStore._reconcile_unlocked`) instead truncate history to the last
  occurrence of `current` when `current` is already present, and append only
  when it is absent. So `CHECK_ROLLBACK_HIST_DUP` fails at depth 171 on the
  draft behavior, which is the counterexample the SPIN pass reported. It does
  not check the truncate rule.
- Protocol B, W3: the model has no `baseline_version == current`
  compare-and-set guard. Staging runs outside the lock in the model, as in the
  spec, but the stale-baseline race that the guard closes is not modelled.

The two Protocol B gaps are model drift to fix in the model. They are not
findings against the code.
