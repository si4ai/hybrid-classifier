#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

cleanup() {
  rm -f pan pan.* pan_* *.trail _spin_nvr.tmp
}
trap cleanup EXIT

PASS=0
FAIL=0

run_check() {
  local label="$1"
  local model="$2"
  local mode="$3"      # safety | ltl
  local expect="$4"    # pass | fail
  local extra_def="$5" # e.g. -DMUT_... or ""
  local ltl_name="$6"  # e.g. l1 or ""

  rm -f pan pan.* *.trail _spin_nvr.tmp
  if [ -n "$extra_def" ]; then
    spin -a "$extra_def" "$model" >/dev/null
  else
    spin -a "$model" >/dev/null
  fi

  local out
  if [ "$mode" = "safety" ]; then
    gcc -O1 -DSAFETY -DNOCLAIM -o pan pan.c
    out="$(./pan -m50000 2>&1 || true)"
  else
    gcc -O1 -o pan pan.c
    out="$(./pan -a -f -N "$ltl_name" -m50000 2>&1 || true)"
  fi

  local states depth errs viol
  states="$(printf "%s\n" "$out" | awk '/states, stored/{print $1; exit}')"
  depth="$(printf "%s\n" "$out" | awk '/depth reached/{for(i=1;i<=NF;i++) if($i=="reached") {gsub(",","",$(i+1)); print $(i+1); exit}}')"
  errs="$(printf "%s\n" "$out" | awk '/errors:/{for(i=1;i<=NF;i++) if($i=="errors:") {print $(i+1); exit}}')"
  viol="$(printf "%s\n" "$out" | awk '/assertion violated/{print; exit}')"

  local actual="fail"
  if [ "${errs:-1}" = "0" ]; then
    actual="pass"
  fi

  local verdict="OK"
  if [ "$actual" != "$expect" ]; then
    verdict="MISMATCH"
    FAIL=$((FAIL + 1))
  else
    PASS=$((PASS + 1))
  fi

  printf "%-34s | %-19s | states=%-7s | depth=%-3s | errors=%-1s | expect=%-4s | %s\n" \
    "$label" "$model" "${states:-?}" "${depth:-?}" "${errs:-?}" "$expect" "$verdict"
  if [ -n "$viol" ]; then
    printf "    -> %s\n" "$viol"
  fi
}

echo "SPIN version: $(spin -V)"
echo "----------------------------------------------------------------------------------------------------------"

# Protocol A: budget_ledger.pml
run_check "A: safety (S1-S5 + 1-dispatch)"  "budget_ledger.pml"   "safety" "pass" ""                           ""
run_check "A: liveness L1 (lease progress)" "budget_ledger.pml"   "ltl"    "pass" ""                           "l1"
run_check "A: liveness L2 (lock release)"   "budget_ledger.pml"   "ltl"    "pass" ""                           "l2"
run_check "A-mut: MUT_SKIP_ADMISSION"       "budget_ledger.pml"   "safety" "fail" "-DMUT_SKIP_ADMISSION"       ""
run_check "A-mut: MUT_POSTSEND_FREE"        "budget_ledger.pml"   "safety" "fail" "-DMUT_POSTSEND_FREE"        ""
run_check "A-spec: MUT_SPEC_DOUBLECOUNT"    "budget_ledger.pml"   "safety" "fail" "-DMUT_SPEC_DOUBLECOUNT"     ""
run_check "A-spec: MUT_SPEC_REPLAY_DISPATCH" "budget_ledger.pml"  "safety" "fail" "-DMUT_SPEC_REPLAY_DISPATCH" ""

# Protocol B: promotion_store.pml
run_check "B: safety (P1-P3, P5)"           "promotion_store.pml" "safety" "pass" ""                           ""
run_check "B: liveness P4 (lock-free read)" "promotion_store.pml" "ltl"    "pass" ""                           "p4"
run_check "B-mut: MUT_SAVE_CANDIDATE_010"   "promotion_store.pml" "safety" "fail" "-DMUT_SAVE_CANDIDATE_010"   ""
run_check "B-mut: MUT_SKIP_LOCK"            "promotion_store.pml" "safety" "fail" "-DMUT_SKIP_LOCK"            ""
run_check "B-mut: MUT_SKIP_GATE_IN_PROMOTE" "promotion_store.pml" "safety" "fail" "-DMUT_SKIP_GATE_IN_PROMOTE" ""
run_check "B-mut: MUT_W7_APPEND_OLD"        "promotion_store.pml" "safety" "fail" "-DMUT_W7_APPEND_OLD"        ""
run_check "B-mut: MUT_SKIP_BASELINE_CAS"    "promotion_store.pml" "safety" "fail" "-DMUT_SKIP_BASELINE_CAS"    ""


# protocol C: docs/protocol/hc_loop.pml (three-track loop + outer scheduler)
run_check "C: safety (C1-C5)"               "../../docs/protocol/hc_loop.pml" "safety" "pass" ""                           ""
run_check "C: liveness track A unblocked"   "../../docs/protocol/hc_loop.pml" "ltl"    "pass" ""                           "c_track_a_liveness"
run_check "C: liveness no starvation"       "../../docs/protocol/hc_loop.pml" "ltl"    "pass" ""                           "c_no_starvation"
run_check "C-mut: MUT_SKIP_CAS"             "../../docs/protocol/hc_loop.pml" "safety" "fail" "-DMUT_SKIP_CAS"             ""
run_check "C-mut: MUT_ALLOW_STALE_BUNDLE"   "../../docs/protocol/hc_loop.pml" "safety" "fail" "-DMUT_ALLOW_STALE_BUNDLE"   ""
run_check "C-mut: MUT_PAUSE_BLOCKS_TRACK_A" "../../docs/protocol/hc_loop.pml" "ltl"    "fail" "-DMUT_PAUSE_BLOCKS_TRACK_A" "c_track_a_liveness"
run_check "C-mut: MUT_NO_STARVATION_AGING"  "../../docs/protocol/hc_loop.pml" "safety" "fail" "-DMUT_NO_STARVATION_AGING"  ""

echo "----------------------------------------------------------------------------------------------------------"
echo "summary: $PASS checks matched expectation, $FAIL mismatches."
[ "$FAIL" -eq 0 ]
