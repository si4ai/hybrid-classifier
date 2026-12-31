/*
 * Protocol E: signed standalone bundle verification strict stage ordering.
 *
 * Models src/hybrid_classifier/bundles/verify.py (PR #105).
 *
 * STAGES = ("manifest", "signatures", "artifact_type", "files", "contents", "complete")
 *
 * Strict order of operations:
 *   1. manifest      : root dir & manifest.json non-symlink, strict JSON + finite floats + schema
 *   2. signatures    : verify_manifest_signatures against out-of-band keyring BEFORE any other file
 *   3. artifact_type : allowlist & schema_version contract check BEFORE touching files or models
 *   4. files         : files[] containment, size, sha256, no symlinks/special/unlisted, license hash
 *   5. contents      : calibration finite floats + static ONNX inspection
 *   6. complete      : ok = true
 *
 * Safety invariants:
 *   V1: strict prefix ordering (no stage executes unless all prior stages passed)
 *   V2: fail-closed ok (result_ok == 1 iff all 5 stages ok and final stage == STAGE_COMPLETE)
 *   V3: fail-fast stop (first failing stage terminates verification at that exact stage)
 *
 * Compile-time mutation flags (each must fail verification):
 *   -DMUT_VERIFY_FILES_BEFORE_SIG  : hashes files[] before verifying signatures (breaks V1)
 *   -DMUT_VERIFY_ONNX_BEFORE_FILES : inspects ONNX/calibration before files[] check (breaks V1)
 *   -DMUT_VERIFY_OK_ON_PARTIAL     : returns ok=1 when contents check fails (breaks V2)
 */

#define STAGE_NONE          0
#define STAGE_MANIFEST      1
#define STAGE_SIGNATURES    2
#define STAGE_ARTIFACT_TYPE 3
#define STAGE_FILES         4
#define STAGE_CONTENTS      5
#define STAGE_COMPLETE      6

/* adversarial bundle properties (all 32 combinations explored) */
bit manifest_ok = 0;
bit sig_ok = 0;
bit type_ok = 0;
bit files_ok = 0;
bit contents_ok = 0;

/* stage execution & pass witnesses */
bit manifest_passed = 0;
bit sig_checked = 0;
bit sig_passed = 0;
bit type_checked = 0;
bit type_passed = 0;
bit files_touched = 0;
bit files_passed = 0;
bit contents_inspected = 0;
bit contents_passed = 0;

/* final result */
byte result_stage = STAGE_NONE;
bit  result_ok = 0;
bit  done = 0;

inline check_v_invariants() {
  /* V1: strict prefix ordering */
  assert(!sig_checked || manifest_passed);
  assert(!type_checked || (manifest_passed && sig_passed));
  assert(!files_touched || (manifest_passed && sig_passed && type_passed));
  assert(!contents_inspected || (manifest_passed && sig_passed && type_passed && files_passed));

  /* V2: fail-closed ok */
  if
  :: done == 1 ->
       assert(!result_ok || (manifest_ok && sig_ok && type_ok && files_ok && contents_ok && result_stage == STAGE_COMPLETE));
       assert(!(manifest_ok && sig_ok && type_ok && files_ok && contents_ok) || (result_ok && result_stage == STAGE_COMPLETE));
       /* V3: exact failing stage reported */
       assert(manifest_ok || (!result_ok && result_stage == STAGE_MANIFEST));
       assert(!(manifest_ok && !sig_ok) || (!result_ok && result_stage == STAGE_SIGNATURES));
       assert(!(manifest_ok && sig_ok && !type_ok) || (!result_ok && result_stage == STAGE_ARTIFACT_TYPE));
       assert(!(manifest_ok && sig_ok && type_ok && !files_ok) || (!result_ok && result_stage == STAGE_FILES));
       assert(!(manifest_ok && sig_ok && type_ok && files_ok && !contents_ok) || (!result_ok && result_stage == STAGE_CONTENTS))
  :: else -> skip
  fi;
}

proctype verifier() {
  /* non-deterministically pick any bundle state */
  if :: manifest_ok = 0 :: manifest_ok = 1 fi;
  if :: sig_ok = 0      :: sig_ok = 1      fi;
  if :: type_ok = 0     :: type_ok = 1     fi;
  if :: files_ok = 0    :: files_ok = 1    fi;
  if :: contents_ok = 0 :: contents_ok = 1 fi;

  /* Stage 1: manifest */
  if
  :: manifest_ok == 1 ->
       manifest_passed = 1;
       check_v_invariants()
  :: else ->
       result_ok = 0;
       result_stage = STAGE_MANIFEST;
       done = 1;
       check_v_invariants();
       goto finish
  fi;

#ifdef MUT_VERIFY_FILES_BEFORE_SIG
  /* mutation: touch files[] before checking signatures */
  files_touched = 1;
  check_v_invariants();
#endif

  /* Stage 2: signatures against out-of-band keyring */
  sig_checked = 1;
  check_v_invariants();
  if
  :: sig_ok == 1 ->
       sig_passed = 1;
       check_v_invariants()
  :: else ->
       result_ok = 0;
       result_stage = STAGE_SIGNATURES;
       done = 1;
       check_v_invariants();
       goto finish
  fi;

  /* Stage 3: artifact_type contract */
  type_checked = 1;
  check_v_invariants();
  if
  :: type_ok == 1 ->
       type_passed = 1;
       check_v_invariants()
  :: else ->
       result_ok = 0;
       result_stage = STAGE_ARTIFACT_TYPE;
       done = 1;
       check_v_invariants();
       goto finish
  fi;

#ifdef MUT_VERIFY_ONNX_BEFORE_FILES
  /* mutation: inspect ONNX/calibration before verifying files[] containment and sha256 */
  contents_inspected = 1;
  check_v_invariants();
#endif

  /* Stage 4: files[] containment, size, sha256, no symlinks/unlisted */
  files_touched = 1;
  check_v_invariants();
  if
  :: files_ok == 1 ->
       files_passed = 1;
       check_v_invariants()
  :: else ->
       result_ok = 0;
       result_stage = STAGE_FILES;
       done = 1;
       check_v_invariants();
       goto finish
  fi;

  /* Stage 5: calibration finite floats + static ONNX inspection */
  contents_inspected = 1;
  check_v_invariants();
  if
  :: contents_ok == 1 ->
       contents_passed = 1;
       result_ok = 1;
       result_stage = STAGE_COMPLETE;
       done = 1;
       check_v_invariants()
  :: else ->
#ifdef MUT_VERIFY_OK_ON_PARTIAL
       result_ok = 1;
       result_stage = STAGE_COMPLETE;
#else
       result_ok = 0;
       result_stage = STAGE_CONTENTS;
#endif
       done = 1;
       check_v_invariants()
  fi;

finish:
  skip
}

init {
  run verifier();
}
