# Changelog

## 0.4.2 - 2027-01-02

### added

- recipes,bundles,gate: unified TOML recipes, blend-onnx runtime, and hc gate

### changed

- recipes: skip onnx tests with skipif so selected ids collect without onnxruntime

### fixed

- runtime,recipes: allow blend_onnx in runtime verify, write blend parity fixtures, recipe sign-key formats, recipe score
- recipes,gate: support pack label formats and explicit recipe paths
- export,eval: direct cryptography dep, --license, multiclass_softmax ONNX, from-ledger profile, eval-suite --hc-bin

### security & provenance

- **rco security scan:** version `0.4.8`; outcome `not recorded` (findings: not recorded)
- **scan classifiers:** none
- **hc / hc-runtime:** version `hc 0.2.4, hc-runtime 0.4.1`; verification `not recorded`
- **shipped classifier bundles:** `hc_judge_router` (id=`v0001`, manifest_sha256=`e9e9de0a5fb210eb6b745ef8710db0db820559cf81986a547af25c15ca2def5b`, mode=`not recorded`); `hc_label_noise_triage` (id=`v0001`, manifest_sha256=`0911956da2c07497f4ca986b8fc45e85c1d09a2a42df519339faf6b1bb48ae7f`, mode=`not recorded`); `hc_warm_start_selector` (id=`v0001`, manifest_sha256=`af2cb184f01f21d237e0a2ec2a47b8bf9859a042d4d271b26699bce1221c5400`, mode=`not recorded`)

## 0.4.1 - 2027-01-02

### changed

- hc: use POSIX paths in TOML fixture for Windows compatibility

### fixed

- hc: preserve legacy signal behavior, truthful from-ledger/auto-export stats, and champion floor
- export: report parity failures without masking the export error
- tests: use os.pathsep for PYTHONPATH in hc-runtime CLI test
- hc: resolve 13 workflow and runtime issues for 0.4.1

### security & provenance

- **rco security scan:** version `0.4.8`; outcome `not recorded` (findings: not recorded)
- **scan classifiers:** none
- **hc / hc-runtime:** version `hc 0.2.4`; verification `not recorded`
- **shipped classifier bundles:** `hc_judge_router` (id=`v0001`, manifest_sha256=`e9e9de0a5fb210eb6b745ef8710db0db820559cf81986a547af25c15ca2def5b`, mode=`not recorded`); `hc_label_noise_triage` (id=`v0001`, manifest_sha256=`0911956da2c07497f4ca986b8fc45e85c1d09a2a42df519339faf6b1bb48ae7f`, mode=`not recorded`); `hc_warm_start_selector` (id=`v0001`, manifest_sha256=`af2cb184f01f21d237e0a2ec2a47b8bf9859a042d4d271b26699bce1221c5400`, mode=`not recorded`)

## 0.4.0 - 2027-01-01

### added

- add unified hc export, hc ledger, and 0.4.0 migration docs
- unify hc train CLI and remove 14 legacy commands
- add default-on local JSONL telemetry for CLI invocations

### changed

- align custom output stream with platform newline handling

### fixed

- align runtime parity eps and ledger champion lookup
- restrict test-once marker permissions to 0o600
- count Windows newline bytes in CLI telemetry

### security & provenance

- **rco security scan:** version `0.4.8`; outcome `not recorded` (findings: not recorded)
- **scan classifiers:** none
- **hc / hc-runtime:** version `hc 0.2.4`; verification `not recorded`
- **shipped classifier bundles:** `hc_judge_router` (id=`v0001`, manifest_sha256=`e9e9de0a5fb210eb6b745ef8710db0db820559cf81986a547af25c15ca2def5b`, mode=`not recorded`); `hc_label_noise_triage` (id=`v0001`, manifest_sha256=`0911956da2c07497f4ca986b8fc45e85c1d09a2a42df519339faf6b1bb48ae7f`, mode=`not recorded`); `hc_warm_start_selector` (id=`v0001`, manifest_sha256=`af2cb184f01f21d237e0a2ec2a47b8bf9859a042d4d271b26699bce1221c5400`, mode=`not recorded`)

## 0.3.3 - 2027-01-01

### changed

- expect the new shared workflow pin
- spell out hc-runtime install commands and extras
- use shared release_build for hc-runtime and expand runtime README

### fixed

- address hc 0.3.1 dogfood findings for 0.3.3

### security & provenance

- **rco security scan:** version `0.4.8`; outcome `not recorded` (findings: not recorded)
- **scan classifiers:** none
- **hc / hc-runtime:** version `hc 0.2.4`; verification `not recorded`
- **shipped classifier bundles:** `hc_judge_router` (id=`v0001`, manifest_sha256=`e9e9de0a5fb210eb6b745ef8710db0db820559cf81986a547af25c15ca2def5b`, mode=`not recorded`); `hc_label_noise_triage` (id=`v0001`, manifest_sha256=`0911956da2c07497f4ca986b8fc45e85c1d09a2a42df519339faf6b1bb48ae7f`, mode=`not recorded`); `hc_warm_start_selector` (id=`v0001`, manifest_sha256=`af2cb184f01f21d237e0a2ec2a47b8bf9859a042d4d271b26699bce1221c5400`, mode=`not recorded`)

## 0.3.2 - 2027-01-01

### changed

- 0.3.2: remeasure follow-ups, runtime publish, and README reference
- enforce strict bundle file allowlist and ONNX external-data file types

### security & provenance

- **rco security scan:** version `0.4.8`; outcome `not recorded` (findings: not recorded)
- **scan classifiers:** none
- **hc / hc-runtime:** version `hc 0.2.4`; verification `not recorded`
- **shipped classifier bundles:** `hc_judge_router` (id=`v0001`, manifest_sha256=`e9e9de0a5fb210eb6b745ef8710db0db820559cf81986a547af25c15ca2def5b`, mode=`not recorded`); `hc_label_noise_triage` (id=`v0001`, manifest_sha256=`0911956da2c07497f4ca986b8fc45e85c1d09a2a42df519339faf6b1bb48ae7f`, mode=`not recorded`); `hc_warm_start_selector` (id=`v0001`, manifest_sha256=`af2cb184f01f21d237e0a2ec2a47b8bf9859a042d4d271b26699bce1221c5400`, mode=`not recorded`)

## 0.3.1 - 2027-01-01

### added

- 0.3.1: show backend, precheck, and bundle fields on dashboard cards
- 0.3.1: standalone hc-runtime packaging split, hc_gate.sh, and slim container
- 0.3.1: automatic ONNX export, runtime matrix, and live parity proof
- 0.3.1: resolve remeasure nits, manifest metadata, and Windows pid check

### changed

- PyPI hybrid-classifier 0.3.0 rejects default bundles written by 0.3.1, including plain hc train exports, because of unknown stat_block fields model_backend and target_perf_range. Consumers of those bundles must upgrade to 0.3.1 first.
- 0.3.1: agent-first README refresh and default-on meta shadow logging
- keep Windows startup variables in standalone runtime subprocess
- load pyproject with tomli on Python 3.10

### security & provenance

- **rco security scan:** version `0.4.8`; outcome `not recorded` (findings: not recorded)
- **scan classifiers:** none
- **hc / hc-runtime:** version `hc 0.2.4`; verification `not recorded`
- **shipped classifier bundles:** `hc_judge_router` (id=`v0001`, manifest_sha256=`e9e9de0a5fb210eb6b745ef8710db0db820559cf81986a547af25c15ca2def5b`, mode=`not recorded`); `hc_label_noise_triage` (id=`v0001`, manifest_sha256=`0911956da2c07497f4ca986b8fc45e85c1d09a2a42df519339faf6b1bb48ae7f`, mode=`not recorded`); `hc_warm_start_selector` (id=`v0001`, manifest_sha256=`af2cb184f01f21d237e0a2ec2a47b8bf9859a042d4d271b26699bce1221c5400`, mode=`not recorded`)
