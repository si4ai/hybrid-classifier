# hybrid-classifier

`hybrid-classifier` (`hc`) trains a fast local classifier that decides high-confidence items itself and sends only uncertain gray-zone items to an LLM judge. It exists so agents and services can skip most LLM calls while keeping calibrated accept, reject, and gray decisions. Signed standalone bundles let a consumer verify and score a model without installing the training stack.

Bugs and requests: https://github.com/si4ai/hybrid-classifier/issues

hc-registry: https://si4ai.github.io/hc-registry/ (source: https://github.com/si4ai/hc-registry)

## Agent reference

Commands default to Markdown. Pass `--json` when a script parses stdout. Usage, config, and input errors exit 2 with one JSON object on stderr (`error`, `kind`, `command`, `valid_options`, `example`, `help`). See [MIGRATION-0.4.md](MIGRATION-0.4.md) for the command migration guide.

### Core 3-command workflow

| Command | Purpose |
| --- | --- |
| `hc train` | unified training: leak-free preflight (`--group-by`), recipe search, OOF calibration, distillation, declarative gates, and held-out test-once evaluation |
| `hc export` | unified standalone bundle export (`--format linear\|onnx`, `--from-ledger`, optional Ed25519 `--signing-key`/`--keyring`) with automatic verify, empty-input guard, and parity replay |
| `hc ledger status\|record\|run\|eval-suite\|shadow` | Atomic `hc-loops-ledger/1` store, multi-host wave collation, autonomous zero-token wave driver with `--on-event` hooks, TOML eval-suite runner, and shadow promotion gates |

### Inference & runtime commands

| Command | Purpose |
| --- | --- |
| `hc predict`, `hc classify` | Score text or JSONL locally across one or more profiles (`--no-judge` disables escalation; `--daemon-url` calls `hc serve`) |
| `hc bundle verify\|parity\|score\|gate\|serve\|service-template` | Verify signatures/digests/ONNX ops, replay parity fixtures, score/gate rows, or run `hc-artifactd` |
| `hc serve` | Local HTTP daemon sharing warm models across callers (`GET /health`, `POST /predict`, `GET /dashboard`) |
| `hc mcp` | JSON-RPC 2.0 MCP stdio server exposing `hc` tools to agent hosts |
| `hc-runtime` | standalone runner package (`runtime_pkg/`, supports `--version` and `--json`/`--format json|md` on `verify`/`parity`) with zero `hybrid-classifier` training dependency |
| `tools/hc_gate.sh` | POSIX gate wrapper over verified bundle scoring |

### Key flags and exit codes

- **`hc train`:** `--config <hc.toml> --classifier <name> --input <p> [--val <p>] [--test <p>] [--group-by <field>] [--search-budget <n>] [--seed <n>] [--json]`. Emits `artifact_dir`, `promoted`, `heldout_score`, `delta_vs_baseline`, and `gate_failures`; fails closed without moving `current` on failed gates or refused `--test-once-marker`. Top-level `signals` objects in JSONL merge into item metadata. Exit `0` promoted/ok, `1` gate failed, `2` usage/config/preflight error.
- **`hc export`:** `[--from-ledger <ledger.json> --classifier <name> | --artifact <dir> | --classifier <name>] --output <dir> [--license Apache-2.0|MIT] [--format auto|linear|onnx] [--target cpu|gpu|both] [--signing-key <key> --key-id <id>] [--keyring <keys.json>] [--no-verify] [--json]`. Supports `linear_logistic`, `prototype`, and `multiclass_softmax` heads. Requires `--license {Apache-2.0,MIT}` or pack metadata `license` (`manifest.json` / `hybrid-classifier.toml`; `--license` overrides pack metadata). `--from-ledger` preserves `best.profile` in `stat_block.operating_profile` and `target_perf_range`. Automatic verify + ONNX static op check + empty-input guard + parity (`>= 20` fixtures) runs before exit `0`; fails closed with no partial output on error (exit `2`).
- **`hc ledger`:**
  - `status --ledger <ledger.json> [--classifier <name>]`: champions, CPU fallback, `rollout_state`, blockers, 6-field stat block, host CPU/RAM/disk/GPU headroom.
  - `record --ledger <ledger.json> --classifier <name> [--wave-json <f>] [--collate <path>...] [--test-data <f>]`: verifies locked test-split SHA-256, atomically updates `ledger.json` and a managed summary block in `ledger.md` (preserving narrative prose), preserves a stronger overall champion when recording a weaker CPU fallback wave, and marks `paused_for_debug` on non-positive delta or failed gate (exit `0` promoted, `1` paused, `2` hash/usage error).
  - `run --ledger <ledger.json> [--continuous | --max-waves N] [--auto-export] [--export-format linear|onnx] [--on-event <cmd|url>]`: autonomous wave driver; fires `--on-event` only on `promotion`, `paused_for_debug`, `resource_throttle`, or `queue_complete`; hook commands run without a shell, use single or double quotes for grouping, and preserve backslashes on all platforms (Python API also accepts argv lists). Exit `0` ok, `1` paused, `2` error, `3` throttled.
  - `eval-suite --suite <manifest.toml> [--hc-bin <path>] [--output <report.json>]`: deterministic TOML pack suite comparison against baseline metrics. Exit `0` all pass, `1` regression, `2` error.
  - `shadow --input <shadow.jsonl> [--classifier <name>] [--min-samples N] [--min-labeled N] [--min-per-class N] [--min-precision F] [--min-recall F] [--min-f1 F] [--max-fpr F] [--max-gray-rate F] [--max-p95-latency-ms F] [--ledger <p> --update-ledger]`: shadow promotion gate checker (defaults to `--min-labeled 1`, failing closed when `n_labeled == 0`). Exit `0` promote-ready, `1` gate failed, `2` error.
- **Gate exit codes (`hc bundle score`, `hc bundle gate`, `tools/hc_gate.sh`):** `0` accept, `1` reject, `2` gray, `3` verify/signature/trust/schema error, `4` runtime/input/usage error. Unsigned bundles fail closed unless `--allow-unsigned`.
- **`hc-artifactd`:** `GET /health`, `GET /ready`, `POST /score`, `POST /gate`, `POST /reload` (loopback by default).

### Meta shadow logging & telemetry

- Self-hosted meta shadow log: `hc_judge_router`, `hc_label_noise_triage`, and `hc_warm_start_selector` log by default to `.hc/shadow/meta_shadow.jsonl` (`HC_META_SHADOW_LOG=<path>` overrides; `HC_META_SHADOW_LOG=off` disables; fail-open).
- Out-of-band CLI telemetry writes JSONL by default (`AED_TELEMETRY_PATH=off` disables; `AED_TELEMETRY_PATH=<path>` overrides; fail-open).

### Examples

```bash
# 1. Train with leak-free grouped split and declarative gates
hc train --config examples/hybrid-classifier.toml --classifier rco_concepts --input examples/rco_concepts.labeled.jsonl --json

# 2. Export verified standalone bundle (linear or ONNX)
hc export --classifier rco_concepts --output dist/rco-bundle --format onnx --json

# 3. Inspect or drive multi-pack ledger waves
hc ledger status --ledger ledger.json --json
hc ledger run --ledger ledger.json --max-waves 1 --auto-export --json

# 4. Score via verified standalone bundle or local CLI
hc bundle gate --bundle dist/rco-bundle --allow-unsigned --features '[0.1, 0.2]' --format json
hc predict --config examples/hybrid-classifier.toml --classifier rco_concepts --text 'http api route' --json
```

### Guides

- [MIGRATION-0.4.md](MIGRATION-0.4.md)
- [docs/build-your-own-classifier.md](docs/build-your-own-classifier.md)
- [docs/building-a-classifier.md](docs/building-a-classifier.md)
- [docs/standalone-bundles.md](docs/standalone-bundles.md)
- [docs/standalone-runtime-packaging.md](docs/standalone-runtime-packaging.md)
- [docs/telemetry-and-services.md](docs/telemetry-and-services.md)
- [docs/two-loop-manifests.md](docs/two-loop-manifests.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Classifiers across the si4ai ecosystem

| Repository | Classifier | Mode | Model / Version | Where it runs |
| --- | --- | --- | --- | --- |
| `repo-context-optimizer` (`rco`) | `rco_suspects` | shadow | `v0004` | `rco` CLI suspect scoring |
| `repo-context-optimizer` (`rco`) | `rco_concepts` | shadow | `bge-base` (native `hc`) | `rco map --for` and concept tagging |
| `the-mill` | `mill_topics` | shadow | `v0002` | Cloud office message / room topic tagging |
| `the-mill` | `mill_wake` | In training | candidate shadow | Cloud office wake-filter pipeline |
| `agent-efficiency-dashboard` (`aed`) | `aed_priors_triage` | shadow | bundled shadow | `aed sessions` priors review |
| `agent-efficiency-dashboard` (`aed`) | `aed_priors_dup_conflict` | shadow | bundled shadow | `aed sessions` priors duplicate/conflict detection |
| `agent-efficiency-dashboard` (`aed`) | `aed_memory_decay` | shadow | bundled shadow | `aed sessions` memory decay scoring |
| `agent-efficiency-dashboard` (`aed`) | `aed_turn_steering` | shadow | bundled shadow | `aed sessions` turn-steering analysis |
| `agent-efficiency-dashboard` (`aed`) | `aed_semantic_thrash` | shadow | bundled shadow | `aed sessions` semantic thrash detection |
| `agent-efficiency-dashboard` (`aed`) | `aed_skill_relevance` | shadow | bundled shadow | `aed sessions` skill relevance scoring |
| `agent-efficiency-dashboard` (`aed`) | `aed_cli_error_quality` | shadow | bundled shadow | `aed sessions` CLI error quality scoring |
| `agent-efficiency-dashboard` (`aed`) | `aed_rework_attribution` | shadow | bundled shadow | `aed sessions` rework attribution |
| `agent-efficiency-dashboard` (`aed`) | `aed_task_complexity` | shadow | bundled shadow | `aed sessions` task complexity scoring |
| `hybrid-classifier` (`hc`) | `hc_judge_router` | shadow | bundled `v0001` | judge routing path in `hc predict` and `hc classify` (log only, default on) |
| `hybrid-classifier` (`hc`) | `hc_label_noise_triage` | shadow | bundled `v0001` | `hc train` / `hc ledger eval-suite` label triage (log only, default on) |
| `hybrid-classifier` (`hc`) | `hc_warm_start_selector` | shadow | bundled `v0001` | `hc train` trial results (log only, default on) |
| `si4ai/.github` | `hygiene_personal_names` | In training | candidate shadow | shared CI hygiene personal-name check |

Self-hosted meta-classifiers ship inside the `hc` package under `src/hybrid_classifier/models/<name>/v0001/` and run in shadow mode only. `hc_judge_router` scores rows whose item metadata carries the training feature text under `hc_judge_router_features`; other rows are logged as skipped.

## Installation

```bash
pip install hybrid-classifier  # includes cryptography for Ed25519 bundle signing
# Optional extras: sentence-transformers, finetune, lora, onnx, http, mcp, dev
pip install "hybrid-classifier[onnx]"
```

## Declarative TOML recipes (`hc recipe`), `blend-onnx`, and `hc gate`

Built-in recipes ship as real `.toml` files in `src/hybrid_classifier/recipes/builtins/` (`cpu-fast`, `cpu-distill`, `gpu-stack`, `veto-recall-1`). Recipes are **TOML-only**, flat (at most 2 levels: `[recipe]`, `[features]`, `[train]`, `[distill]`, `[blend]`, `[gate]`, `[export]`, plus `[[views]]` or `[[members]]`), with zero runtime Python plugins. Unknown keys and bad types fail fast with key name and line number before training starts.

**Lookup order** (shared by CLI and `hybrid_classifier.recipes.run_recipe()`):
- Unnamed `hc recipe run`: uses `./recipe.toml` if present (fails fast if both `./recipe.toml` and `./recipes/recipe.toml` exist and differ), otherwise falls back to built-in `cpu-distill` when `--teacher-oof` is given, else `cpu-fast`.
- Named `hc recipe run <name_or_path>`: explicit `.toml` path -> `--recipes-dir/<name>.toml` -> `./recipes/<name>.toml` -> built-in `<name>.toml`.

```bash
# List, inspect, and scaffold TOML recipes
hc recipe list
hc recipe show cpu-distill
hc recipe init --from cpu-distill --output recipe.toml

# Run manually via CLI (or programmatically via hybrid_classifier.recipes.run_recipe)
hc recipe run --train splits/train.jsonl --out out/ --json
hc recipe run --train splits/train.jsonl --teacher-oof teacher_oof.json --out out/ --json

# Optional GPU teacher stack (8 GiB-safe frozen concat bge-base + mpnet + bf16 DeBERTa-v3)
pip install "hybrid-classifier[gpu]"
hc recipe run gpu-stack --train splits/train.jsonl --out out_gpu/ --json

# gate (OOF-only calibrate + one-shot locked-test verify)
# Score eval/test rows with the saved featurizer.json + bundle (no glue script; reads --input only)
hc recipe score --run-dir out/ --input splits/eval.jsonl --out out/eval_probs.jsonl --json

hc gate calibrate --oof out/oof_probs.json --gate-spec gate_spec.json --out out/ --json
hc gate verify --selection out/selection.json --test splits/test.jsonl --train splits/train.jsonl \
  --candidate-probs out/test_probs.json --gate-spec gate_spec.json --sentinel out/test_once.started \
  --bundle out/bundle --allow-unsigned --out out/verdict.json --json
```

`hc recipe run` saves the fitted featurizer as `<out>/featurizer.json` (JSON, no pickle) for CPU recipes. `--sign-key` accepts the same Ed25519 private key formats as `hc export --signing-key`: unencrypted PEM, base64 of 32 bytes, or 32 raw bytes. `blend_onnx` bundles always include `parity_fixtures.jsonl`, and `hc bundle verify` and `hc-runtime verify` accept `artifact_type = "blend_onnx"` by default.

Multi-member ONNX ensembles use `artifact_type = "blend_onnx"` (`[blend]` + `[[members]]`, `combine = "logit_weighted_sum" | "softmax_avg"`); `hc-runtime` verifies every member's SHA-256 and runs all members directly through ONNX Runtime with no pickle or Python plugins. See [`docs/migration-recipes-gate.md`](docs/migration-recipes-gate.md) for 0.x alpha migration notes.
