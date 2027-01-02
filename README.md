# hybrid-classifier

`hybrid-classifier` (`hc`) trains a fast local classifier that decides high-confidence items itself and sends only uncertain gray-zone items to an LLM judge. It exists so agents and services can skip most LLM calls while keeping calibrated accept, reject, and gray decisions. Signed standalone bundles let a consumer verify and score a model without installing the training stack.

Bugs and requests: https://github.com/si4ai/hybrid-classifier/issues

## Agent reference

Commands default to Markdown. Pass `--json` when a script parses stdout. Usage, config, and input errors exit 2 with one JSON object on stderr (`error`, `kind`, `command`, `valid_options`, `example`, `help`).

| Command | Purpose |
| --- | --- |
| `hc train`, `hc search`, `hc loop`, `hc collate`, `hc eval` | train, search, loop, collate, and evaluate |
| `hc predict`, `hc classify`, `hc serve` | score locally; gray items escalate to the judge unless `--no-judge` |
| `hc export --output DIR [--target cpu\|gpu\|both] [--format auto\|linear\|onnx\|md\|json] [--json\|--md]` | write a standalone bundle directory, not a pip wheel |
| `hc bundle verify\|score\|gate` | verify and score a bundle |
| `hc-artifactd` / `hc bundle serve` | loopback HTTP daemon |
| `hc-runtime` | standalone runner package (`runtime_pkg/`), no `hybrid-classifier` dependency |
| `tools/hc_gate.sh` | POSIX gate wrapper |

Export contract flags: `--feature-schema`, `--text-preprocess`, `--min-runner-version`, `--cycle-id`, `--model-backend`, `--target-perf-range`, `--signing-key`, `--key-id`. Signing needs the `signing` extra (`cryptography`).

Bundle files: `manifest.json` (SHA-256 of every file, optional Ed25519 signature, advisory `stat_block` with `cycle_id`, `model_backend`, `operating_profile`, `target_perf_range`; with no holdout eval attached, export records `eval_split: "parity_fixtures"` and `label_source: "synthetic"` because `stat_block` then describes the synthetic `parity_fixtures.jsonl`), `calibration.json`, `parity_fixtures.jsonl`, and either `head_linear.json` (zero-dep CPU, `blas_linear`) or `model.onnx` (portable CPU via `onnxruntime`, or GPU batch via `onnxruntime-gpu`). No pickle, joblib, or unsafe `torch.load`. Verification rejects any listed or present file outside the declarative allowlist (manifest, signature, JSON/JSONL, ONNX, SafeTensors) and rejects custom ONNX domains, unknown ONNX operators, and external tensor data outside that allowlist or outside the bundle.

Runtime matrix: `zero_dep_cpu` = `head_linear.json` + `blas_linear`; `portable_cpu` = `model.onnx` + `onnxruntime`; `gpu_batch` = `model.onnx` + `onnxruntime-gpu` or native PyTorch. `--format auto` picks linear for CPU and ONNX for GPU or both.

Gate exit codes (`hc bundle score`, `hc bundle gate`, `tools/hc_gate.sh`): `0` accept, `1` reject, `2` gray, `3` verify/signature/trust/schema error, `4` runtime/input/usage error. Unsigned bundles fail closed unless `--allow-unsigned`.

`hc-artifactd`: `GET /health`, `GET /info`, `POST /score`, `POST /reload`. Binds `127.0.0.1` unless `--allow-non-local`.

Self-hosted meta shadow log: `hc_judge_router`, `hc_label_noise_triage`, and `hc_warm_start_selector` log by default to `.hc/shadow/meta_shadow.jsonl`. `HC_META_SHADOW_LOG=<path>` redirects the JSONL file. `HC_META_SHADOW_LOG=off`, `0`, or `false` disables logging. Logging is fail-open and never changes stdout, routing, labels, search order, or the exit code.

Local CLI telemetry (default ON): each CLI invocation appends one local JSONL event to `${XDG_STATE_HOME:-~/.local/state}/aed/telemetry.jsonl` (Windows: `%LOCALAPPDATA%/aed/telemetry.jsonl`, else `~/.local/state/aed/telemetry.jsonl`). No network transmission. Set `AED_TELEMETRY_PATH=off` (also `0`, `false`, `none`) to disable, or set it to a file path to write elsewhere (first non-empty entry when separated by the OS path separator). Write failures are silent. Event fields: `ts`, `tool`, `tool_version`, `cmd`, `exit_code`, `duration_ms`, `shown_bytes`, `raw_bytes`, `agent`, `host`. The command field records only the command name, never its arguments; `agent` is `AED_AGENT`, else `MILL_DESK`, else empty.

Guides: [docs/build-your-own-classifier.md](docs/build-your-own-classifier.md), [docs/building-a-classifier.md](docs/building-a-classifier.md), [docs/standalone-bundles.md](docs/standalone-bundles.md), [docs/standalone-runtime-packaging.md](docs/standalone-runtime-packaging.md), [docs/telemetry-and-services.md](docs/telemetry-and-services.md), [docs/two-loop-manifests.md](docs/two-loop-manifests.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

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
| `hybrid-classifier` (`hc`) | `hc_label_noise_triage` | shadow | bundled `v0001` | `hc eval` label triage (log only, default on) |
| `hybrid-classifier` (`hc`) | `hc_warm_start_selector` | shadow | bundled `v0001` | `hc search` trial results (log only, default on) |
| `si4ai/.github` | `hygiene_personal_names` | In training | candidate shadow | shared CI hygiene personal-name check |

Self-hosted meta-classifiers ship inside the `hc` package under `src/hybrid_classifier/models/<name>/v0001/` and run in shadow mode only. `hc_judge_router` scores rows whose item metadata carries the training feature text under `hc_judge_router_features`; other rows are logged as skipped.

### What's new in 0.3.x

- Signed and verified standalone bundles: Ed25519 signatures plus SHA-256 `manifest.json`. Bundles are directories, not pip-installable model wheels, and do not use pickle, joblib, or unsafe `torch.load`.
- Native deterministic precheck runs before the classifier. Loop run records and dashboard cards can show `caught`, `pass_to_hc`, and `combined` when recorded.
- Standalone `hc-runtime` / `hc-artifactd` packaging split, POSIX `tools/hc_gate.sh`, and slim offline-pubkey container target `artifactd`.
- Zero-dependency ONNX export (`hc export --format onnx|auto`) with live CPU and GPU parity against native `hc` on `parity_fixtures.jsonl`.
- Dashboard operation cards show `cycle_id`, `model_backend`, `operating_profile`, `target_perf_range`, precheck counts, and bundle runtime format, with not-reported fallbacks.
- Meta-classifier shadow logging is on by default at `.hc/shadow/meta_shadow.jsonl`; opt out with `HC_META_SHADOW_LOG=off`.

## Architecture and self-improvement loop

The diagram shows the full vision for `hybrid-classifier`. Nodes drawn solid green are live; nodes drawn dashed amber are planned.

```mermaid
flowchart TB
    subgraph LEGEND["legend"]
        direction LR
        L1["live"]:::live
        L2["planned"]:::planned
    end

    subgraph IN["1. inbound interfaces and triggers"]
        direction LR
        PY["python library<br/>ClassifierCatalog"]:::live
        CLI["CLI<br/>hc classify / predict"]:::live
        HTTP["local HTTP daemon<br/>hc serve: POST /classify"]:::live
        WH_IN["webhooks and queues<br/>HTTP / SQS / PubSub / EventBridge"]:::planned
        MCP["MCP server and Docker<br/>hc mcp, cpu and cuda images"]:::live
    end

    subgraph FEAT["2. encoders and domain signal adapters"]
        direction LR
        ENC["shared warm EncoderCache<br/>HashProjection | SentenceTransformer<br/>FineTunedEncoder: projection_finetune<br/>| contrastive | lora<br/>(content-hash cache + batching)"]:::live
        FA["FeatureAdapter / SignalProvider seam<br/>pluggable structured signals"]:::live
        DOM["domain signal packs<br/>RCO graph | mill events<br/>doc/PR structure"]:::live
    end

    subgraph RT["3. single-pass multi-profile runtime (ClassifierPool)"]
        direction LR
        subgraph REC["task and head recipes (.toml)"]
            R_CLS["classifier<br/>linear_logistic (L-BFGS) | prototype<br/>binary / multi-class / multi-label"]:::live
            R_EST["estimator<br/>ridge | ridge_ensemble<br/>continuous + ordinal buckets"]:::live
            R_TASKS["task recipes<br/>binary | multiclass | ranker / router<br/>anomaly / outlier | cascade / hierarchical"]:::live
            R_PAIR["pairwise similarity<br/>task = pairwise"]:::live
            R_SEARCH["parallel search engine: hc search<br/>monte_carlo | halving | grid | hyperband<br/>bayesian | evolutionary | bandit | local_search<br/>objectives incl. roc_auc | full_recall_precision<br/>--slice-by per-slice metrics"]:::live
            R_DASH["dashboard<br/>hc serve /dashboard"]:::live
        end
        PROF["multi-profile gate (1 pass)<br/>recall | balanced | precision<br/>explicit FP/FN tradeoff<br/>per-source thresholds<br/>+ grouped-OOF fallback"]:::live
    end

    subgraph OUT["4. resolution, Judge escalation and actions"]
        direction LR
        LOCAL["fast local result<br/>resolved_locally"]:::live
        DEDUP["gray-zone dedup<br/>1 Judge call across profiles"]:::live
        LEDGER["BudgetLedger (SQLite)<br/>cross-process reserve-then-settle<br/>budget hit -> unescalated:budget"]:::live
        JDG["outbound Judge adapters<br/>OpenAICompatible | CliStdio<br/>FileQueue | NoopJudge"]:::live
        WH_OUT["outbound webhooks and actions<br/>ActionGate | webhook | callback | log"]:::live
    end

    subgraph MULTI["5. multi-environment fleet and collation"]
        direction LR
        ENVS["simultaneous runners<br/>local GPU workstation | cloud VMs<br/>AWS / GCP / Azure runners"]:::planned
        BUND["env-stamped search trial bundles<br/>hc search --out-bundle<br/>trial metrics + ResourceMonitor snapshot<br/>(no raw text snippets)"]:::live
        COLL["hc collate<br/>merge env bundles, per-env counts,<br/>search leaderboard + complementarity"]:::live
        WAVE["hc wave-verify<br/>locked split + baseline SHA-256 check<br/>hc collate + atomic ledger.json update"]:::live
    end

    subgraph LOOP["6. five-stage self-improvement loop (hc loop run)"]
        direction LR
        DIST["domain distillers and miners<br/>EscalationLogMiner | HardNegativeMiner"]:::live
        CUR["1. curate<br/>grouped disjoint splits<br/>+ leak check"]:::live
        TRN["2. train<br/>L-BFGS | prototype<br/>ridge | ensemble"]:::live
        CAL["3. calibrate<br/>OOF BandCalibrator or<br/>estimator spread policy"]:::live
        EVL["4. held-out eval<br/>F1 / MAE / gray rate<br/>hc eval --slice-by per-slice metrics"]:::live
        ALLOC["StrategyAllocator (library primitive)<br/>explore | balanced | exploit<br/>exponential backoff + regime reset"]:::live
        PRM["5. promote / rollback<br/>held-out gate -> SHA-256<br/>manifest + atomic current"]:::live
    end

    PY & CLI & HTTP --> ENC
    WH_IN -.-> HTTP
    MCP --> CLI
    DOM --> FA
    ENC & FA --> R_CLS & R_EST & R_TASKS & R_PAIR & R_SEARCH
    R_CLS & R_EST & R_TASKS & R_PAIR & R_SEARCH --> PROF

    PROF -->|"confident"| LOCAL
    PROF -->|"gray zone"| DEDUP --> LEDGER --> JDG
    LOCAL & JDG --> WH_OUT

    JDG -->|"verdicts + labels"| CUR
    R_SEARCH -->|"--out-bundle"| BUND
    ENVS -.-> BUND
    BUND --> COLL --> WAVE
    DIST --> CUR

    CUR --> TRN --> CAL --> EVL --> PRM
    PRM -->|"atomic reload"| R_CLS & R_EST & R_TASKS & R_PAIR
    PRM -->|"loop audit files"| R_DASH

    classDef live fill:#e6f4ea,stroke:#1e8e3e,stroke-width:2px,color:#0d3b1e
    classDef planned fill:#fef7e0,stroke:#d97706,stroke-width:2px,stroke-dasharray:5 5,color:#78350f
```

## Recipes by classifier type

`hc` is designed to train and serve all of these task types through the same five-stage loop (curate -> train -> calibrate -> held-out eval -> promote or rollback). Some types gain more from hybrid LLM Judge escalation than others, so the table says where escalation pays off and where local-only (`judge.mode = "off"`) is better.

| recipe | task and head | example | status | hybrid LLM Judge fit |
| --- | --- | --- | --- | --- |
| binary / multi-class / multi-label classifier | `task = "classifier"`, `linear_logistic` / `prototype` | `examples/hybrid-classifier.toml` | live | strong hybrid fit: semantic boundary nuance pays off |
| continuous or bucketed estimator | `task = "estimator"`, `ridge` / `ridge_ensemble` + optional `[buckets]` | `examples/hybrid-estimator.toml` | live | selective hybrid fit: escalate wide uncertainty spread or out-of-range items |
| domain-signal enriched classifier | `FeatureAdapter` seam + text embeddings | `features.type` = `rco_graph`, `mill_event`, or `document_structure` | live | strong hybrid fit: cheap structured signals shrink the gray zone |
| binary classifier | `task = "binary"`, positive-label score with gray band | `labels = ["spam"]` (exactly one positive label) | live | strong hybrid fit: borderline positive scores benefit from LLM judgment |
| multiclass classifier | `task = "multiclass"`, softmax single winner, top-1 and margin gate | `labels = ["billing", "shipping", "account"]` (one class per row) | live | strong hybrid fit: close top-1 versus top-2 races benefit from LLM judgment |
| intent / routing / ranker | `task = "ranker"` (alias `router`), ranked candidates and margin gate | `labels = ["route.billing", "route.shipping", "route.account"]` (routing targets) | live | strong hybrid fit: ambiguous edge cases benefit from LLM judgment |
| hierarchical / cascade head | `task = "cascade"` (alias `hierarchical`), coarse-to-fine stages | `labels = ["sports/soccer", "sports/tennis", "tech/phones"]` (coarse/fine paths) | live | selective hybrid fit: escalate mainly at the top routing gate |
| anomaly / outlier detector | `task = "anomaly"` (aliases `outlier`, `novelty`), centroid anomaly score | train on normal rows (`labels = []`); flag rows far from the normal centroid | live | usually local-only: `judge.mode = "off"` or rare outlier review; pure statistical signals rarely gain from LLM latency |
| pairwise similarity | `task = "pairwise"` (aliases `similarity`, `pair`), one positive label | `left` and `right` fields, or `left || right` text | live | strong hybrid fit: borderline pair scores benefit from LLM judgment |
| parallel search engine | `hc search` (8 strategies: `monte_carlo`, `halving`, `grid`, `hyperband`, `bayesian`, `evolutionary`, `bandit`, `local_search`) and cross-env `hc collate` | `--out-bundle` trial telemetry, then `hc collate` | live | not a task recipe: ranks recipe trials |
| dashboard | `hc serve` live operations dashboard | `GET /dashboard`, `GET /api/dashboard/summary`, `GET /api/dashboard/runs`, `GET /api/dashboard/resources` | live (0.2.0) | read-only view of runs, presets, predictions, and resources |

## Key capabilities (Phase 1)

- **Multi-classifier runtime:** `ClassifierCatalog` manages isolated named classifiers with
  separate artifact stores, locks, and Judge budgets; `ClassifierPool` bounds concurrent execution
  fairly across classifiers.
- **Shared warm `EncoderCache`:** classifiers sharing an encoder reuse one loaded instance keyed
  by `(encoder_id, revision, device, dtype)`, cache embeddings by content hash, and batch
  requests safely across threads.
- **Single-pass multi-profile scoring:** evaluate `recall`, `balanced`, and `precision` profiles
  on the same item with one embedding and one head pass; if multiple profiles escalate the same
  item, only one Judge call is sent and its verdict is shared.
- **Explicit FP/FN tradeoff presets:**
  - `recall`: prefers false positives over false negatives (discovery / agent context).
  - `balanced`: weights false positives and false negatives equally (F1).
  - `precision`: prefers false negatives over false positives (triggers / wake filters).
- **Pluggable adapters:** deterministic `HashProjectionEncoder`, lazy-imported
  `SentenceTransformerEncoder`, `LinearLogisticHead`, `TemperatureCalibrator`,
  `BandCalibrator`, Judge adapters (`NoopJudge`, `FileQueueJudge`, `CliStdioJudge`,
  `OpenAICompatibleJudge`), and `SystemResourceMonitor`.

## Quick start

```bash
pip install -e ".[dev]"
hc validate-config --config examples/hybrid-classifier.toml
hc list --config examples/hybrid-classifier.toml
hc monitor
pytest -n 1
```

### output format: markdown or JSON

Agent-facing commands print compact markdown by default, which is the more
token-efficient form when an agent reads the whole output: `validate-config`,
`list`, `train`, `classify`, `predict`, `eval`, `monitor`, `loop run`,
`loop rollback`, `budget status`, `search`, `augment`, and `collate`.
Scripts that slice the output ask for JSON instead. JSON keeps the same keys
and schema as before and is printed on one compact line.

- `--format md` (alias `--format markdown`) or `--md`: compact markdown.
- `--format json` or `--json`: compact one-line JSON.
- The flags work before the command (`hc --json list ...`), after the
  subcommand (`hc list ... --json`), and between a group and its subcommand
  (`hc loop --json run ...`). Naming two different formats exits 2 with a JSON
  usage error.
- `hc serve` prints its ready line as compact JSON by default and accepts
  `--md`. `hc mcp` stays JSON-RPC 2.0 and takes no format flags; MCP tools
  always return JSON.
- Errors stay one JSON object on stderr in both formats.
- `hc collate --output FILE` writes the file in the selected format, so pass
  `--json` when the merged file must be JSON.

```bash
hc predict --config examples/hybrid-classifier.toml --classifier rco_concepts --text 'http api route'
hc predict --config examples/hybrid-classifier.toml --classifier rco_concepts --text 'http api route' --json
```

See `docs/ARCHITECTURE.md` and `docs/building-a-classifier.md` for the full design and roadmap,
and `docs/protocol/three-layer-loop.md` for the SPIN-verified 0.2.1 three-layer loop diagrams.


## Deterministic precheck stage

An optional precheck table runs exact, fail-closed rules on the original item **before** feature adaptation and ML scoring. Caught items skip the model and the Judge. Items that match nothing are scored by `hc` as usual (`precheck.decision = "pass_to_hc"`).

Supported tasks: `classifier` and `binary`. Unknown presets, rule kinds, labels, or invalid regexes fail at config load with the accepted values.

```toml
[classifiers.hc_ci_triage.precheck]
preset = "ci_triage"   # ci_triage | pr_gating | hygiene

[classifiers.hc_ci_triage.precheck.labels]
emitter_silent = "flaky_infra"
known_signature = "flaky_infra"

[[classifiers.hc_ci_triage.precheck.rules]]
id = "docs_marker"
kind = "regex"         # regex | metadata_truthy | metadata_equals | max_chars | min_nonempty_lines
pattern = "DOCS_ONLY"
label = "real_regression"
```

Built-in presets:

- `ci_triage`: `emitter_silent` (missing, tiny, or single-line logs) and `known_signature` (runner shutdown, lost communication, HTTP 502/503/504, no space left, TLS handshake timeout, rate limit, image pull backoff, node eviction, DNS temporary failure).
- `pr_gating`: `docs_only` -> `routine_change`, `lockfile_only` and `workflow_or_auth_touch` -> `needs_deep_review`. Uses stored path flags in metadata when present (`n_files`, `docs_only`, `lock_only`, `workflow_touch`, `auth_touch`); otherwise parses `diff --git` paths from the item text. `tests_only` is not treated as exact and passes to `hc`.
- `hygiene`: hard `secret`, `email`, and `private_path` rules.

Preset rules run first, then custom rules, in order. A label is applied only when the preset defines one or `precheck.labels` / the rule sets one that belongs to the classifier labels. `hc predict` and `hc classify` include a `precheck` object on each row when the stage is enabled. `hc eval` adds `precheck` counts (`caught`, `pass_to_hc`, `by_decision`) and `combined` exact-match rates for the precheck-plus-model decision and for the residual rows that reached the model. The loop held-out evaluation uses the same stage, so loop metrics match serving.

## Self-describing CLI and dashboard (0.2.0)

- **Self-describing `--help`:** every `hc` command and subcommand `--help` ends with
  copy-pasteable examples, the defaults of its optional flags, and the `.toml` versus CLI
  precedence that applies (for example `--threshold-low`/`--threshold-high` override the
  `.toml` band of the first `--profile`; `hc search --space` wins over a `[search]` table,
  which wins over built-in defaults). An agent can use `hc` without loading a skill.
- **Self-correcting errors:** usage, config, and input errors exit 2 with one JSON object on
  stderr. It keeps the original `error` text and adds `kind`, `command`, the exact
  `valid_options` (commands, flags, choices, configured classifiers or profiles), a concrete
  `example` fix command, and a `help` pointer, so one retry is enough.
- **Live operations dashboard (`hc serve`):** `GET /dashboard` serves a zero-dependency HTML
  page (inline CSS and JS, refreshed every 3 seconds). Read-only JSON endpoints:
  `GET /api/dashboard/summary` (classifiers with profile presets, bands, gray fallback and
  preferred error; prediction counts with gray-zone and escalation rates per profile since
  daemon start; active and recent runs; resource snapshot and bottleneck),
  `GET /api/dashboard/runs` (active and recent `hc train`, `hc loop run`, and `hc search`
  runs with metrics, best recipe, and the `ResourceMonitor` bottleneck), and
  `GET /api/dashboard/resources`. Runs are journaled under `<state_dir>/dashboard/`; loop
  runs from the existing `state/<classifier>/audit` files are listed too. The dashboard
  never changes classifier state. Classifier operation cards show `cycle_id`,
  `model_backend`, `operating_profile`, and `target_perf_range` from the operational
  stat block, plus recorded precheck counts (`caught`, `pass_to_hc`, `combined`) and
  standalone bundle format (`head_linear.json` or `model.onnx`, runtime, and target)
  when those fields are present; missing values render as not reported.

```bash
hc serve --config examples/hybrid-classifier.toml --port 8765
curl http://127.0.0.1:8765/api/dashboard/summary
# open http://127.0.0.1:8765/dashboard in a browser
```

## Docker images and MCP server (0.2.0)

### Docker images

The multi-stage `Dockerfile` has two targets. `.dockerignore` keeps caches, build
output, local `artifacts/` and `state/`, tests, and secret-like files (`.env`,
`*.pem`, `*.key`, credential and token files) out of the build context. Both images
run as an unprivileged user with `hc` as the entrypoint and `/work` as the working
directory.

```bash
# CPU image: any host or cloud CPU VM (AWS, GCP, Azure)
docker build --target cpu -t hc:cpu .

# CUDA image: NVIDIA GPU host or cloud GPU VM (needs the NVIDIA container toolkit)
docker build --target cuda -t hc:cuda .

# optional extras, for example sentence-transformers for GPU embedding
docker build --target cuda --build-arg HC_EXTRAS=sentence-transformers -t hc:cuda-st .

# run a command; mount a working directory that holds the config, data, artifacts, and state
docker run --rm -v "$PWD:/work" hc:cpu list --config examples/hybrid-classifier.toml
docker run --rm --gpus all -v "$PWD:/work" hc:cuda monitor

# serve the daemon and dashboard from a container
docker run --rm -p 8765:8765 -v "$PWD:/work" hc:cpu serve   --config examples/hybrid-classifier.toml --host 0.0.0.0 --port 8765

# MCP server over stdio
docker run --rm -i -v "$PWD:/work" hc:cpu mcp
```

Distributed runs: give each container a non-identifying environment label and write a
trial bundle, copy the bundles to one place, and merge them with `hc collate`. The
merged JSON includes `search_summary` with the cross-environment `leaderboard` and
`pareto_frontier` when the inputs hold search trials.

```bash
docker run --rm --gpus all -v "$PWD:/work" hc:cuda search   --config examples/hybrid-classifier.toml --classifier rco_concepts   --input examples/rco_concepts.labeled.jsonl --env-id cloud-gpu --host-class gcp   --out-bundle runs/cloud-gpu.json
docker run --rm -v "$PWD:/work" hc:cpu search   --config examples/hybrid-classifier.toml --classifier rco_concepts   --input examples/rco_concepts.labeled.jsonl --env-id cpu-vm --host-class aws   --out-bundle runs/cpu-vm.json
hc collate --input runs/cloud-gpu.json --input runs/cpu-vm.json --output runs/merged.json --json
```

### MCP server (`hc mcp`)

`hc mcp` runs a Model Context Protocol server: newline-delimited JSON-RPC 2.0 over
stdin and stdout, with no extra dependency (the optional `mcp` extra is not
required). It supports `initialize`, `notifications/initialized`, `ping`,
`tools/list`, and `tools/call`.

| Tool | Same as | Required arguments |
|---|---|---|
| `hc_classify` | `hc classify` | `config`, `classifier`, plus `text`, `input`, or `left` and `right` |
| `hc_search` | `hc search` | `config`, `classifier`, `input` |
| `hc_loop` | `hc loop run` | `config`, `classifier`, `input` |
| `hc_collate` | `hc collate` | `inputs` (list of paths) |
| `hc_status` | `hc monitor` and `hc list` | none (`config` optional) |

Each tool runs the matching CLI command in-process, so results are the JSON the CLI
prints. A failed call returns `isError: true` with the CLI JSON error and
`example_arguments`; an unknown tool returns JSON-RPC error `-32602` with
`valid_tools`.

```bash
printf '%s
' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'   '{"jsonrpc":"2.0","method":"notifications/initialized"}'   '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'   '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"hc_classify","arguments":{"config":"examples/hybrid-classifier.toml","classifier":"rco_concepts","text":"http api route"}}}'   | hc mcp
```

Example MCP client config:

```json
{"mcpServers": {"hc": {"command": "hc", "args": ["mcp"]}}}
```

## 0.2.1 additions

### three-way train / val / test split and probability calibration

`hc search` and `hc loop run` accept `--val FILE` or `--val-fraction F` (default
0.0). Either one carves a disjoint validation split from the train pool with a
group-aware stratified split, and the held-out split stays untouched as the final
test gate. With a validation split, `hc search` reports `split_mode`
`train_val_test`; otherwise it reports `train_heldout`.

`--calibration` (or `[classifiers.<name>.calibration] method`, default `none`)
chooses post-hoc probability calibration:

| method | what it fits |
| --- | --- |
| `none` | raw probabilities |
| `temperature` | one scalar temperature |
| `platt` | logistic sigmoid (slope and intercept) |
| `isotonic` | monotonic isotonic regression |

`[classifiers.<name>.calibration] bins` (default 10, at least 2) sets the bin
count for the expected calibration error. Calibration is fitted on `val` when a
validation split exists (`fit_split` = `val`). Without a validation split it is
fitted on group-aware out-of-fold train scores (`fit_split` = `train_oof`). It is
never fitted on the test split. Reports include `ece`, `brier_score`, and the
before-calibration values `ece_before` and `brier_before`. `hc loop run` reports
this under `prob_calibration`; `hc search` reports it per trial and, with a
validation split, under `test_evaluation` for the winning recipe.

```toml
[classifiers.rco_concepts.calibration]
method = "temperature"
bins = 10
```

```bash
hc search --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --input examples/rco_concepts.labeled.jsonl --val-fraction 0.2 \
  --calibration temperature --top-misses 5 --out-bundle trials.json
hc loop run --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --input examples/rco_concepts.labeled.jsonl --val-fraction 0.2 \
  --calibration isotonic --top-misses 5
```

### error complementarity and top-miss dumps

Each completed search trial records an `error_signature` (missed item ids and
per-label misses) for the split it was ranked on. `hc collate` compares trials
that share the same `split_hash` and adds `search_summary.complementarity`:
pairwise `top_pairs` (best single accuracy, oracle combined accuracy,
complementary gain, disagreement, rescued counts, and diversity such as
`different_encoder`, `different_head`, or `different_encoder_and_head`),
`per_class_winners`, `per_class_routing`, and a `recommendation` (for example
`single_model_sufficient`). Pairs whose oracle combination beats the best single
recipe point to a hybrid ensemble or a per-class router.

`--top-misses K` on `hc search` and `hc loop run` dumps the K worst false
positives and false negatives of the winning recipe on the test split, with item
id, label, true and predicted labels, score, threshold, and margin. The local
`hc search` and `hc loop run` output includes text snippets unless
`features.include_text = false`; bundles written by `hc search --out-bundle` and
the merged `hc collate` output always strip snippets (`include_text` = false).
`hc collate` renders the leaderboard, error complementarity, and top misses as markdown by default; pass `--json` for the merged JSON.

```bash
hc collate --input workstation.json --input cloud.json --output merged.json --json
hc collate --input workstation.json --input cloud.json --format markdown
```

### encoder fine-tuning

Set `[classifiers.<name>.encoder] type` to `finetuned` plus `strategy`, or set
`type` directly to a strategy name:

| strategy | what it trains | dependencies |
| --- | --- | --- |
| `projection_finetune` | pure-python supervised projection on top of a base encoder (`base_encoder`, default `hash_projection`), contrastive cosine-margin objective | none |
| `contrastive` | contrastive (SetFit-style) fine-tuning of a sentence-transformer or code encoder | extra `finetune` |
| `lora` | parameter-efficient LoRA fine-tuning (`lora_r` 8, `lora_alpha` 16, `lora_dropout` 0.05, `lora_target_modules` query and value) | extra `lora` |

Other encoder keys: `model_name`, `input_dims` (256), `dims` (128), `epochs`
(15), `learning_rate` (0.05), `l2` (0.001), `margin` (0.25),
`pairs_per_example` (4), `batch_size` (16), `seed` (0), and `checkpoint_dir`.
`hc train`, `hc loop run`, and `hc search` build the fine-tuned encoder from the
config; `hc search` recipe spaces can also vary `finetune_epochs`,
`finetune_lr`, and `finetune_l2`. Code-oriented base models listed in
`RECOMMENDED_CODE_ENCODERS` include `jinaai/jina-embeddings-v2-base-code` and
`microsoft/codebert-base`.

```toml
[classifiers.rco_concepts.encoder]
type = "finetuned"
strategy = "projection_finetune"
base_encoder = "hash_projection"
epochs = 15
```

### standalone bundle export (`hc export`, `hc bundle`)

`hc export` writes a trained artifact version as a standalone bundle (`manifest.json`,
`head_linear.json` or `model.onnx`, `calibration.json`, `parity_fixtures.jsonl`), optionally
signed with ed25519 (`pip install 'hybrid-classifier[signing]'`). `hc export` accepts
`--feature-schema`, `--text-preprocess`, `--min-runner-version`, `--cycle-id`,
`--model-backend`, and `--target-perf-range`, and records `cycle_id`, `model_backend`,
`operating_profile`, and `target_perf_range` in `manifest.json` `stat_block` (and in
artifact manifests, operational stat blocks, and shadow JSONL records). Three runtime x format
combos are supported (`--target cpu --format linear` for zero-dep CPU `blas_linear`,
`--target cpu --format onnx` for portable CPU auto-exported `model.onnx` + `onnxruntime-cpu`,
and `--target gpu|both --format onnx` for GPU batch `model.onnx` + `onnxruntime-gpu`);
unsupported combos fail closed. For zero-training deployments, see the standalone `hc-runtime` / `hc-artifactd` package (`runtime_pkg/`), portable `tools/hc_gate.sh`, and slim offline-pubkey container (`Dockerfile --target artifactd`) in [docs/standalone-runtime-packaging.md](docs/standalone-runtime-packaging.md). `hc bundle verify`, `hc bundle parity`, and `hc bundle score` verify the
signed manifest against pinned public keys before loading anything, then check parity or score
feature rows on a runtime chosen by consumer policy (`--require-provider cpu` by default).
Each takes the bundle as `<bundle>` or `--bundle <dir>`. Without `--runtime`, an `onnx_classifier`
bundle runs on `onnxruntime` and fails with the reason (missing `onnxruntime`, missing `model.onnx`)
instead of falling back to `blas_linear`; pass `--runtime blas_linear` to check its linear head.
`hc bundle score` and `hc bundle gate` return `gray` when an all-zero feature vector (empty text and
zero signals) would otherwise be accepted from the head bias alone.
Score output is formatted as `json`, `md`, or `jsonl` and exits 0 for accept, 1 for reject,
and 2 for gray. See [docs/standalone-bundles.md](docs/standalone-bundles.md).

### optional ONNX Runtime encoder (`hc export-onnx`)

Install the optional extra with `pip install 'hybrid-classifier[onnx]'`
(`onnxruntime`, `tokenizers`, `numpy`; the core package stays dependency-free).
Export a locally cached encoder once, then point the encoder config at the
output directory:

```bash
hc export-onnx --model BAAI/bge-small-en-v1.5 --output models/bge-small-onnx
hc export-onnx --model BAAI/bge-small-en-v1.5 --output models/bge-small-onnx --quantize int8
```

```toml
[classifiers.mill_topics.encoder]
type = "onnx_sentence"
encoder_id = "bge-small-en-v1.5"
model_path = "models/bge-small-onnx"
quantization = "fp32"
```

`hc export-onnx` writes `model.onnx` (fp32), `tokenizer.json`, and
`pooling_config.json`, and adds `model.int8.onnx` with `--quantize int8`. It
exports with `attn_implementation="eager"` and reads local files only unless
`--allow-download` is given. `type = "sentence_transformer"` with
`backend = "onnx"` selects the same backend. Other keys: `onnx_path`,
`pooling` (`auto`, `cls`, or `mean`), and `intra_op_num_threads`.
`OnnxSentenceEncoder` uses the same pooling and L2 normalization as
`SentenceTransformerEncoder` and never imports torch.

Tradeoff: ONNX Runtime cuts cold one-shot CLI inference about 4-15x, so use it
for cold one-shot calls such as `hc predict`. Keep PyTorch or GPU for a warm
`hc serve` and bulk batches, where torch is as fast or faster and uses less
memory. fp32 is the default and matched PyTorch decisions exactly in the
benchmark; int8 is opt-in because it is about 4x smaller on disk but changed
about 1-8% of decisions.

### hard-negative generation (`hc augment`)

`hc augment` generates targeted `hard_negative`, `paraphrase`, and `boundary`
examples for weak classes (`--weak-class`, repeatable) or confusion pairs
(`--confusion-pair TARGET:CONFUSED_WITH`, repeatable). `--gray-zone` seeds from
escalation rows and `--train` supplies seed examples and dedup. `--dry-run`
generates deterministic offline examples; without it, generation calls the
classifier's `[judge]` endpoint and model. Every generated row is tagged
`source=synthetic_hard_negative`, `verified=false`, and
`split_policy=train_only`. When `--eval` is given, `hc augment` checks that file
is synthetic-free and drops generated rows that duplicate eval ids or content.
Review synthetic rows before adding them to train.

```bash
hc augment --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --confusion-pair layer.ui:layer.api --train examples/rco_concepts.labeled.jsonl \
  --kind hard_negative --kind boundary --count 3 --output synthetic.train.jsonl --dry-run
```

### three-layer concurrent loop

0.2.1 adds library primitives for running many classifiers concurrently:

- **per-classifier tracks:** track A serves `v_live` and scores `v_shadow`,
  track B publishes immutable `dataset_v(N+1)` snapshots, and track C searches,
  trains, calibrates, diagnoses, and gates. `AtomicPointerStore` swaps
  `v_candidate` -> `v_shadow` -> `v_live` with compare-and-swap on
  `pointer_generation`, rejects stale bundles, and supports `rollback_live`.
- **cycle derivatives and gate:** first and second derivatives, gain per
  compute-hour, and train-eval gap feed a gate that returns `promote_shadow`,
  `promote_live`, `needs_more_data`, `paused_for_debug`, or `continue`.
  `paused_for_debug` stops track C only.
- **explore-vs-exploit allocator:** `StrategyAllocator` chooses `exploit`,
  `balanced`, or `explore` from the gap to target and the resource tier, backs
  off losing strategies exponentially (1 -> 2 -> 4 -> 8, capped) instead of
  dropping them, and resets backoffs when the data or feature regime changes.
- **outer scheduler and governor:** `MultiClassifierScheduler` ranks classifiers
  by fresh data, gain per hour, gap to target, and aging, with a starvation
  guard. `ResourceGovernor` applies per-host CPU, RAM, VRAM, and disk
  backpressure and multi-host exclusive leases.
- **SPIN-verified protocol gate:** protocol C (`docs/protocol/hc_loop.pml`) is
  checked by `verify/spin/run.sh` in the CI job `protocol_conformance`, together
  with `tests/loop/test_loop_3layer_concurrency.py`.

See [docs/protocol/three-layer-loop.md](docs/protocol/three-layer-loop.md) for
the SPIN-verified architecture and state diagrams, and
[docs/building-a-classifier.md](docs/building-a-classifier.md) for the
step-by-step guide.

## Phase 1b additions

- **Optional local HTTP daemon (`hc serve`):** a stdlib-only (`http.server.ThreadingHTTPServer`)
  daemon bound to `127.0.0.1:8765` by default. It keeps classifiers marked `preload = true` warm
  so repeated CLI and agent calls share one loaded model set. Endpoints: `GET /health`,
  `GET /metrics` (resource snapshot plus request counters), `GET /models` (warm pool status),
  and `POST /classify` (single `text` or batch `items`, `classifier_id`, and one `profile` or
  several concurrent `profiles`). `hybrid_classifier.daemon.DaemonClient` is the client adapter.
  The Python library and `hc` CLI stay primary; the daemon is optional.
- **`hc classify --daemon-url URL`:** `classify` is an alias of `predict`. With `--daemon-url`
  it sends the request to a warm daemon; without it, it runs in-process. Output is identical.
- **Five-stage self-improvement loop (`hc loop run`):** curate (strictly disjoint train and
  held-out splits, grouped, leak-checked), train (pluggable `Trainer` strategy:
  `linear_logistic` default or `prototype`), calibrate (`recall`, `balanced`, `precision` bands
  tuned on train scores only, with FP/FN tradeoff metadata), held-out evaluate (precision,
  recall, F1, per-class metrics, gray-zone rate per profile), and promote/rollback (held-out
  gate; rejected candidates never become current; `hc loop rollback` returns to the previously
  promoted version). Every stage records a `ResourceMonitor` snapshot and elapsed time.
- **CI:** `.github/workflows/ci.yml` calls the shared `si4ai/.github` core workflow to run
  pytest on Python 3.10 (and 3.11 and 3.13 for dependency changes and releases), package
  checks, and ASCII and basic hygiene checks, plus the local SPIN protocol checks. The
  `ci_gate` job is green only when every planned job succeeded. Pull request text is checked
  by the separate `.github/workflows/pr_text.yml`, and daily off-peak OS checks run in
  `.github/workflows/pytest-os.yml`.

```bash
hc serve --config examples/hybrid-classifier.toml --host 127.0.0.1 --port 8765
hc classify --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --profile recall --profile precision --text "http api route" --daemon-url http://127.0.0.1:8765
hc loop run --config examples/hybrid-classifier.toml --classifier rco_concepts --input labeled.jsonl
hc loop rollback --config examples/hybrid-classifier.toml --classifier rco_concepts
```

### Bundled labeled example dataset

`examples/rco_concepts.labeled.jsonl` holds 108 labeled rows (36 each for `layer.api`,
`layer.ui`, and `parse.codegen`) in 12 `group` values, one per example repository, so the
loop's group split keeps every group on one side. Each line is a JSON object with `id`,
`text`, `labels`, and `group`. Run the loop on it straight from a source checkout:

```bash
hc loop run --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --input examples/rco_concepts.labeled.jsonl
hc loop run --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --input examples/rco_concepts.labeled.jsonl --trainer prototype
hc loop rollback --config examples/hybrid-classifier.toml --classifier rco_concepts
```

`hc loop rollback` restores the previously promoted version, so it needs at least two
promoted versions. In the recipe above the first run promotes `v0001` and the prototype
run rejects `v0002`, so only one version has been promoted and `hc loop rollback` exits
with code 2 (`Cannot rollback: no previously promoted version`) and leaves `current`
unchanged. After a second promotion, the same command rolls `current` back to the
earlier promoted version.

`hc loop rollback --to-version vNNNN` accepts only a version that was promoted; a
gate-rejected candidate is refused with exit code 2 and `current` stays unchanged.

Docker and MCP are added in 0.2.0 (see "Docker images and MCP server (0.2.0)").


## 0.1.5 additions

- **Pairwise similarity (`task = "pairwise"`, aliases `similarity`, `pair`):** scores whether
  two texts match. Declare exactly one positive label. A pair is `left` and `right` fields
  in JSONL, `left || right` text, or CLI `--left` and `--right`. `--left` and
  `--right` on a non-pairwise classifier exit 2. The same five-stage loop
  trains, calibrates, evaluates, and promotes it. All 8 task recipes are live.
- **Domain miners:** `EscalationLogMiner` (`type = "escalation_log"`) reads judge-verified
  escalation logs, and `HardNegativeMiner` (`type = "hard_negative"`) reads scored rows for
  confident errors and near-boundary items. Configured `[[classifiers.<name>.miners]]`
  entries, and CLI `--miner-log`, feed stage 1 curation. Mined rows whose `group` is already
  in the held-out split are skipped, so the leak check still holds. Unknown miner
  types fail `hc validate-config`, and a configured miner with a missing, empty,
  or whitespace-only path fails `hc validate-config` (and `hc loop run`) with
  exit 2 and a JSON error. A relative configured miner path resolves against the config file
  directory. `--miner-log` also feeds estimator loops, where mined rows are kept
  when they carry the numeric target.
- **Parallel search (`hc search`) and cross-env `hc collate`:** one of 8 strategies
  (`monte_carlo`, `halving`, `grid`, `hyperband`, `bayesian`, `evolutionary`, `bandit`,
  `local_search`; see `hc search --help` for a one-line guide to each)
  runs recipe trials in parallel (worker count capped by `runtime.max_workers`), reports
  bootstrap confidence intervals, a pareto frontier, and a challenger-versus-incumbent
  decision. `--out-bundle` writes an env-stamped trial bundle; `hc collate` merges bundles
  from several environments into one `search_summary`. A bundle passed twice, or a
  copy of the same bundle (same `env_id` and `run_id`) under another path, is counted
  once; surrounding whitespace in `run_id` is ignored, so `" run-1 "` matches
  `"run-1"`. A bundle whose envelope `run_id` is missing, null, empty, or
  whitespace-only is runless and is matched by a fingerprint of its canonical
  content (with that runless `run_id` left out), so copies of the same runless
  bundle count once whichever way the missing `run_id` was written. Because the
  match is by content, two separately written runless bundles with identical
  content are indistinguishable from copies and also count once; give each
  distinct run a `run_id` when identical results from separate runs must be
  counted separately.
  `hc search` supports the label-set tasks; `estimator` and `anomaly` are
  rejected with exit 2, and a search whose trials all fail exits 2.
- **Domain signal packs:** set `[classifiers.<name>.features] type` to `rco_graph`,
  `mill_event`, or `document_structure`. Each pack is a `FeatureAdapter` over ordinary
  metadata and text, with no dependency on an external tool.
- **Outbound actions:** `ActionGate` is precision-biased by default (`min_confidence` 0.80,
  unresolved gray-zone items do not fire unless `allow_gray = true`). A false action spends
  a side effect; a missed action leaves a confident item unsent. `WebhookActionAdapter`,
  `CallbackActionAdapter`, and `LogActionAdapter` deliver a gated event. This is library
  API, not an inbound queue trigger. Inbound webhooks and queues, the MCP server and
  Docker and simultaneous cloud runners are added in 0.2.0 (see "Docker images and MCP server (0.2.0)").

```bash
# pairwise: train on JSONL rows with left, right, labels, and group
hc train --config pairwise.toml --classifier dup_check --input pairs.jsonl
hc classify --config pairwise.toml --classifier dup_check \
  --left "auth token expired during login" \
  --right "login failed because auth token expired" --no-judge
hc loop run --config pairwise.toml --classifier dup_check --input pairs.jsonl

# miners: configured [[classifiers.triage.miners]], or an escalation log on the CLI
hc loop run --config miners.toml --classifier triage --input train.jsonl \
  --heldout heldout.jsonl --miner-log escalations.jsonl

# parallel search, then collate env-stamped trial bundles
hc search --config examples/hybrid-classifier.toml --classifier rco_concepts \
  --input examples/rco_concepts.labeled.jsonl --strategy monte_carlo \
  --trials 4 --workers 2 --env-id env-workstation --out-bundle workstation.json
hc collate --input workstation.json --input cloud.json --output collated_search.json --json
```

```toml
# pairwise recipe
[classifiers.dup_check]
task = "pairwise"
labels = ["similar"]

# domain miner feeding stage 1
[[classifiers.triage.miners]]
type = "escalation_log"
path = "escalations.jsonl"
require_verdict = true

# reference signal pack
[classifiers.pack_clf.features]
type = "rco_graph"
```

```python
from hybrid_classifier.actions import ActionGate, WebhookActionAdapter

gate = ActionGate()  # precision-biased: min_confidence 0.80, allow_gray False
adapter = WebhookActionAdapter(url="https://example.invalid/hooks/alerts")
receipt = gate.dispatch(prediction, adapter, profile="precision")
# receipt.dispatched is False when the gate skips the prediction
```


## estimator mode (0.1.2)

A named entry can set `task = "estimator"` (alias `mode = "estimator"`) to estimate a
continuous target instead of assigning labels. See `examples/hybrid-estimator.toml`.

- **Strategy:** `ridge` (single pure-python ridge regression) or `ridge_ensemble`
  (bootstrap ridge ensemble, default). No new dependencies.
- **Uncertainty gray zone:** each profile flags an item gray when the predictive spread
  (ensemble disagreement plus training residual spread) divided by the training target
  std exceeds the profile `max_relative_width`, or when the estimate falls outside the
  training target range. Gray items are escalated to the configured judge when
  `judge.mode` is not `off`; a verdict whose `notes` carry `estimate=<number>` replaces
  the local value.
- **Escalation tradeoff:** a false escalation spends a judge call on a reliable local
  estimate; a missed escalation returns an unreliable estimate without review. Presets:
  `recall` (`max_relative_width` 0.25, escalates more, prefers false escalations),
  `balanced` (0.40), `precision` (0.70, escalates less, prefers missed escalations).
  Override `max_relative_width` or `interval_z` per profile in TOML.
- **Optional ordinal buckets:** `[classifiers.<name>.buckets]` maps the estimate to a
  bucket label.
- **Artifacts:** `head.json` holds the estimator and `profiles.json` the escalation
  policy, both covered by the manifest SHA-256 file hashes.
- **CLI:** `hc train`, `hc predict` (alias `hc classify`, also via `--daemon-url`),
  `hc eval` (mae, rmse, r2, local mae, escalation rate, interval coverage, bucket
  accuracy), and `hc loop run` / `hc loop rollback` (held-out mae gate) dispatch on the
  configured task. `hc serve` serves estimators through `POST /classify`.
- **Library:** `ClassifierCatalog.train_estimator`, `predict`, and
  `evaluate_estimator`.

## standalone bundles, CLI gates, and hc-artifactd

Export a trained artifact version as a signed standalone bundle (`hc export`) and run it
without the training stack via CLI gates or the stdlib local daemon. See
[docs/standalone-bundles.md](docs/standalone-bundles.md) for the full contract.

```bash
# script / CI gate with non-colliding exit codes (0 accept, 1 reject, 2 gray, 3 verify error, 4 runtime error)
hc bundle gate --bundle dist/rco-bundle --keyring trust-keys.json --input rows.jsonl --profile precision --format json

# local loopback HTTP daemon with atomic reload/rollback and optional HMAC webhooks
hc-artifactd --bundle dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766
# equivalent subcommand:
hc bundle serve dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766
```

- **Exit codes (`hc bundle score` and `hc bundle gate`):** `0` accept, `1` reject (or gray
  with `--fail-on-gray`), `2` gray (or `--gray-exit-code`), `3` bundle verification /
  signature / trust / schema error, `4` runtime / input / CLI usage error.
- **`hc-artifactd`:** stdlib `ThreadingHTTPServer` bound strictly to `127.0.0.1` by default
  (`--allow-non-local` required otherwise). Serves `GET /health`, `GET /info`, `POST /score`
  (single or batch, `--max-body-bytes` default `1048576`, `?format=json|md|jsonl`), and
  `POST /reload` (optional `--reload-token`, atomic verified swap with rollback on failure).
  Optional `--webhook-url` dispatches non-blocking HMAC-SHA256 signed events over a bounded
  queue with raw input redacted by default.

## Classifiers

`hybrid-classifier` provides the training, calibration, signed bundle export, and inference runtime used across the si4ai ecosystem:

| repo | classifier | mode | where it runs |
|---|---|---|---|
| `repo-context-optimizer` | `rco_concepts` | shadow / live bundle | local CLI & context selection |
| `the-mill` | `mill_topics` | shadow | cloud-office event routing |
| `agent-efficiency-dashboard` | `aed_proxy_vs_outcome`, `aed_task_complexity` | shadow | efficiency evaluation pipeline |
| `hybrid-classifier` | `telemetry_triage` (additive shadow hook) | shadow (`shadow_only=true`, fail-open) | `hc telemetry eval` alongside 100% deterministic hard alerts |

### Deterministic telemetry evaluation and OS service wrappers

- `hc telemetry eval --input telemetry.jsonl --baseline-routing 0.7,0.2,0.1` evaluates scored-request JSONL with 100% deterministic hard alerts (`routing_drift`, `error_spike`, `latency_spike`, `schema_mismatch`, `corrupt_input`, `empty_input`). Optional `--shadow-bundle` runs an additive fail-open shadow classifier that never overrides deterministic alerts.
- `hc bundle service-template --platform systemd|launchd|windows --bundle PATH --keyring PATH` generates least-privilege OS service definitions for `hc-artifactd` with loopback binding and no embedded plaintext secrets.
- See [docs/telemetry-and-services.md](docs/telemetry-and-services.md) for schema, thresholds, and installation details.
