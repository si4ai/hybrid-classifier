# hybrid-classifier Architecture (design draft for sign-off)

Status: design draft, kept as the agreed target design. Phase 1 (core engine, catalog, shared
encoder cache, profiles, Judges, monitor, CLI) and Phase 1b (optional HTTP daemon, five-stage
self-improvement loop, CI) are implemented; see section 15 for what Phase 1b implemented and
where it differs from the target layout below.

License: Apache-2.0. Visibility: public. Repository: `si4ai/hybrid-classifier`.
Distribution name (PyPI): `hybrid-classifier`. Import package: `hybrid_classifier`. CLI: `hc`.

## 1. Vision and positioning

`hybrid-classifier` is a general-purpose, open-source pre-LLM classifier. It runs a fast local
model for high-confidence cases and escalates only uncertain ("gray-zone") items to an outbound
LLM Judge. The local path keeps latency and token cost low; the Judge handles the hard cases and
produces labels that feed an automated self-improvement loop.

One installation hosts many named classifiers at once, and each classifier can run under several
operating types (precision, recall, balanced) at the same time (section 3).

| Consumer | Task | Bias | Why |
|---|---|---|---|
| `repo-context-optimizer` (RCO) | Code concept discovery for agent context | Recall | A missed concept (false negative) hides a relevant file; an extra concept (false positive) only adds a candidate the agent can discard. |
| `the-mill` | Wake/event filtering before an agent is woken | Precision | A false wake (false positive) burns tokens and time; a missed wake is usually caught by the next event or a scheduled check. |
| External domains | Any pre-LLM filter, triage, or routing task | Configurable | The user picks a preset and states which error is cheaper. |

Design goals:

- Local-first: the default path needs no network and no LLM.
- Many classifiers: one process creates, loads, trains, and serves multiple named classifiers
  concurrently (for example `rco_concepts`, `mill_wake`, and custom user classifiers).
- Concurrent operating types: `recall`, `balanced`, `precision`, and custom profiles run side by
  side, both across classifiers and as several profiles on the same classifier in one scoring pass.
- Pluggable: encoders, heads, threshold policies, Judges, and miners are swappable behind
  explicit interfaces.
- Self-improving: mined and Judge-labelled data retrain the head, gated by a strictly disjoint
  held-out evaluation before any promotion; loops for different classifiers run concurrently.
- Observable: per-stage, per-classifier resource monitoring shows which resource is the real
  bottleneck.

Non-goals for 0.1.0: fine-tuning encoder weights, hosted multi-tenant service, and a UI.

## 2. Runtime flow

```
  request: (classifier = "rco_concepts", profiles = ["recall", "balanced"], docs)
                         |
                         v
                +-------------------+
                | ClassifierCatalog |  resolve named classifier -> ClassifierRuntime
                +-------------------+
                         |
                         v
                +-------------------+
   Document --> | FeaturePipeline   |  encoders via shared EncoderCache -> FeatureVector
                +-------------------+
                         |
                         v
                +-------------------+
                | HeadStrategy      |  per-class scores (computed once)
                +-------------------+
                         |
          +--------------+---------------+
          |                              |
          v                              v
  +----------------+             +----------------+
  | profile recall |             | profile        |   ProfileSet: every requested profile
  | ThresholdPolicy|             | balanced ...   |   reads the SAME scores; no re-embedding
  +----------------+             +----------------+
          |                              |
   accept / reject / gray         accept / reject / gray
          |                              |
          +---- gray zone ---------------+----> JudgeAdapter (per-classifier budget)
          |                              |      sync or async escalation
          v                              v
   Prediction(profile=recall)     Prediction(profile=balanced)
                                         |
                                         +--> escalation record (classifier, profile)
                                              -> that classifier's loop mine queue
```

The `ClassifierCatalog` routes each request to the named classifier's `HybridRouter`. The router
scores the document once and applies every requested profile. Escalation records are the raw
material for that classifier's loop.

## 3. Multiple classifiers and concurrent operating types

### 3.1 Named classifiers

A classifier is a named unit with its own labels, feature recipe, head, profiles, Judge, miner,
splits, and artifacts. Examples: `rco_concepts` (recall-biased), `mill_wake` (precision-biased),
and any user-defined classifier. Classifiers are declared in config (`[classifiers.<name>]`) or
created at runtime through the Python API, CLI, HTTP, or MCP.

`ClassifierCatalog` (`core/catalog.py`) owns the set of classifiers in a process:

- `create`, `load`, `get`, `list`, `unload`, `reload` by name.
- Loads each classifier lazily on first use, or eagerly at startup when `preload = true`.
- Shares one `EncoderCache` across all classifiers.
- Serves concurrent requests from threads or async tasks; each `ClassifierRuntime` is safe for
  concurrent reads, and artifact swaps replace an immutable snapshot rather than mutating one.

`ClassifierPool` (`core/pool.py`) bounds concurrency: a worker limit for CPU/GPU scoring, a queue
for pending batches, and fair scheduling so one busy classifier does not starve the others.
Embedding requests for the same encoder are batched across classifiers (section 3.3).

### 3.2 Concurrent operating types

Two forms are supported, and they compose:

| Form | Example | How |
|---|---|---|
| (a) Different classifiers, different types, side by side | recall-biased `rco_concepts` and precision-biased `mill_wake` in one daemon | Each classifier names its own `default_profile`; requests name the classifier. |
| (b) Several profiles on the same classifier | `rco_concepts` answered under `recall`, `balanced`, and `precision` at once | The head scores once; `ProfileSet` applies each profile's bands to the same scores. |

A profile is a named threshold and gray-zone setting: one of the built-in presets (`recall`,
`balanced`, `precision`) or a custom profile that starts from a preset and overrides the
objective, floor, bands, or fallback. Profiles change only the decision step, so evaluating N
profiles costs one embedding and one head pass plus N cheap band comparisons.

Judge escalation with several profiles: each profile can place an item in its own gray zone. The
router sends at most one Judge request per (classifier, document, class) and reuses the verdict
for every profile that escalated that item, so multi-profile requests do not multiply Judge cost.

### 3.3 Shared warm `EncoderCache`

`core/encoders/encoder_cache.py` (replacing a per-classifier model cache) holds:

- Loaded encoder models keyed by `(encoder id, revision, device, dtype)`. Classifiers that use the
  same frozen encoder share one instance in RAM/VRAM. Reference counting unloads a model when no
  loaded classifier uses it.
- Computed embeddings keyed by `(encoder id, revision, content_sha)`, so a document embedded for
  one classifier is reused by another that shares the encoder.
- A thread-safe and async-safe batching queue per encoder: concurrent requests from different
  classifiers are merged into batches up to `max_batch_size` or `max_wait_ms`, and identical
  in-flight texts are de-duplicated so each is embedded once.

Training-time feature fitters that are not frozen (TF-IDF vocabularies, prototype sets, graph
neighbour statistics) are per classifier, because they depend on that classifier's labels and
training data.

### 3.4 Isolated per-classifier state

| State | Scope | Location |
|---|---|---|
| Artifacts | Per classifier | `artifacts/<classifier_name>/vNNN/` with atomic `current` pointer |
| Profiles and tuned bands | Per classifier, stored with the artifact version | `artifacts/<classifier_name>/vNNN/profiles.json` |
| Miner | Per classifier | configured `MinerAdapter` and source |
| Judge and budget | Per classifier (adapter instances may be shared, budgets are not) | `judges/budget.py`, keyed by classifier |
| Escalation log | Per classifier | `state/<classifier_name>/escalations.jsonl` |
| Train and held-out splits | Per classifier | `state/<classifier_name>/splits.json` |
| Loop lock | Per classifier | `state/<classifier_name>/loop.lock` |
| Loop audit log | Per classifier | `state/<classifier_name>/audit.jsonl` |
| Human review queue | Per classifier | `state/<classifier_name>/review/` |
| Encoder models and embeddings | Shared | `EncoderCache` |

The per-classifier loop lock lets self-improvement loops for different classifiers run at the
same time, while at most one loop runs per classifier. Promotion in one classifier swaps only
that classifier's `current` pointer.

## 4. Repository and package layout

Honest, literal filenames. No `utils`, `helpers`, `common`, or `manager` modules.

```
hybrid-classifier/
|-- LICENSE                          Apache-2.0
|-- README.md
|-- pyproject.toml
|-- hybrid-classifier.toml           default config shipped with the package
|-- docs/
|   |-- ARCHITECTURE.md              this document
|   |-- CONFIGURATION.md             .toml schema, classifiers, profiles, precision/recall tradeoffs
|   `-- LOOP.md                      self-improvement loop and promotion gate
|-- src/hybrid_classifier/
|   |-- __init__.py                  public API re-exports (ClassifierCatalog, Classifier, load_config)
|   |-- config/
|   |   |-- __init__.py              load_config(): defaults < file < env < CLI
|   |   |-- schema.py                typed config dataclasses and validation (classifiers, profiles)
|   |   |-- loader.py                TOML reading, override merge, precedence
|   |   |-- presets.py               recall / balanced / precision preset definitions
|   |   `-- defaults/
|   |       `-- hybrid-classifier.toml
|   |-- core/
|   |   |-- __init__.py
|   |   |-- types.py                 Document, FeatureVector, Prediction, ProfilePrediction, GrayZoneBand, EvalMetrics
|   |   |-- registry.py              name -> factory registries for encoders, heads, judges, miners
|   |   |-- catalog.py               ClassifierCatalog: named classifiers, lazy load, reload
|   |   |-- classifier_runtime.py    ClassifierRuntime: one classifier's pipeline, head, profiles, router, state
|   |   |-- pool.py                  ClassifierPool: bounded concurrency and fair scheduling
|   |   |-- pipeline.py              FeaturePipeline: runs configured encoders, concatenates blocks
|   |   |-- router.py                HybridRouter: local fast path + Judge escalation, per profile
|   |   |-- artifacts.py             per-classifier versioned artifacts, manifest, atomic promote/rollback
|   |   |-- locks.py                 per-classifier loop lock
|   |   |-- encoders/
|   |   |   |-- __init__.py          EncoderStrategy protocol + registry
|   |   |   |-- protocol.py          EncoderStrategy
|   |   |   |-- code_rank_embed.py   CodeRankEmbed (default)
|   |   |   |-- qodo_embed.py        Qodo-Embed-1-1.5B (optional extra)
|   |   |   |-- tfidf.py             TF-IDF blocks (fitted on train rows only, per classifier)
|   |   |   |-- structural.py        graph/structural features (neighbour means, shape counts)
|   |   |   |-- prototypes.py        concept prototype similarities (plain / sig, cosine)
|   |   |   `-- encoder_cache.py     shared EncoderCache: warm models, embedding cache, safe batching
|   |   |-- heads/
|   |   |   |-- __init__.py          HeadStrategy protocol + registry
|   |   |   |-- protocol.py          HeadStrategy
|   |   |   |-- logistic.py          one-vs-rest logistic regression (lr, default)
|   |   |   |-- mlp.py               one-hidden-layer MLP (mlp)
|   |   |   `-- lightgbm_head.py     LightGBM (lgbm) with dimension guard / projection
|   |   `-- thresholds/
|   |       |-- __init__.py          ThresholdPolicy protocol + registry
|   |       |-- protocol.py          ThresholdPolicy
|   |       |-- band.py              GrayZoneBand application (accept / gray / reject)
|   |       |-- profiles.py          ProfileSet: several named profiles over one score matrix
|   |       `-- tuner.py             precision-floor + recall-objective tuning on train-only OOF
|   |-- judges/
|   |   |-- __init__.py              JudgeAdapter protocol + registry
|   |   |-- protocol.py              JudgeAdapter, JudgeRequest, JudgeVerdict
|   |   |-- openai_compatible.py     OpenAI-compatible HTTP API
|   |   |-- webhook.py               outbound webhook
|   |   |-- cli_stdio.py             local command over stdin/stdout (JSON lines)
|   |   |-- file_queue.py            drop request files, read verdict files (async agents)
|   |   |-- consensus.py             multi-judge voting and disagreement detection
|   |   `-- budget.py                cost, rate, and concurrency budgets, per classifier
|   |-- miners/
|   |   |-- __init__.py              MinerAdapter protocol + registry
|   |   |-- protocol.py              MinerAdapter, MinedItem
|   |   |-- escalation_log.py        gray-zone / disagreement items from a classifier's escalations
|   |   |-- rco_code_repos.py        reference miner: RCO code repositories
|   |   `-- mill_event_logs.py       reference miner: the-mill wake/event logs
|   |-- loop/
|   |   |-- __init__.py
|   |   |-- runner.py                LoopRunner: five stages for one classifier, resumable
|   |   |-- scheduler.py             LoopScheduler: concurrent loops across classifiers
|   |   |-- mine.py                  stage 1
|   |   |-- label.py                 stage 2
|   |   |-- train.py                 stage 3 (head + every profile's bands)
|   |   |-- evaluate.py              stage 4 (held-out scoring per profile + paired bootstrap)
|   |   |-- bootstrap.py             group-paired bootstrap significance test
|   |   |-- promote.py               stage 5 (per-profile gates, atomic promote, rollback)
|   |   |-- splits.py                per-classifier split manifest, disjointness, held-out guard
|   |   `-- audit_log.py             structured JSON lines audit records, per classifier
|   |-- monitor/
|   |   |-- __init__.py
|   |   |-- resource_monitor.py      ResourceMonitor: samples and aggregates per stage and classifier
|   |   |-- samplers.py              CPU, GPU/VRAM, RAM, disk, FD, network samplers
|   |   `-- report.py                per-stage bottleneck summary
|   `-- interfaces/
|       |-- __init__.py
|       |-- python_api.py            ClassifierCatalog, Classifier
|       |-- cli.py                   hc
|       |-- http_daemon.py           HTTP service with warm preload of selected classifiers
|       `-- mcp_server.py            MCP tools (optional extra)
|-- docker/
|   |-- Dockerfile.cpu
|   |-- Dockerfile.gpu
|   `-- docker-compose.yml
|-- examples/
|   |-- rco.toml                     recall-biased classifier definition
|   `-- mill.toml                    precision-biased classifier definition
`-- tests/
    |-- unit/                        mirrors src/hybrid_classifier/ packages
    |   |-- config/
    |   |-- core/{encoders,heads,thresholds}/
    |   |-- judges/
    |   |-- miners/
    |   |-- loop/
    |   |-- monitor/
    |   `-- interfaces/
    |-- contract/                    one suite per protocol, run against every registered implementation
    `-- golden/                      fixed inputs -> fixed predictions/metrics for regression
```

Runtime data layout:

```
artifacts/
|-- rco_concepts/
|   |-- current -> v0003/
|   `-- v0003/ {manifest.json, head.*, profiles.json, encoders.json, metrics.json}
`-- mill_wake/
    |-- current -> v0001/
    `-- v0001/ ...
state/
|-- rco_concepts/ {escalations.jsonl, splits.json, loop.lock, audit.jsonl, review/}
`-- mill_wake/    {escalations.jsonl, splits.json, loop.lock, audit.jsonl, review/}
```

Dependency direction: `interfaces -> {catalog, pool, router, loop} -> {core, judges, miners,
config, monitor}`. `core` never imports `interfaces`, `judges` implementations are reached only
through `JudgeAdapter`, and domain miners are optional extras so the core install stays light.

## 5. Core types (`core/types.py`)

| Type | Fields (summary) | Notes |
|---|---|---|
| `Document` | `id`, `text`, `metadata` (path, language, source domain), `content_sha` | Immutable input. `content_sha` keys the shared embedding cache so a blob is embedded at most once per encoder. |
| `FeatureVector` | `doc_id`, `blocks` (named sparse/dense arrays), `block_dims` | Blocks stay named until the head concatenates them, so a block can be dropped or reweighted. |
| `Prediction` | `classifier`, `profile`, `doc_id`, `labels` (accepted), `scores` per class, `decisions` per class (`accept`/`gray`/`reject`), `escalated`, `judge_verdict`, `artifact_version` | One profile's result. Carries enough to audit why a label was chosen. |
| `ProfilePrediction` | `classifier`, `doc_id`, `scores` per class, `by_profile` (profile name -> `Prediction`), `artifact_version` | Result of a multi-profile request; scores are stored once. |
| `GrayZoneBand` | `low`, `high`, `source` (preset, profile, override, tuned) | Invariant `0 <= low <= high <= 1`. |
| `EvalMetrics` | `classifier`, `profile`; per split: `precision`, `recall`, `micro_f1`, `macro_f1`, `zero_f1_count`; per class P/R/F1; `escalation_rate`; `judge_calls` | Precision and recall are always stored separately, never only F1. The 4-step sweep recorded only F1, which hid whether the flat regression was lost recall or added false positives. |

## 6. Interfaces and design patterns

### 6.1 Strategy: encoders, heads, thresholds

```python
class EncoderStrategy(Protocol):
    name: str
    def preload(self) -> None: ...                     # load weights once, warm the cache
    def encode(self, docs: Sequence[Document]) -> FeatureBlock: ...
    @property
    def dims(self) -> int: ...

class HeadStrategy(Protocol):
    name: str
    def fit(self, X: FeatureMatrix, Y: LabelMatrix, sample_weight: Sequence[float] | None) -> None: ...
    def predict_scores(self, X: FeatureMatrix) -> ScoreMatrix: ...   # per-class scores in [0, 1]
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "HeadStrategy": ...

class ThresholdPolicy(Protocol):
    name: str
    def tune(self, oof_scores: ScoreMatrix, Y: LabelMatrix, objective: TuningObjective) -> BandSet: ...
    def decide(self, scores: ScoreVector) -> Mapping[str, Decision]: ...   # accept / gray / reject
```

Encoders:

| Module | Block | Notes |
|---|---|---|
| `code_rank_embed.py` | dense embedding | Default. About 548 MB fp32 and 2.1 GPU ms/text in the sweep. |
| `qodo_embed.py` | dense embedding | Optional extra. About 6.2 GB fp32 and 12.9 GPU ms/text; did not beat CodeRankEmbed on held-out. |
| `tfidf.py` | sparse lexical | Fitted on train rows only. Off by default: the facts TF-IDF block raised validation but lowered flat held-out macro (0.409 -> 0.338). |
| `structural.py` | graph/structural | Import-graph neighbour means and shape/name counts. |
| `prototypes.py` | prototype similarities | Cosine similarity to each class prototype; `sig` prototypes add the class's example-signal text. Clearest gain in the sweep (+0.0185 validation). |

Frozen encoder models are loaded through the shared `EncoderCache` (section 3.3). `preload()` is
called at daemon start for classifiers marked `preload = true`, and before batch runs. CPU and GPU
are both supported; the device is a config choice.

Heads: `lr` is the default (best in step 4). `mlp` is available but did not beat LR. `lgbm`
carries a dimension guard: above a configured feature limit it applies a projection (for example
truncated SVD fitted on train rows) or refuses with a clear error. In step 4 LightGBM was skipped
because the stack had 6,440 dims against a 6,000 limit.

### 6.2 Catalog and pool

```python
class ClassifierCatalog:
    def __init__(self, config: Config, encoders: EncoderCache, pool: ClassifierPool) -> None: ...
    def create(self, name: str, spec: ClassifierSpec) -> ClassifierRuntime: ...
    def get(self, name: str) -> ClassifierRuntime: ...          # loads lazily
    def list(self) -> list[ClassifierInfo]: ...                 # name, profiles, default profile, version
    def reload(self, name: str) -> ClassifierRuntime: ...       # picks up a newly promoted version
    def unload(self, name: str) -> None: ...
    def preload(self, names: Sequence[str] | None = None) -> None: ...

class ClassifierRuntime:
    name: str
    profiles: ProfileSet
    default_profile: str
    router: HybridRouter
    artifacts: ArtifactStore        # artifacts/<name>/
    loop_lock: ClassifierLock       # state/<name>/loop.lock
```

### 6.3 Pipeline: features

`FeaturePipeline` runs the classifier's configured encoders in order, fetching frozen-encoder
embeddings through the shared `EncoderCache`, keeps each block named with its weight, and
concatenates them for the head. The encoder list and block weights come from the classifier's
config, so an experiment or a new classifier is a config change, not a code change.

### 6.4 Thresholds, profiles, and gray zone

For each class score `s` and each profile:

| Condition | Decision |
|---|---|
| `s > high` | accept locally |
| `low <= s <= high` | gray zone: escalate to the Judge (or apply the profile's fallback if no Judge is available) |
| `s < low` | reject locally |

Bands are global per profile by default, with optional per-class overrides. Per-class thresholds
overfit on small data in the sweep (step 4: 0.549 vs 0.57 validation), so a per-class band is used
only when the class has at least `min_support` train positives; otherwise it falls back to the
profile's global band.

```python
@dataclass(frozen=True)
class Profile:
    name: str                  # "recall", "balanced", "precision", or custom
    preset: Preset             # recall | balanced | precision
    bands: BandSet             # global band + optional per-class bands
    gray_fallback: Fallback    # accept | reject | undecided

class ProfileSet:
    profiles: Mapping[str, Profile]
    default: str
    def apply(self, scores: ScoreMatrix, names: Sequence[str] | None = None) -> ProfileDecisions: ...
    def tune_all(self, oof_scores: ScoreMatrix, Y: LabelMatrix) -> "ProfileSet": ...
```

Tuning (`tuner.py`) runs on train-only out-of-fold predictions, once per profile, on the same OOF
scores:

- `recall` preset: maximize recall subject to `precision >= precision_floor`.
- `balanced` preset: maximize F1 (equal weight on false positives and false negatives).
- `precision` preset: maximize precision subject to `recall >= recall_floor`.

The tuner also sets each profile's gray-zone width: `high` is the lowest score above which local
accepts meet the precision target, and `low` is the highest score below which local rejects meet
the recall target. Items between them are where the local model is not trusted.

Fallback when no Judge is configured or the classifier's Judge budget is exhausted:

- `recall` profiles: gray-zone items are accepted (avoid false negatives).
- `precision` profiles: gray-zone items are rejected (avoid false positives).
- `balanced` profiles: gray-zone items are returned as `undecided` for the caller to handle.

### 6.5 Router

```python
class HybridRouter:
    def __init__(self, classifier: str, pipeline: FeaturePipeline, head: HeadStrategy,
                 profiles: ProfileSet, judge: JudgeAdapter | None,
                 budget: JudgeBudget, escalation: EscalationMode) -> None: ...
    def classify(self, docs: Sequence[Document], profile: str | None = None) -> list[Prediction]: ...
    def classify_profiles(self, docs: Sequence[Document],
                          profiles: Sequence[str] | None = None) -> list[ProfilePrediction]: ...
    async def classify_async(self, docs: Sequence[Document], profile: str | None = None) -> list[Prediction]: ...
    def classify_local(self, docs: Sequence[Document],
                       profiles: Sequence[str] | None = None) -> list[ProfilePrediction]: ...  # never calls a Judge
```

`profile=None` means the classifier's `default_profile`; `profiles=None` means all profiles
defined for the classifier. `EscalationMode` is `sync` (wait for the verdict), `async` (return
the local decision plus a pending escalation id; verdicts arrive later), or `off`. Every
escalation is written to the classifier's escalation log with the profiles that escalated it.

### 6.6 Adapter: Judges

```python
class JudgeAdapter(Protocol):
    name: str
    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]: ...
    async def judge_async(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]: ...
```

| Adapter | Transport | Use |
|---|---|---|
| `openai_compatible.py` | HTTP to an OpenAI-compatible API | Direct LLM judging. |
| `webhook.py` | outbound HTTP POST | Hand off to an external agent or service. |
| `cli_stdio.py` | subprocess stdin/stdout, JSON lines | Local agent CLIs. |
| `file_queue.py` | request files in, verdict files out | Asynchronous agents and batch review. |

`JudgeRequest` carries the classifier name, the item, candidate classes with local scores, the
class definitions, and the profiles that placed the item in the gray zone. `JudgeVerdict` carries
per-class labels, confidence, and the judge id. `consensus.py` combines several Judges (majority
or unanimous) and flags disagreement for human review. `budget.py` enforces per-classifier limits
on Judge calls, tokens, cost, and concurrency, plus an optional process-wide cap; when a budget is
exhausted the router applies the profile fallback.

### 6.7 Adapter: miners

```python
class MinerAdapter(Protocol):
    name: str
    def mine(self, source: MineSource, limit: int) -> Iterable[MinedItem]: ...
```

Reference adapters: `rco_code_repos.py` (source files from code repositories, with license and
pinned revision recorded) and `mill_event_logs.py` (wake/event records). `escalation_log.py`
reads one classifier's escalation log. Each classifier configures its own miner; external users
register their own miner by name in the registry.

### 6.8 Registry

`core/registry.py` maps config names (`encoder = "code_rank_embed"`, `judge = "file_queue"`) to
factories. Adding an implementation means registering it; config and CLI select it by name.

### 6.9 Artifacts

`core/artifacts.py` stores each trained model as an immutable version directory under its
classifier:

```
artifacts/<classifier_name>/
|-- current -> v0003/            atomic symlink swap, per classifier
|-- v0001/  {manifest.json, head.*, profiles.json, encoders.json, metrics.json}
|-- v0002/ ...
`-- v0003/ ...
```

The manifest records the classifier name, config hash, encoder ids and revisions, head type,
profile names, split manifest hash, training data hashes, and metrics. `profiles.json` stores
each profile's tuned bands. Promotion writes the new version fully, then swaps that classifier's
`current` with an atomic rename. Rollback swaps it back to the previous version. Other
classifiers are unaffected.

## 7. Configuration

Precedence, lowest to highest: package defaults < `hybrid-classifier.toml` < override file
(`--config extra.toml`) < environment variables (`HC_*`) < CLI flags. CLI flags apply to the
classifier and profile named on the command line.

Example `hybrid-classifier.toml` with two classifiers of different types and several profiles:

```toml
[runtime]
artifact_dir = "artifacts"
state_dir = "state"
max_workers = 4                  # ClassifierPool scoring concurrency

[encoder_cache]
max_batch_size = 64              # shared batching across classifiers
max_wait_ms = 5
embedding_cache = true

# Built-in presets; profiles start from one of these.
[presets.recall]
objective = "max_recall_at_precision_floor"
precision_floor = 0.50
gray_fallback = "accept"         # prefer false positives over false negatives

[presets.balanced]
objective = "max_f1"
gray_fallback = "undecided"

[presets.precision]
objective = "max_precision_at_recall_floor"
recall_floor = 0.50
gray_fallback = "reject"         # prefer false negatives over false positives

# ---- Classifier 1: RCO concept discovery (recall-biased) ----
[classifiers.rco_concepts]
labels = "labels/rco_concepts.json"
default_profile = "recall"
active_profiles = ["recall", "balanced", "precision"]   # all active concurrently
preload = true

[classifiers.rco_concepts.features]
encoders = ["code_rank_embed", "structural", "prototypes"]
prototypes = "sig"               # plain | sig

[classifiers.rco_concepts.features.weights]
code_rank_embed = 1.0
structural = 1.0
prototypes = 0.3

[classifiers.rco_concepts.head]
type = "lr"                      # lr | mlp | lgbm
class_weight = "balanced"
C = 1.0

[classifiers.rco_concepts.thresholds]
min_support = 5                  # per-class bands only for classes with >= min_support positives

[classifiers.rco_concepts.profiles.recall]
preset = "recall"
precision_floor = 0.45           # allow extra candidates; keep context from flooding with noise

[classifiers.rco_concepts.profiles.recall.classes."parse.codegen"]
low = 0.25                       # rare class: widen the accept side to avoid misses

[classifiers.rco_concepts.profiles.balanced]
preset = "balanced"

[classifiers.rco_concepts.profiles.precision]
preset = "precision"
recall_floor = 0.40              # strict view of the same scores, e.g. for automated edits

[classifiers.rco_concepts.judge]
adapter = "openai_compatible"
mode = "sync"

[classifiers.rco_concepts.judge.budget]
max_calls_per_run = 500
max_concurrency = 4

[classifiers.rco_concepts.miner]
adapter = "rco_code_repos"

[classifiers.rco_concepts.loop]
heldout_splits = ["heldout_structured", "heldout_flat"]
gate_profiles = ["recall"]       # profiles whose held-out gate must pass for promotion
bootstrap_samples = 2000
bootstrap_group = "repo"
significance = 0.05
max_zero_f1_increase = 0

# ---- Classifier 2: the-mill wake/event filter (precision-biased) ----
[classifiers.mill_wake]
labels = "labels/mill_wake.json"
default_profile = "precision"
active_profiles = ["precision", "balanced"]
preload = true

[classifiers.mill_wake.features]
encoders = ["code_rank_embed"]   # shares the loaded CodeRankEmbed instance with rco_concepts

[classifiers.mill_wake.head]
type = "lr"

[classifiers.mill_wake.profiles.precision]
preset = "precision"
recall_floor = 0.60              # do not drop too many real wakes while suppressing false wakes

[classifiers.mill_wake.profiles.balanced]
preset = "balanced"

[classifiers.mill_wake.judge]
adapter = "file_queue"
mode = "async"

[classifiers.mill_wake.judge.budget]
max_calls_per_run = 200

[classifiers.mill_wake.miner]
adapter = "mill_event_logs"

[classifiers.mill_wake.loop]
heldout_splits = ["heldout_events"]
gate_profiles = ["precision"]
bootstrap_group = "day"

[monitor]
enabled = true
interval_ms = 500
```

Custom profile example (a named profile that is stricter than `recall` but still recall-leaning):

```toml
[classifiers.rco_concepts.profiles.recall_strict]
preset = "recall"
precision_floor = 0.60
# Optional pinned bands; otherwise tuned on train-only out-of-fold scores.
# low = 0.40
# high = 0.70
```

The domain files `examples/rco.toml` and `examples/mill.toml` each define one
`[classifiers.<name>]` table and can be merged into a shared config, so one daemon serves both.

CLI examples (flags win over every file):

```
hc classifiers list
hc classifiers create my_triage --from-preset balanced --labels labels/triage.json
hc classify --classifier rco_concepts --profile recall --input files.jsonl
hc classify --classifier rco_concepts --profiles recall,balanced,precision --input files.jsonl
hc classify --classifier mill_wake --profile precision --threshold-high 0.80 --judge file_queue
hc loop run --classifier rco_concepts --stage all
hc loop run --all-classifiers --stage all          # concurrent, one loop lock per classifier
hc eval --classifier mill_wake --profile precision --split heldout_events
hc serve --preload rco_concepts,mill_wake
```

Precision-vs-recall documentation rule: `docs/CONFIGURATION.md` and each preset and profile state
the objective, the floor and why it was chosen, and whether false positives or false negatives are
preferred. Discovery and context tools lean recall; trigger and action tools lean precision.
Every evaluation reports precision and recall separately, per classifier and per profile, so the
tradeoff can be checked.

Floor values above are placeholders to be set from train-only tuning in Phase 1, then documented.

## 8. Self-improvement loop (`loop/`)

`LoopRunner` runs five stages for one classifier. `LoopScheduler` runs loops for several
classifiers concurrently; each runner holds its classifier's loop lock, so two loops never touch
the same classifier's state at once. Each stage writes its outputs and an audit record, so a run
can resume after interruption. The loop is token-efficient: agents are called only for labeling
gray or disputed items, and every other stage is local code.

1. **mine** (`mine.py`): collect candidates from the classifier's escalation log (gray-zone items
   under any of its profiles), from Judge disagreement, from classes with zero F1, and from the
   classifier's miner and curated pools. Drop items whose group (for example repository) belongs
   to that classifier's held-out splits.
2. **label** (`label.py`): label candidates through the classifier's `JudgeAdapter`, within its
   Judge budget, optionally with multi-judge consensus. Disagreements and low-confidence verdicts
   go to the classifier's human review queue (file-based) instead of being trained on.
3. **train** (`train.py`): retrain the `HeadStrategy` once and re-tune every profile in the
   classifier's `ProfileSet` on the same train-only out-of-fold scores, with group-nested
   cross-validation. Held-out rows are never read here; `splits.py` enforces this with a held-out
   access guard.
4. **evaluate** (`evaluate.py`): score the candidate and the incumbent on the classifier's
   strictly disjoint held-out splits, for every profile, recording precision, recall, micro F1,
   macro F1, and zero-F1 count per split and profile. Run a group-paired bootstrap (resample
   groups, compare candidate minus incumbent) for each profile's objective.
5. **promote** (`promote.py`): promote the classifier's new artifact version only if every gate
   passes for every profile in `gate_profiles`; otherwise reject and keep the incumbent. Every
   decision is written to the classifier's audit log.

Promotion gate (all must hold on held-out, for each profile in `gate_profiles`):

| Check | Rule |
|---|---|
| Precision floor (recall profiles) or recall floor (precision profiles) | Candidate meets the profile's configured floor on every held-out split. |
| Objective improvement | Candidate beats the incumbent on the profile's objective, and the paired bootstrap confidence interval of the difference excludes zero in the candidate's favor. |
| No significant regression | No held-out split shows a significant drop in micro or macro F1 under any active profile. |
| Zero-F1 classes | Zero-F1 count does not increase by more than `max_zero_f1_increase` under any active profile. |
| Disjointness | The classifier's split manifest check passes: no held-out group or content hash appears in training. |

Why the gate is held-out based: in the stacked sweep, step 3 (facts TF-IDF) raised the train-only
validation score by 0.0095 but lowered flat held-out macro F1 from 0.409 to 0.338 and raised flat
zero-F1 classes from 10 to 14. A validation-only keep rule promoted a regression. The loop
therefore selects candidates on train-only validation but promotes only on held-out evidence.

Held-out reuse risk: repeated promotion checks against the same held-out splits can overfit them.
Mitigations: log every held-out evaluation in the audit log, require the bootstrap test rather
than a point gain, and periodically refresh or add a sealed held-out split that the loop never
optimizes against.

Concurrency and shared resources: loops share the `EncoderCache`, so concurrent loops reuse
embeddings instead of recomputing them. Training jobs compete for CPU/GPU; `LoopScheduler` caps
concurrent training jobs (`max_workers`) and the monitor records contention per classifier.

Audit record (JSON lines): classifier, run id, stage, candidate and incumbent versions, config
hash, data hashes, metrics per split and profile, bootstrap intervals, gate results, decision
(`promote`, `reject`, `rollback`), and timestamp.

## 9. Resource monitoring (`monitor/`)

`ResourceMonitor` samples during each stage (embed, train, evaluate, judge calls, mine) and
reports per stage, tagged by classifier where the work belongs to one:

| Resource | Measures |
|---|---|
| CPU | utilization, per-process CPU time |
| GPU | utilization, VRAM used/total (when present), per loaded encoder |
| RAM | used, peak resident set, shared `EncoderCache` size |
| Disk | read/write throughput, free space, file count on the working volume |
| File descriptors | open FDs vs process limit |
| Network | receive/transmit throughput |
| Queueing | `ClassifierPool` and encoder batch queue depth and wait time per classifier |

The report names the likely bottleneck per stage (for example network-bound model download,
CPU-bound tokenization, GPU-bound embedding, disk-bound cache reads, or queueing behind another
classifier). A resource running at full use is acceptable; what matters is knowing which resource
actually limits throughput.

## 10. Inbound interfaces (`interfaces/`)

Every surface addresses classifiers by name and profiles by name, and can serve many classifiers
and profiles concurrently.

| Surface | Entry | Notes |
|---|---|---|
| Python API | `ClassifierCatalog.from_config(path)`; `catalog.create(name, spec)`; `catalog.list()`; `catalog.classify(docs, classifier=..., profile=...)`; `catalog.classify_profiles(docs, classifier=..., profiles=[...])`; `catalog.preload(names)`; `clf = catalog.get(name)` returning a `Classifier` with `classify(docs, profile=...)` and `classify_profiles(docs, profiles=...)` | Used by RCO and the-mill integrations; thread-safe and async variants. |
| CLI | `hc classifiers list/create/reload`, `hc classify --classifier --profile/--profiles`, `hc train --classifier`, `hc eval --classifier --profile`, `hc loop run --classifier/--all-classifiers`, `hc judge --classifier`, `hc monitor`, `hc artifacts list/rollback --classifier` | Agent-facing outputs default to compact Markdown or JSON lines; format is always overridable. |
| HTTP daemon | `hc serve`; `GET /v1/classifiers`, `POST /v1/classifiers`, `GET /v1/classifiers/{name}`, `POST /v1/classifiers/{name}/classify` (body may set `profile` or `profiles`), `POST /v1/classifiers/{name}/reload`, `GET /health`, `GET /metrics` | Preloads classifiers marked `preload = true` at startup so the first request is warm. |
| MCP server | `hc mcp` exposing `list_classifiers`, `classify` (`classifier`, `profile`), `classify_profiles` (`classifier`, `profiles`), `classify_local`, `list_labels` (`classifier`) | Optional extra. |

0.2.0 implementation: `hc mcp` lives in `src/hybrid_classifier/mcp/` (`jsonrpc.py`
framing, `server.py` JSON-RPC dispatch over stdio, `tools.py` tool registry). Each tool
is an adapter over the matching CLI command, so tool results equal the CLI JSON:
`hc_classify`, `hc_search`, `hc_loop`, `hc_collate`, and `hc_status`. It uses only the
standard library; the `mcp` extra is not required. The tool names in the table above
were the earlier plan.

## 11. Docker (`docker/`)

- `Dockerfile.cpu`: CPU-only image with models pre-downloaded for warm start.
- `Dockerfile.gpu`: CUDA base image for GPU embedding and training.
- `docker-compose.yml`: `cpu` and `gpu` profiles for the daemon serving several classifiers,
  plus a `loop` service for concurrent batch self-improvement runs. Runs on the local GPU
  workstation or on cloud CPU/GPU hosts.

0.2.0 implementation: one multi-stage `Dockerfile` at the repository root with targets
`cpu` (`python:3.12-slim`) and `cuda` (`nvidia/cuda` runtime), plus `.dockerignore`.
Build with `docker build --target cpu` or `--target cuda`. Containers write run bundles
that `hc collate` merges across environments.

## 12. Tests (`tests/`)

- `tests/unit/`: mirrors the package layout; small, fast, no model downloads (fake encoders).
- `tests/contract/`: one suite per protocol (`EncoderStrategy`, `HeadStrategy`,
  `ThresholdPolicy`, `JudgeAdapter`, `MinerAdapter`), run against every registered
  implementation, including fakes.
- `tests/golden/`: fixed inputs produce fixed scores, decisions, and metrics per profile; catches
  silent behavior changes.
- Multi-classifier tests: two classifiers share one encoder instance; concurrent requests give the
  same results as sequential ones; unloading one classifier does not unload an encoder still in
  use; promoting one classifier leaves the other's `current` unchanged.
- Multi-profile tests: several profiles on one classifier embed and score once (counted) and match
  the results of separate single-profile calls; one Judge request serves every profile that
  escalated the same item.
- Loop gate tests: a candidate that improves validation but regresses held-out is rejected; a
  held-out leak is detected; promotion and rollback are atomic; concurrent loops on different
  classifiers do not interfere, and a second loop on the same classifier waits on its lock.
- Config tests: precedence order, preset and profile defaults, per-class fallback below
  `min_support`, classifier name validation.

## 13. Consolidation roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| 1. `hybrid-classifier 0.1.0` | Core engine with `ClassifierCatalog`, shared `EncoderCache`, and named profiles; `CodeRankEmbed` + `sig` prototypes (+ structural features); LR head; `.toml` classifiers and presets with gray zone; Judge adapters (at least `file_queue` and `openai_compatible`); per-classifier self-improvement loop with held-out promotion gate; resource monitor; Python API and CLI. | Reproduces the step 2 stack results on the existing curated pools (558 train candidates, 433 held-out pool candidates, disjoint by repository); serves at least two classifiers (`rco_concepts`, `mill_wake`) with several profiles concurrently in one process; precision and recall reported separately per profile; tests green; published to PyPI. |
| 2. RCO `0.4.3` | RCO depends on `hybrid-classifier` and uses the recall-biased `rco_concepts` classifier; inline classifier code replaced by the package; RCO-specific miner stays in RCO or uses the reference miner. | RCO held-out concept metrics match or beat the inline classifier under the recall profile; RCO install size acceptable. |
| 3. `the-mill` `0.9.3` / `0.10.0` | the-mill uses the precision-biased `mill_wake` classifier and its event-log miner, optionally in the same daemon as `rco_concepts`. | False wakes reduced on replayed event logs without dropping too many real wakes (recall floor held). |

Phase 1 note: the curated pools are mined candidates with concept signals, not yet fully judged
gold labels. Phase 1 includes labeling them (Judge plus review) before they are used as training
or held-out truth. The earlier gold splits (116 structured and 109 flat held-out rows) remain
available as a second held-out reference.

## 14. Open design decisions for sign-off

1. **Default encoder.** Start with `CodeRankEmbed` + `sig` prototypes (smaller and faster), and
   keep `Qodo-Embed-1-1.5B` as an optional extra? The step 2 stack used Qodo, and prototypes on
   CodeRankEmbed have not yet been measured.
2. **Gray-zone fallback without a Judge.** Accept the profile fallbacks in section 6.4 (recall
   accepts, precision rejects, balanced returns `undecided`)?
3. **Held-out gate strictness.** Require the paired bootstrap interval to exclude zero before
   promotion (fewer promotions, fewer regressions), or allow promotion on a non-significant gain
   when no split regresses?
4. **Shared head across profiles.** Use one head per classifier with per-profile bands (proposed:
   one scoring pass, profiles differ only in thresholds), or allow a profile to carry its own head?
5. **Promotion across profiles.** Gate promotion on `gate_profiles` (usually the default profile)
   while requiring no significant regression under any active profile (proposed), or require every
   active profile to pass its own improvement gate?
6. **Human review hook.** Is a file-based review queue (pending items and verdicts as files)
   enough for 0.1.0, or is a CLI review command needed?

## 15. Phase 1b implementation notes

Phase 1b adds three pieces on top of the Phase 1 packages. The library and `hc` CLI remain
primary.

### 15.1 Optional local HTTP daemon (`daemon/`)

```
daemon/
|-- __init__.py
|-- protocol.py   request/response shapes, validation, prediction serialization
|-- server.py     DaemonService + ThreadingHTTPServer handler, build_server, DaemonRunner
`-- client.py     DaemonClient adapter (same predict signature as ClassifierCatalog)
```

- Standard library only (`http.server`, `urllib`); no mandatory HTTP dependency. Binds to
  `127.0.0.1:8765` by default. There is no authentication, so it is intended for same-host
  CLI and agent callers.
- `hc serve --config PATH [--host 127.0.0.1] [--port 8765]` preloads classifiers marked
  `preload = true`, then serves one shared `ClassifierCatalog`.
- Endpoints: `GET /health`, `GET /metrics` (ResourceMonitor snapshot plus request counters),
  `GET /models` (warm pool status: classifiers, warm flag, artifact version, loaded encoders
  and refcounts), `POST /classify`.
- `POST /classify` body: `classifier_id` (alias `classifier`), exactly one of `text` (single)
  or `items` (batch of strings or `{id, text, metadata}`), optional `profile` or `profiles`,
  optional `allow_judge`. Errors: 400 bad request, 404 unknown classifier or profile,
  409 classifier has no trained artifact, 413 body too large.
- The `/v1/classifiers/...` routes in section 10 are not implemented yet; Phase 1b uses the
  flat `/classify`, `/models`, `/health`, `/metrics` routes.
- `hc classify` (alias of `hc predict`) accepts `--daemon-url URL` to use the warm daemon
  through `DaemonClient`; without it the command runs in-process with identical output.
  `--threshold-low/--threshold-high` are not supported together with `--daemon-url`.

### 15.2 Five-stage self-improvement loop (`loop/`)

```
loop/
|-- __init__.py
|-- curate.py     stage 1: LabeledRow, CuratedSplit, CurateStage, leak checks
|-- train.py      stage 2: Trainer strategy, LinearLogisticTrainer, PrototypeTrainer
|-- calibrate.py  stage 3: CalibrateStage, ProfileCalibration (FP/FN metadata)
|-- evaluate.py   stage 4: HeldoutEvaluator, per-profile metrics and gray-zone rate
|-- promote.py    stage 5: PromotionGate, PromotionStore (atomic promote, history rollback)
`-- pipeline.py   LoopPipeline: runs the five stages under the classifier loop lock
```

Stage order: curate -> train -> calibrate -> evaluate -> promote. Calibration runs before the
held-out evaluation so the gated candidate is exactly the artifact that would be served. Both
training and calibration read only the train split.

1. **Curate.** Explicit held-out file or a deterministic split by group hash
   (`--heldout-fraction`, `--seed`). Any shared item id, content hash, or group between train
   and held-out raises `SplitLeakError`; `CuratedSplit` re-checks on construction.
2. **Train.** `Trainer` strategy; defaults `linear_logistic` and `prototype`
   (`heads/prototype.py`, centroid prototypes). `ArtifactStore` loads heads by the `type`
   recorded in `head.json`.
3. **Calibrate.** Tunes each profile band with `BandCalibrator` on train scores and records
   objective, floors, preferred error, gray fallback, and rationale per profile:
   recall prefers false positives (precision floor), precision prefers false negatives
   (recall floor), balanced weighs both equally (F1).
4. **Evaluate.** Held-out precision, recall, micro/macro F1, per-label metrics, and gray-zone
   rate for every active profile, for the candidate and the incumbent, with no Judge calls.
5. **Promote/rollback.** Gate on the default profile: floor check (precision floor for recall
   presets, recall floor for precision presets, micro F1 floor for balanced), objective not
   worse than the incumbent, no micro F1 regression beyond tolerance under any active profile,
   and disjoint splits. With no incumbent, meeting the floor is enough. The candidate is always
   written as an immutable version; only a passing candidate becomes `current` (atomic symlink
   swap). Promotion history in `artifacts/<classifier>/promotions.json` lets
   `hc loop rollback` return to the previously promoted version, skipping rejected ones.
   Each run appends an audit record to `state/<classifier>/audit.jsonl`.

Every stage records a `ResourceMonitor` snapshot (tagged `loop.<stage>` and classifier) and
elapsed milliseconds, reported in the loop result.

CLI: `hc loop run --config PATH --classifier NAME --input LABELED.jsonl [--heldout H.jsonl]
[--trainer linear_logistic|prototype] [--heldout-fraction F] [--seed N]` and
`hc loop rollback --config PATH --classifier NAME [--to-version vNNNN]`.
`--all-classifiers`, per-stage resume, Judge labeling, and the paired bootstrap test from
section 8 are not implemented yet.

### 15.3 CI

`.github/workflows/ci.yml` calls the shared `si4ai/.github` `ci-core.yml`, which runs
`pytest` (Python 3.10, plus 3.11 and 3.13 for dependency changes and releases), `pack` (build
and package checks) and `hygiene` (ASCII-only, home paths, personal emails, junk and committed
build output). The caller also runs `protocol_conformance`, then `ci_gate` (green only if every
planned job succeeded). Pull request text is checked by the separate
`.github/workflows/pr_text.yml`.

Docker images and the MCP server are implemented in 0.2.0 (sections 10 and 11).
