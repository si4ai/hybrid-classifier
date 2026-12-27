# Build Your Own Classifier with hybrid-classifier

This hands-on tutorial walks through creating, training, evaluating, tuning, and integrating
your own classifier from scratch with `hybrid-classifier` (`hc 0.2.x`).

For data-first methodology, label taxonomy design, and error-analysis heuristics, see the
companion guide [building a classifier](building-a-classifier.md).

## 1. Scaffold a project workspace

Start with a project directory containing a TOML config and a labeled JSONL dataset:

```bash
mkdir -p my-classifier/data
```

Write this minimal `ticket_router` config to `my-classifier/hybrid-classifier.toml`
(do not copy `examples/hybrid-classifier.toml`, which defines `rco_concepts` and
`mill_wake` instead, so later `--classifier ticket_router` commands would exit 2):

```toml
[runtime]
artifact_dir = "artifacts"
state_dir = "state"
max_workers = 4

[classifiers.ticket_router]
task = "multiclass"
labels = ["billing", "auth", "infra"]
default_profile = "precision"
active_profiles = ["recall", "balanced", "precision"]
preload = true

[classifiers.ticket_router.encoder]
type = "hash_projection"
dims = 128

[classifiers.ticket_router.head]
type = "linear_logistic"
learning_rate = 0.2
epochs = 80
l2 = 0.01

[classifiers.ticket_router.profiles.recall]
preset = "recall"
low = 0.30
high = 0.55

[classifiers.ticket_router.profiles.balanced]
preset = "balanced"
low = 0.40
high = 0.65

[classifiers.ticket_router.profiles.precision]
preset = "precision"
low = 0.55
high = 0.80

[classifiers.ticket_router.judge]
adapter = "noop"
mode = "off"
max_calls_per_run = 200
max_concurrency = 4
```

## 2. Exact JSONL input schemas for all 8 classifier task types

Every JSONL file has one UTF-8 JSON object per line. Include a stable `id` and an optional
`group` (for leakage-free train/val/test splits) and `metadata` dictionary (for structured
feature adapters and slice-by evaluation).

### 2.1 `classifier` (multi-label, default)

An item may carry zero, one, or multiple labels from `labels`:

```json
{"id": "doc-1", "text": "fastapi router returns json", "labels": ["layer.api"], "group": "repo-a", "metadata": {"source": "src"}}
{"id": "doc-2", "text": "react modal calls rest api", "labels": ["layer.ui", "layer.api"], "group": "repo-b"}
```

### 2.2 `binary`

Single positive/negative decision (`labels` contains the positive label or is empty):

```json
{"id": "ev-1", "text": "CI failed on release branch", "labels": ["wake.urgent"], "group": "thread-1"}
{"id": "ev-2", "text": "FYI weekly notes posted", "labels": [], "group": "thread-2"}
```

### 2.3 `multiclass`

mutually exclusive classes (exactly one label per row):

```json
{"id": "t-1", "text": "invoice charge failed on card", "labels": ["billing"], "group": "acct-1"}
{"id": "t-2", "text": "oauth token expired during login", "labels": ["auth"], "group": "acct-2"}
```

### 2.4 `estimator`

continuous numeric target (field name matches `target = "target"` in TOML, or a custom
target key):

```json
{"id": "pr-1", "text": "small typo fix in docs", "target": 1.0, "group": "repo-a"}
{"id": "pr-2", "text": "rewrite distributed lock manager", "target": 8.5, "group": "repo-b"}
```

### 2.5 `ranker` (alias `router`)

scores all candidate labels as routing targets and gates on top-1 vs top-2 margin:

```json
{"id": "q-1", "text": "postgres deadlock in migration", "labels": ["desk.db"], "group": "inc-1"}
{"id": "q-2", "text": "css layout overflow on mobile", "labels": ["desk.ui"], "group": "inc-2"}
```

### 2.6 `cascade` (hierarchical coarse-to-fine)

hierarchical labels delimited by `/` (default) or `:` (configurable via `cascade_delimiter`):

```json
{"id": "c-1", "text": "jwt signature verification", "labels": ["security/auth"], "group": "repo-a"}
{"id": "c-2", "text": "tls certificate rotation", "labels": ["security/transport"], "group": "repo-b"}
```

### 2.7 `anomaly` (outlier / novelty detection)

accepts one-class normal-only data (empty `labels` or `["normal"]`) or labeled normal and
anomaly rows (`["anomaly"]`, `["outlier"]`, or `["novelty"]`):

```json
{"id": "a-1", "text": "GET /health 200 4ms", "labels": [], "group": "host-1"}
{"id": "a-2", "text": "POST /admin 500 9400ms sql syntax error", "labels": ["anomaly"], "group": "host-2"}
```

### 2.8 `pairwise` (aliases `similarity`, `pair`)

Compares two texts using `left` and `right` (or `text_a` and `text_b`) with the positive
match label (e.g. `["similar"]`) or empty `[]` for non-matches:

```json
{"id": "p-1", "left": "reset user password", "right": "forgot password flow", "labels": ["similar"], "group": "pair-1"}
{"id": "p-2", "left": "reset user password", "right": "export billing csv", "labels": [], "group": "pair-2"}
```

## 3. editing `hybrid-classifier.toml`

Key configuration sections in `hybrid-classifier.toml`:

- **profiles (`[classifiers.<name>.profiles.<profile>]`)**: set `preset` (`recall`,
  `balanced`, or `precision`), threshold band `low` and `high`, and optional per-class
  overrides (`[classifiers.<name>.profiles.<profile>.classes."<label>"]`).
  - `recall`: prefers false positives over false negatives (`gray_fallback = "accept"`), suited
    for retrieval and discovery.
  - `precision`: prefers false negatives over false positives (`gray_fallback = "reject"`),
    suited for triggers, wake filters, and CI gates.
  - `balanced`: equal FP/FN weight (`gray_fallback = "undecided"`).
- **encoders (`[classifiers.<name>.encoder]`)**:
  - `type = "hash_projection"` (fast CPU baseline, zero external weights, `dims = 128..1024`).
  - `type = "sentence_transformer"` (dense local embeddings such as `BAAI/bge-small-en-v1.5`
    or `BAAI/bge-base-en-v1.5`, cached by content hash in `EncoderCache`).
- **heads (`[classifiers.<name>.head]`)**: `linear_logistic` (L-BFGS / SGD logistic head),
  `prototype` (centroid similarity), or for `task = "estimator"` use `[classifiers.<name>.estimator]`
  with `ridge` or `ridge_ensemble`.
- **calibrators (`[classifiers.<name>.calibration]`)**: `platt`, `isotonic`, `temperature`,
  or `none` (group-aware out-of-fold calibration is applied automatically in `hc loop run`).
- **Judge adapters (`[classifiers.<name>.judge]`)**:
  - `adapter = "noop"`, `mode = "off"` for local-only scoring.
  - `adapter = "file_queue"`, `adapter = "cli_stdio"`, or `adapter = "openai_compatible"`
    with `mode = "sync"` or `mode = "async"` plus hard `max_calls_per_run` budget caps.
- **miners (`[[classifiers.<name>.miners]]`)**: `escalation_log` (mines gray-zone
  escalations from runtime logs) and `hard_negative` (mines high-confidence errors).
- **promotion gates**: `hc loop run` promotes a candidate artifact only when it clears the
  configured metric floor and non-regression guardrails against the incumbent.

## 4. Verify config and environment before training

validate your TOML schema, inspect registered classifiers, check hardware headroom, and inspect
judge budgets using the live `hc 0.2.x` verification commands:

```bash
hc validate-config --config my-classifier/hybrid-classifier.toml
hc list --config my-classifier/hybrid-classifier.toml
hc monitor --no-gpu
hc budget status --config my-classifier/hybrid-classifier.toml --classifier ticket_router
```

Every command defaults to compact Markdown for agents; append `--json` when a script parses
stdout. On any invalid flag or config error, `hc` prints a structured JSON error on stderr
with valid options and an example fix.

## 5. train, evaluate, search, loop, and collate

### 5.1 train and evaluate a baseline

```bash
hc train \
  --config my-classifier/hybrid-classifier.toml \
  --classifier ticket_router \
  --input my-classifier/data/train.jsonl

hc eval \
  --config my-classifier/hybrid-classifier.toml \
  --classifier ticket_router \
  --input my-classifier/data/heldout.jsonl \
  --profile precision --profile balanced --profile recall
```

Score single items or batches locally:

```bash
hc predict \
  --config my-classifier/hybrid-classifier.toml \
  --classifier ticket_router \
  --text "invoice payment declined"
```

### 5.2 parallel recipe search (`hc search`)

explore encoders, heads, calibrators, and regularization with bootstrap confidence intervals
across 8 strategies (`monte_carlo`, `halving`, `grid`, `hyperband`, `bayesian`,
`evolutionary`, `bandit`, `local_search`):

```bash
hc search \
  --config my-classifier/hybrid-classifier.toml \
  --classifier ticket_router \
  --input my-classifier/data/train.jsonl \
  --strategy bayesian \
  --trials 12
```

### 5.3 Self-improvement loop (`hc loop run`)

Run leakage-checked curation, OOF calibration, evaluation, and gated promotion in one pass:

```bash
hc loop run \
  --config my-classifier/hybrid-classifier.toml \
  --classifier ticket_router \
  --input my-classifier/data/train.jsonl \
  --heldout my-classifier/data/heldout.jsonl
```

roll back immediately if a regression is discovered:

```bash
hc loop rollback \
  --config my-classifier/hybrid-classifier.toml \
  --classifier ticket_router
```

### 5.4 multi-host collation (`hc collate`)

When training waves run across multiple machines (for example CPU box + GPU workstation), merge
their run bundles and audit logs with strict torn-line checks:

```bash
hc collate \
  --input /path/to/cpu-runs --input /path/to/gpu-runs \
  --output /path/to/collated
```

## 6. integrate into your application

### 6.1 In-process Python library (`ClassifierCatalog`)

```python
from hybrid_classifier.config import load_config
from hybrid_classifier.models import Item
from hybrid_classifier.runtime import ClassifierCatalog

catalog = ClassifierCatalog(load_config("my-classifier/hybrid-classifier.toml"))
catalog.preload()

preds = catalog.predict(
    "ticket_router",
    [Item(id="req-1", text="invoice charge failed on card")],
    profiles=("precision", "balanced"),
    allow_judge=False,
)
decision = preds[0].by_profile["precision"]
print(decision.accepted_labels, decision.gray_labels, decision.escalated)
```

### 6.2 Local HTTP daemon (`hc serve`), shadow mode, and dashboard API

Start a warm multi-classifier HTTP server:

```bash
hc serve --config my-classifier/hybrid-classifier.toml --host 127.0.0.1 --port 8765
```

Send live or shadow traffic to `POST /classify`. In shadow mode, pass `"shadow": true` and
optional `status_quo_labels` (and `outcome_labels` when ground truth is known) so `hc serve`
keeps shadow counters separate from live counters and tracks shadow-vs-status-quo agreement:

```bash
curl -s http://127.0.0.1:8765/classify \
  -H "Content-Type: application/json" \
  -d '{
    "classifier_id": "ticket_router",
    "items": [{"id": "req-1", "text": "invoice charge failed on card"}],
    "shadow": true,
    "status_quo_labels": [["billing"]]
  }'
```

inspect persistent operational metrics, token efficiency, worst-slice guardrails, and
improvement-loop status via the read-only dashboard endpoints:

- `GET /dashboard` - self-contained HTML dashboard
- `GET /api/dashboard/summary` - classifier operational stat blocks, persistent prediction stats, runs, resources
- `GET /api/dashboard/loops` - all-classifiers operational stat blocks plus secondary ML loop drill-down from `hc-loops-ledger/1`
- `GET /api/dashboard/token-efficiency` - persistent LLM call avoidance, tokens saved, shadow agreement, and worst-slice deltas
- `GET /api/dashboard/runs`, `GET /api/dashboard/search`, `GET /api/dashboard/learning-curves`, `GET /api/dashboard/resources`

### 6.3 shadow-to-live promotion checklist

1. Start in `shadow` mode and verify shadow traffic is non-zero in `/api/dashboard/token-efficiency`.
2. confirm worst-slice delta is non-negative (no single-source regression hidden by pooled F1).
3. confirm shadow disagreement win rate and false-negative escape rate meet your profile stance
   (`precision_biased`, `recall_biased`, or `balanced`).
4. switch callers from `shadow: true` to live routing (`stage: "active"`), keeping
   `hc loop rollback` ready if drift appears.
