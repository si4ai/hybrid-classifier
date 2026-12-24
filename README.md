# hybrid-classifier

General-purpose, open-source (Apache-2.0) pre-LLM hybrid classifier engine.

It runs a fast local classifier for high-confidence items and escalates only uncertain
("gray-zone") items to an outbound LLM Judge. One process can host multiple named classifiers
concurrently while evaluating multiple operating profiles (`recall`, `balanced`, `precision`,
or custom) in a single embedding and scoring pass.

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

See `docs/ARCHITECTURE.md` for the full design and roadmap.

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
- **CI:** `.github/workflows/ci.yml` runs pytest on Python 3.10-3.13, package build plus
  `twine check` and a wheel CLI smoke test, ASCII and basic hygiene checks, and a `ci_gate`
  aggregator that is green only when every job succeeded.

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

`hc loop rollback --to-version vNNNN` accepts only a version that was promoted; a
gate-rejected candidate is refused with exit code 2 and `current` stays unchanged.

Docker and MCP stay tabled for 0.2.0+.
