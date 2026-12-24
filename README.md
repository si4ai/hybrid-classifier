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
