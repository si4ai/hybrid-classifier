# Building a Classifier with hybrid-classifier

This guide is a practical engineering workflow for taking a classification problem from a raw
label idea to a calibrated, budget-safe hybrid local + judge loop.

## Part 1: Five-step data-first workflow

### 1. Define labels, taxonomy, and leakage-free splits

- Write a one-sentence inclusion rule and one boundary counter-example for every label before
  labeling data. Ambiguous labels cap F1 harder than any model choice.
- Decide early whether the task is single-label or multi-label, and whether rare labels have
  enough positive support to evaluate honestly (track `zero_f1_count` alongside micro/macro F1).
- Assign a `group` key to every row (for example repository, document source, customer, or
  thread id). Never split related rows across train and held-out sets: `CurateStage` and
  `assert_disjoint` fail closed on overlapping ids, content hashes, or groups.
- Freeze a held-out evaluation split early and never train or calibrate thresholds on it.

### 2. Build the dumbest fast baseline and inspect top errors

- Start with `hash_projection` (or cached embeddings) plus `LinearLogisticTrainer` and run
  `hc loop run` end to end on a small gold seed.
- Measure wall time, held-out micro F1, macro F1, precision, recall, and per-label support.
- Inspect the top 20 false positives and false negatives before touching model architecture.
  Most early wins come from fixing label definitions, noisy text extraction, or missing
  metadata signals (`DictSignalAdapter` / `TextFeatureAdapter`).

### 3. Iterate on data, features, model family, and out-of-fold calibration

- Improve in order of leverage: (a) label quality and coverage of under-represented labels,
  (b) input text / structured feature representation and encoder choice, (c) head family and
  regularization (`l2`).
- Always calibrate operating thresholds on **group-aware out-of-fold (OOF) predictions** over
  the training split, never on in-sample training scores. On high-dimensional embeddings, a
  converged linear head reaches near-1.0 in-sample F1, which pushes in-sample recall bands
  far too high and crushes held-out recall.
- `CalibrateStage` automatically runs group-aware k-fold OOF calibration whenever a `trainer`
  is provided (as `LoopPipeline` does by default) and falls back cleanly on tiny datasets.

### 4. Choose explicit precision/recall/gray-band operating points

Every filter or routing boundary must state its precision-vs-recall tradeoff, threshold
rationale, and preferred error mode up front:

| Profile | Objective | Preferred error | Gray fallback (no judge) | Typical use |
| --- | --- | --- | --- | --- |
| `recall` | max recall at `precision_floor` | false positive | `accept` | agent discovery, retrieval, context expansion |
| `balanced` | max F1 | equal | `undecided` | general labeling, reporting |
| `precision` | max precision at `recall_floor` | false negative | `reject` | wake filters, automated triggers, CI blockers |

Because `SinglePassScorer` embeds and scores each item once, you can serve `recall`,
`balanced`, and `precision` concurrently from one artifact without re-embedding.

### 5. Wire the hybrid local + judge self-improvement loop

Once the baseline clears its floor, close the loop with four guardrails:

1. **Full-label multi-label curation (`mine_gray_items` / `candidate_scope = "all"`):**
   Escalate an item only when it lands in the gray band under an active profile, so confident
   items stay local at zero judge cost. When an escalated item is curated for training, send
   *all* classifier labels as candidates to the judge and store the full verdict. Never
   backfill non-gray labels from an early low-recall local model: doing so injects false
   negatives into the training set and causes later loop cycles to regress and reject.
2. **Per-cycle judge budgets (`budget_window = "cycle"`):**
   Give each mining cycle its own call and token cap so Cycle 1 cannot exhaust the ledger and
   starve Cycle 2 and Cycle 3. Use `budget_window = "loop"` (or a named static window) only
   when you intentionally want one hard cap across an entire multi-cycle run.
3. **Compact judge prompts (`include_local_scores = false`):**
   Omit the full local-score map by default. Dumping 50+ float scores into every prompt adds
   hundreds of tokens and can make a gray-zone judge call more expensive than an LLM-only
   call. If you want score hints for a prompt, set `include_local_scores = true` together with
   a small `local_scores_top_k` (for example `5`).
4. **Strict held-out promotion gates:**
   Keep `LoopPipeline`'s promotion gate enabled so candidates that fail the floor or regress
   any active profile are recorded as rejected artifacts and never become `current`.

## Part 2: Choosing and pivoting optimization strategies

Greedy one-change-at-a-time stacking works well while each change is obvious (fixing leakage,
switching to a better encoder, adding OOF calibration). Once the obvious wins are done, pivot
to a search strategy matched to the structure of the problem:

- **Bayesian optimization and hyperband (for example `optuna`):**
  Move here when you have 4 to 15 coupled continuous or categorical knobs (regularization
  `l2`, embedding pooling, feature weights, band `half_band_width`, per-preset floors) where
  greedy sweeps miss interactions and each trial takes seconds to minutes. Use early-stopping
  pruners (hyperband / successive halving) when training larger heads or fine-tuning encoders.
- **Multi-objective pareto search:**
  Move here as soon as quality is not the only metric. In a hybrid classifier, you trade off
  held-out F1, local resolution rate (or judge tokens per item), and p95 latency. Optimize
  for the pareto frontier rather than collapsing everything into an arbitrary weighted sum,
  then pick the operating point that meets your latency and token budget.
- **Monte carlo tree search (MCTS) or evolutionary pipeline search:**
  Move here only when the search space is *structural* rather than parametric (composing
  variable-length feature extractors, prompt templates, or multi-stage cascades) and you have
  enough compute budget to evaluate hundreds of candidate pipelines on a leak-free validation
  split. Keep the held-out test split untouched until a winning pipeline is selected.
- **Contextual bandits for online routing:**
  Move here after deployment when item difficulty varies by context (repo language, document
  length, score entropy, time-of-day cost) and you want to learn a routing policy (local vs
  small judge vs strong judge) online from delayed feedback under a strict token budget. Start
  with static calibrated gray bands first; adopt bandits only when you have logged propensities
  and enough live feedback volume to beat static bands.

### Practical pivot checklist

1. Stay greedy until data quality, grouped splits, OOF calibration, and full-label curation
   are verified.
2. Pivot to bayesian / hyperband search when 2+ hyperparameters interact or manual tuning
   plateaus.
3. Add pareto tracking as soon as judge token cost or latency becomes a constraint.
4. Consider MCTS / evolutionary search or contextual bandits only after the single-pass
   calibrated baseline is in production and instrumented with honest telemetry.
