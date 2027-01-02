# Migration: Unified TOML Recipes, blend-onnx, and hc gate

This guide covers moving per-pack training/gating scripts and custom ensemble wrappers onto
built-in `hc recipe`, `blend-onnx`, and `hc gate` in `hybrid-classifier` 0.4.2+.

## 1. Replace per-pack training scripts with TOML recipes

Packaged recipes ship as real `.toml` files in `src/hybrid_classifier/recipes/builtins/`:

- `cpu-fast` (default): word + char_wb TF-IDF linear classifier with grouped OOF calibration and ONNX export.
- `cpu-distill` (default when `--teacher-oof` is set): teacher OOF -> LinearSVC / ridge-on-teacher-logit / LogReg students + optional calibrated-logit blend with a prior champion.
- `gpu-stack` (requires `pip install 'hybrid-classifier[gpu]'`): 8 GiB-safe frozen concat `bge-base-en-v1.5` + `all-mpnet-base-v2` (cached per split) + native `torch.bfloat16` DeBERTa-v3 (`micro_bs=4`, `grad_accum=4`, `seed=42`), grouped OOF logistic blend, emitting `teacher_oof.json` for `cpu-distill`.
- `veto-recall-1`: conservative false-positive veto with `recall_floor = 1.0` and `worst_fold_recall_floor = 1.0`.

### Folder layout and lookup order

- Pack default run file: `<pack>/recipe.toml`
- Pack custom recipes folder: `<pack>/recipes/<name>.toml`
- Unnamed run (`hc recipe run --train train.jsonl --out out/`):
  1. Uses `./recipe.toml` if present (fails fast if both `./recipe.toml` and `./recipes/recipe.toml` exist with differing contents).
  2. Otherwise falls back to built-in `cpu-distill` when `--teacher-oof` is passed, else `cpu-fast`.
- Named run (`hc recipe run <name_or_path> ...`) resolves in exact order:
  1. Explicit `.toml` path
  2. `--recipes-dir/<name>.toml`
  3. `./recipes/<name>.toml`
  4. Packaged `<name>.toml`

### Scaffolding a tier-2 override recipe

```bash
hc recipe init --from cpu-distill --output recipe.toml --name my-pack-distill
hc recipe show recipe.toml
hc recipe run --train splits/train.jsonl --teacher-oof teacher_oof.json --out out/
```

Recipes are TOML-only, flat (at most 2 levels: `[recipe]`, `[features]`, `[train]`, `[distill]`, `[blend]`, `[gate]`, `[export]`, plus at most one array-of-tables `[[views]]` or `[[members]]`). Omit optional keys rather than setting null. Unknown keys and bad types fail fast with key name and line number before training starts.

Both CLI (`hc recipe run`) and scriptable Python (`hybrid_classifier.recipes.run_recipe(...)`) share the exact same resolver and record the resolved recipe path and `recipe_sha256`.

## 2. Re-export multi-member ensembles as `blend-onnx`

Replace custom Python blend wrappers / pickle ensembles with a declarative tier-3 `blend-onnx` recipe:

```toml
[recipe]
schema_version = "hc.recipe.v1"
name = "my-ensemble"

[train]
kind = "blend_onnx"

[blend]
combine = "logit_weighted_sum" # or "softmax_avg"

[[members]]
onnx = "members/m0.onnx"
sha256 = "<64-hex>"
weight = 0.6
platt_a = 1.0
platt_b = 0.0

[[members]]
onnx = "members/m1.onnx"
sha256 = "<64-hex>"
weight = 0.4
platt_a = 1.0
platt_b = 0.0

[export]
artifact_type = "blend_onnx"
license = "Apache-2.0"
operating_profile = "balanced"
```

Run `hc recipe run my-ensemble.toml --out out/ --sign-key key.pem --key-id <id> --keyring trust-keys.json`.
`hc-runtime` verifies every member's SHA-256 against both `manifest.json` and `blend.json` and runs all members directly through ONNX Runtime with zero pickle and zero Python plugins.

## 3. Replace ad-hoc gating scripts with `hc gate`

### Step A: Freeze OOF-only thresholds (never reads `test.jsonl`)

```bash
hc gate calibrate --oof out/oof_probs.json --gate-spec gate_spec.json --out out/ --json
```

Produces `out/selection.json` and `out/selection.sha256` with `selection_split = "grouped_oof"`, `test_read_during_selection = false`, `allow_judge = false`, and enforced `thr_hr <= thr_bal`.

### Step B: Run one-shot locked-test verification

```bash
hc gate verify \
  --selection out/selection.json \
  --test splits/test.jsonl \
  --train splits/train.jsonl \
  --candidate-probs out/test_probs.json \
  --champion-probs champion/test_probs.json \
  --gate-spec gate_spec.json \
  --sentinel out/test_once.started \
  --bundle out/bundle \
  --allow-unsigned \
  --out out/verdict.json \
  --json
```

`hc gate verify` atomically creates the one-shot sentinel (`O_CREAT | O_EXCL`), verifies locked-test SHA-256 before/after, checks zero train/test overlap, validates `selection_sha256`, compares candidate vs champion on overall/unseen F1/AUC, HR misses/FPR, and zero-LLM %, runs fresh-process `hc-runtime` ONNX parity and bundle hygiene checks, and emits `PROMOTE` or `PAUSED_FOR_DEBUG`.
