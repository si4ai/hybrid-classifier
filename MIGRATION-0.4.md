# Migration Guide: 0.3.x -> 0.4.0

`hybrid-classifier` (`hc`) 0.4.0 consolidates training, bundle export, and ledger operations into a 3-command workflow (`hc train`, `hc export`, `hc ledger`) alongside inference (`hc predict`, `hc classify`, `hc bundle`, `hc serve`, `hc mcp`, `hc-runtime`).

In line with 0.x alpha CLI policy, removed 0.3.x subcommands have **no backward-compatibility aliases**. Update scripts and CI jobs using the mapping below.

## Removed commands -> 0.4.0 replacements

| Removed 0.3.x command | 0.4.0 replacement | Notes |
| --- | --- | --- |
| `hc validate-config` | `hc train --dry-run` / config load validation | Config validation runs automatically before every `hc train` or `hc predict` call. |
| `hc list` | `hc ledger status --ledger <ledger.json>` | Shows champions, CPU fallback, `rollout_state`, blockers, 6-field stat block, and host headroom. |
| `hc eval` | `hc train` (held-out eval) or `hc ledger eval-suite --suite <manifest.toml>` | Use `hc ledger eval-suite` for deterministic multi-pack baseline comparisons. |
| `hc monitor` | `hc ledger status --ledger <ledger.json>` | Host CPU/RAM/disk/GPU headroom snapshot is embedded in `hc ledger status` and enforced in `hc ledger run`. |
| `hc loop` (`run`, `rollback`) | `hc train` + `hc ledger run` | autonomous multi-wave loop execution moved to `hc ledger run [--continuous \| --max-waves N]`. |
| `hc loop derivatives` | `hc train` | Derivative/distillation and calibration strategies run inside unified `hc train`. |
| `hc budget` | `hc ledger status` | Judge usage and operational metrics are tracked via ledger stat blocks. |
| `hc collate` | `hc ledger record --collate <path> ...` | merges multi-host wave JSON outputs, checks locked test-split SHA-256, and atomically updates `ledger.json` + `ledger.md`. |
| `hc wave-verify` | `hc ledger record --test-data <path>` | verifies locked test-split SHA-256 hashes and declarative gates fail-closed. |
| `hc search` | `hc train --search` / `hc train` | hyperparameter/recipe search, OOF calibration, and held-out gating are unified in `hc train`. |
| `hc augment` | `hc train` | Data prep, deduplication, and leak-free grouped splitting run inside `hc train --group-by`. |
| `hc export-onnx` | `hc export --format onnx` | unified `hc export` supports `--format linear\|onnx`, `--from-ledger`, and automatic verify/parity. |
| `hc telemetry` | `hc ledger shadow --input <shadow.jsonl>` | Generic shadow-telemetry ingestion and promotion-gate evaluation. |
| legacy `hc train` | unified `hc train` | Now includes leak-free preflight, grouped splits, OOF calibration, distillation, and declarative promotion gates. |

## `hc.toml` schema updates

- **Declarative promotion gates:** configure minimum precision, recall, F1, maximum FPR, maximum gray rate, and latency ceilings directly in TOML or CLI flags; failing any gate marks the wave `paused_for_debug` automatically.
- **Leak-free grouped splitting:** Pass `--group-by <field>` on `hc train` to enforce disjoint train/val/test groups, empty-text filtering, and exact/near-duplicate leakage detection before fitting.
- **Generic hygiene hook:** configure a generic pre-train hygiene command or check in TOML rather than repo-specific scripts.

## Unified `hc export` changes

- `hc export --from-ledger <ledger.json> --classifier <name> --output <dir> [--format linear|onnx]` pulls the verified champion artifact directly from the ledger and refuses to export `paused_for_debug` entries.
- Automatic post-export verification runs by default before exit 0: manifest digest/signature `verify`, static ONNX op allowlist inspection, all-zero/empty-input guard check, and `parity` replay (`>= 20` deterministic fixtures within `--eps`). Any failure exits non-zero with no partial bundle written to `--output`. Pass `--no-verify` only as an explicit opt-out.
- `manifest.json` `stat_block` records truthful held-out test metadata (`label_source`, `eval_split = "test_holdout"`, `n_samples`, `metrics`, `eval_set_digest`) whenever available from the ledger or source artifact manifest, rather than synthetic parity rows.

## `hc-loops-ledger/1` compatibility & autonomous wave driver

- `hc ledger` reads and writes `hc-loops-ledger/1` JSON files atomically (exclusive `0o600` lockfile, `.bak` backup, `0o600` temp file + `os.replace`) and renders deterministic `ledger.md` companions.
- `hc ledger run --ledger <ledger.json> [--continuous | --max-waves N] [--auto-export] [--on-event <cmd|webhook>]` executes eligible packs without an LLM in the loop and invokes `--on-event` **only** on `promotion`, `paused_for_debug`, `resource_throttle`, or `queue_complete`.
- `hc ledger eval-suite --suite <manifest.toml>` runs deterministic regression comparisons over any TOML-declared list of packs (`[[packs]]`), keeping workspace-specific pack lists outside `hc`.
