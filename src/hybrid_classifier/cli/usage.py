"""self-describing CLI help and error output for hc.

Every hc subcommand --help ends with copy-pasteable examples, the defaults of its
optional flags, and the .toml versus CLI precedence that applies to it. Every usage,
config, and input error is reported as one JSON object on stderr that keeps the
original "error" text and adds the exact valid options plus a concrete example
command, so a caller can fix the invocation on the first retry without a skill.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import difflib
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

CURRENT_ARGV: list[str] = []

CONFIG_EXAMPLE = "examples/hybrid-classifier.toml"
LABELED_EXAMPLE = "examples/rco_concepts.labeled.jsonl"

PRECEDENCE_NOTE = (
    "precedence: values come from the .toml config; CLI flags override the .toml only "
    "where a flag says so."
)
THRESHOLD_PRECEDENCE = (
    "precedence: --threshold-low/--threshold-high override the .toml band (low/high) of the "
    "first --profile, or of the classifier default_profile when --profile is omitted; every "
    "other setting comes from the .toml config."
)
SEARCH_PRECEDENCE = (
    "precedence: --space FILE wins over a [search] table in the --config file, which wins "
    "over the built-in defaults for the classifier; --workers is capped by "
    "runtime.max_workers from the .toml config."
)


@dataclass(frozen=True)
class CommandGuide:
    """help epilog content and a working example invocation for one hc command."""

    example: str
    examples: tuple[str, ...] = ()
    defaults: tuple[str, ...] = ()
    precedence: str = PRECEDENCE_NOTE
    notes: tuple[str, ...] = field(default_factory=tuple)


def _cfg(command: str) -> str:
    return f"hc {command} --config {CONFIG_EXAMPLE}"


GUIDES: dict[str, CommandGuide] = {
    "hc": CommandGuide(
        example=f"hc validate-config --config {CONFIG_EXAMPLE}",
        examples=(
            f"hc validate-config --config {CONFIG_EXAMPLE}",
            f"hc train --config {CONFIG_EXAMPLE} --classifier rco_concepts --input {LABELED_EXAMPLE}",
            f"hc predict --config {CONFIG_EXAMPLE} --classifier rco_concepts --text 'http api route'",
            f"hc serve --config {CONFIG_EXAMPLE} --port 8765",
        ),
        defaults=("--version prints the installed version.", "every command accepts --format md|json, --md, and --json before or after the subcommand."),
        notes=("run 'hc <command> --help' for examples and defaults of one command.",),
    ),
    "hc validate-config": CommandGuide(
        example=_cfg("validate-config"),
        examples=(_cfg("validate-config"),),
        defaults=("no optional flags; prints valid, classifiers, max_workers, config_hash.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
    ),
    "hc list": CommandGuide(
        example=_cfg("list"),
        examples=(_cfg("list"),),
        defaults=("no optional flags; prints one row per configured classifier.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
    ),
    "hc train": CommandGuide(
        example=f"{_cfg('train')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
        examples=(
            f"{_cfg('train')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
            f"{_cfg('train')} --classifier rco_concepts --input {LABELED_EXAMPLE} --calibrate-bands",
        ),
        defaults=("--calibrate-bands is off unless given.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
    ),
    "hc classify": CommandGuide(
        example=f"{_cfg('classify')} --classifier rco_concepts --text 'http api route'",
        examples=(
            f"{_cfg('classify')} --classifier rco_concepts --text 'http api route'",
            f"{_cfg('classify')} --classifier rco_concepts --input {LABELED_EXAMPLE} "
            "--profile recall --profile precision",
            f"{_cfg('classify')} --classifier rco_concepts --text 'http api route' "
            "--daemon-url http://127.0.0.1:8765",
        ),
        defaults=(
            "--profile defaults to the classifier default_profile from the .toml.",
            "--daemon-url defaults to in-process scoring.",
            "--no-judge is off unless given.",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",
        ),
        precedence=THRESHOLD_PRECEDENCE,
        notes=("give exactly one input source: --text, --left with --right, or --input.",),
    ),
    "hc predict": CommandGuide(
        example=f"{_cfg('predict')} --classifier rco_concepts --text 'http api route'",
        examples=(
            f"{_cfg('predict')} --classifier rco_concepts --text 'http api route'",
            f"{_cfg('predict')} --classifier rco_concepts --input {LABELED_EXAMPLE} "
            "--profile recall --profile precision",
            f"{_cfg('predict')} --classifier rco_concepts --text 'http api route' "
            "--threshold-low 0.3 --threshold-high 0.6",
        ),
        defaults=(
            "--profile defaults to the classifier default_profile from the .toml.",
            "--daemon-url defaults to in-process scoring.",
            "--no-judge is off unless given.",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",
        ),
        precedence=THRESHOLD_PRECEDENCE,
        notes=("give exactly one input source: --text, --left with --right, or --input.",),
    ),
    "hc eval": CommandGuide(
        example=f"{_cfg('eval')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
        examples=(
            f"{_cfg('eval')} --classifier rco_concepts --input {LABELED_EXAMPLE} --profile precision",
        ),
        defaults=("--profile defaults to every active profile of the classifier.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
    ),
    "hc monitor": CommandGuide(
        example="hc monitor --no-gpu",
        examples=("hc monitor --no-gpu", "hc monitor --stage train --classifier rco_concepts"),
        defaults=("--stage defaults to cli.", "--classifier defaults to none.", "GPU probe is on unless --no-gpu.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
        precedence="precedence: hc monitor reads no .toml config.",
    ),
    "hc serve": CommandGuide(
        example=f"{_cfg('serve')} --host 127.0.0.1 --port 8765",
        examples=(
            f"{_cfg('serve')} --host 127.0.0.1 --port 8765",
            "curl http://127.0.0.1:8765/health",
            "open http://127.0.0.1:8765/dashboard in a browser",
        ),
        defaults=("--host defaults to 127.0.0.1.", "--port defaults to 8765 (0 picks a free port).", "the ready line defaults to compact JSON; --md prints it as markdown."),
        notes=(
            "routes: GET /health, GET /metrics, GET /models, POST /classify, GET /dashboard, "
            "GET /api/dashboard/summary, GET /api/dashboard/runs, GET /api/dashboard/resources.",
        ),
    ),
    "hc loop": CommandGuide(
        example=f"{_cfg('loop run')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
        examples=(
            f"{_cfg('loop run')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
            f"{_cfg('loop rollback')} --classifier rco_concepts",
        ),
        defaults=("subcommands: run, rollback, derivatives, gate, profiles.",),
    ),
    "hc loop run": CommandGuide(
        example=f"{_cfg('loop run')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
        examples=(
            f"{_cfg('loop run')} --classifier rco_concepts --input {LABELED_EXAMPLE}",
            f"{_cfg('loop run')} --classifier rco_concepts --input {LABELED_EXAMPLE} "
            "--trainer prototype --heldout heldout.jsonl",
        ),
        defaults=(
            "--trainer defaults to linear_logistic (choices: linear_logistic, prototype).",
            "--heldout-fraction defaults to 0.25.",
            "--seed defaults to 0.",
            "--heldout defaults to a group split of --input.",
            "--val-fraction defaults to 0.0; set > 0 or pass --val for a 3-way train/val/test split.",
            "--calibration defaults to config calibration.method (none; choices: none, temperature, platt, isotonic).",
            "--top-misses defaults to 0.",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",
        ),
    ),
    "hc loop rollback": CommandGuide(
        example=f"{_cfg('loop rollback')} --classifier rco_concepts",
        examples=(
            f"{_cfg('loop rollback')} --classifier rco_concepts",
            f"{_cfg('loop rollback')} --classifier rco_concepts --to-version v0001",
        ),
        defaults=("--to-version defaults to the previously promoted version.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
    ),
    "hc loop derivatives": CommandGuide(
        example="hc loop derivatives --input cycle-history.json",
        examples=(
            "hc loop derivatives --input cycle-history.json",
            "hc loop derivatives --input cycle-history.jsonl --allow-split-drift",
        ),
        defaults=(
            "--eps-hours defaults to 1e-6.",
            "--allow-split-drift is off unless given.",
            "--no-sort is off unless given (history is sorted by ascending cycle).",
        ),
        precedence="precedence: hc loop derivatives reads no .toml config.",
    ),
    "hc loop gate": CommandGuide(
        example="hc loop gate --input cycle-history.json --target-metric 0.85",
        examples=(
            "hc loop gate --input cycle-history.json --target-metric 0.85",
            "hc loop gate --input cycle-history.json --target-metric 0.85 --max-flat-cycles 2",
        ),
        defaults=(
            "--min-delta defaults to 0.0.",
            "--min-class-support defaults to 5.",
            "--max-flat-cycles defaults to 1 (single flat cycle pauses for debug).",
            "--webhook-auth-mode defaults to bearer.",
        ),
        precedence="precedence: hc loop gate reads no .toml config.",
    ),
    "hc loop profiles": CommandGuide(
        example="hc loop profiles --input calibrated-scores.jsonl",
        examples=(
            "hc loop profiles --input calibrated-scores.jsonl",
            "hc loop profiles --input calibrated-scores.jsonl --profile recall",
        ),
        defaults=(
            "--config-profile defaults to balanced.",
            "--profile defaults to none (overrides --config-profile when given).",
        ),
        precedence="precedence: --profile overrides --config-profile; hc loop profiles reads no .toml config.",
    ),
    "hc budget": CommandGuide(
        example=f"{_cfg('budget status')} --classifier rco_concepts",
        examples=(f"{_cfg('budget status')} --classifier rco_concepts",),
        defaults=("subcommands: status.",),
    ),
    "hc budget status": CommandGuide(
        example=f"{_cfg('budget status')} --classifier rco_concepts",
        examples=(
            f"{_cfg('budget status')} --classifier rco_concepts",
            f"{_cfg('budget status')} --classifier rco_concepts --expire",
        ),
        defaults=("--expire is off unless given.", "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",),
    ),
    "hc wave-verify": CommandGuide(
        example=(
            "hc wave-verify --loop mill_topics --ledger /tmp/ledger.json "
            "--split-hash data/split.jsonl=0b5ab2d74eb372b4 --collate-input bundles/wave1.json"
        ),
        examples=(
            "hc wave-verify --loop mill_topics --ledger ledger.json --hashes-file locks.json --collate-input bundles/wave1.json",
            "hc wave-verify --loop mill_topics --ledger ledger.json --split-hash split.jsonl=0b5ab2d74eb372b4 --update-json @update.json",
        ),
        defaults=(
            "verifies split and baseline sha256 hashes (exact 64-hex or 8+ hex prefix), runs hc collate, atomically updates one loop key in ledger.json, and regenerates ledger.md.",
            "output defaults to compact JSON; pass --md for markdown; exits nonzero (2) with code=hash_mismatch on any mismatch.",
        ),
        precedence="precedence: --split-hash and --baseline-hash flags override keys from --hashes-file.",
    ),
    "hc collate": CommandGuide(
        example="hc collate --input workstation.json --input cloud.json --output merged.json",
        examples=(
            "hc collate --input workstation.json --input cloud.json --output merged.json",
            "hc collate --wave-manifest waves/wave-0001/wave_manifest.json --json-out waves/wave-0001/collate_summary.json --slice-gate gold:micro_f1:0.0 --slice-gate llm_judge:micro_f1:-0.02",
        ),
        defaults=(
            "--output defaults to stdout.",
            "--format defaults to md (choices: md, markdown, json); markdown renders leaderboard, complementarity, and top misses.",
            "--wave-manifest runs the two-loop collate barrier: quorum, quarantine, frozen-validation recalibration, and deterministic drift gates.",
            "--strict-quorum defaults to true; a missing expected shard is an explicit failure. Use --no-strict-quorum to allow quorum_min_shards.",
            "lineage join checks admitted shards only; failed and quarantined shards are excluded, and an admitted shard with missing or mismatched lineage fails.",
            "--shadow-only records verdict shadow_only and never promotes. --require-reload-zero fails closed unless reloaded scores match recorded frozen-validation scores.",
            "--slice-gate NAME:METRIC:MIN_DELTA is repeatable. --calibration-method is none, temperature, or platt (default temperature), fitted on the frozen validation split only.",
        ),
        precedence="precedence: hc collate reads no .toml config.",
    ),
    "hc mcp": CommandGuide(
        example="hc mcp",
        examples=(
            "hc mcp",
            'printf \'%s\\n\' \'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\' | hc mcp',
        ),
        defaults=(
            "when to use: let an MCP client (agent host) call hc tools over stdio; "
            "for a shell or script, call the hc commands directly instead.",
            "no flags; reads newline-delimited JSON-RPC 2.0 requests on stdin until EOF.",
            "tools: hc_classify, hc_search, hc_loop, hc_collate, hc_status, hc_loop_derivatives, hc_loop_gate, hc_loop_profiles.",
        ),
        precedence="precedence: hc mcp reads no .toml config; each tool call names its own config.",
        notes=(
            "output: one JSON-RPC response per line on stdout; diagnostics go to stderr. "
            "a failed tool call returns isError true with the CLI JSON error and example_arguments.",
        ),
    ),
    "hc search": CommandGuide(
        example=(
            f"{_cfg('search')} --classifier rco_concepts --input {LABELED_EXAMPLE} "
            "--trials 8 --workers 2 --out-bundle trials.json"
        ),
        examples=(
            f"{_cfg('search')} --classifier rco_concepts --input {LABELED_EXAMPLE} "
            "--trials 8 --workers 2 --out-bundle trials.json",
            f"{_cfg('search')} --classifier rco_concepts --input {LABELED_EXAMPLE} "
            "--strategy halving --space space.toml",
        ),
        defaults=(
            "--strategy defaults to monte_carlo (choices: monte_carlo, halving, grid, hyperband, bayesian, evolutionary, bandit, local_search).",
            "--trials defaults to 8.",
            "--workers defaults to 2.",
            "--seed defaults to 0.",
            "--heldout-fraction defaults to 0.25.",
            "--val-fraction defaults to 0.0; set > 0 or pass --val for a 3-way train/val/test split.",
            "--calibration defaults to config calibration.method (none; choices: none, temperature, platt, isotonic).",
            "--top-misses defaults to 0.",
            "--host-class defaults to workstation.",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",
        ),
        precedence=SEARCH_PRECEDENCE,
    ),
    "hc export": CommandGuide(
        example="hc export --classifier rco_concepts --output dist/rco-bundle --target cpu",
        examples=(
            "hc export --classifier rco_concepts --output dist/rco-bundle --target cpu",
            "hc export --artifact artifacts/rco_concepts/v0001 --output dist/rco-bundle --signing-key creator.key --key-id creator-2026",
            "hc export --classifier rco_concepts --output dist/rco-bundle --target both --json",
        ),
        defaults=(
            "--target defaults to cpu; both writes one dual bundle only when cpu and gpu parity agree within --eps, else <output>-cpu and <output>-gpu siblings.",
            "--artifact-dir defaults to artifacts; --version defaults to the current promoted version.",
            "--license-id defaults to LicenseRef-unspecified (creator license, separate from the hc license).",
            "without --signing-key the bundle is unsigned; hc bundle verify rejects unsigned bundles unless --allow-unsigned.",
            "exit codes: 0 exported, 2 usage or export error.",
        ),
        precedence="precedence: hc export reads no .toml config; every setting comes from its flags.",
    ),
    "hc bundle": CommandGuide(
        example="hc bundle verify dist/rco-bundle --pubkey-file trust-keys.json",
        examples=(
            "hc bundle verify dist/rco-bundle --pubkey-file trust-keys.json",
            "hc bundle gate --bundle dist/rco-bundle --keyring trust-keys.json --input rows.jsonl",
            "hc bundle serve dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766",
        ),
        defaults=(
            "actions: verify, parity, score, gate, serve.",
            "unsigned bundles are rejected unless --allow-unsigned.",
            "keyring entries may set status active|deprecated|revoked and not_after (UTC); revoked or expired keys fail closed, deprecated keys verify with a warnings entry.",
            "manifest feature_schema[] enforces ordered named features; missing, extra, or wrong-type features exit 4.",
            "manifest min_runner_version fails closed (exit 3) when this runner is older or the value is malformed.",
        ),
    ),
    "hc bundle verify": CommandGuide(
        example="hc bundle verify dist/rco-bundle --pubkey-file trust-keys.json",
        examples=(
            "hc bundle verify dist/rco-bundle --pubkey-file trust-keys.json",
            "hc bundle verify dist/rco-bundle --allow-unsigned --json",
        ),
        defaults=("signatures are verified against --pubkey-file/--keyring before any model file is read.", "exit codes: 0 pass, 1 fail, 2 usage or input error."),
    ),
    "hc bundle parity": CommandGuide(
        example="hc bundle parity dist/rco-bundle --pubkey-file trust-keys.json --eps 1e-5",
        examples=(
            "hc bundle parity dist/rco-bundle --pubkey-file trust-keys.json --eps 1e-5",
            "hc bundle parity dist/rco-bundle --allow-unsigned --runtime blas_linear",
        ),
        defaults=("--eps defaults to 1e-5.", "--require-provider defaults to cpu and overrides manifest runtime_hint.", "exit codes: 0 pass, 1 fail, 2 usage or verification error."),
    ),
    "hc bundle score": CommandGuide(
        example="hc bundle score dist/rco-bundle --pubkey-file trust-keys.json --features '[0.1, 0.2]' --format json",
        examples=(
            "hc bundle score dist/rco-bundle --pubkey-file trust-keys.json --features '[0.1, 0.2]' --format json",
            "hc bundle score dist/rco-bundle --allow-unsigned --input rows.jsonl --profile balanced --format jsonl",
        ),
        defaults=(
            "--profile defaults to balanced.",
            "--format accepts md (default), json, or jsonl.",
            "exit codes: 0 accept, 1 reject, 2 gray, 3 verification/signature/trust/schema error, 4 runtime/input/usage error.",
        ),
    ),
    "hc bundle gate": CommandGuide(
        example="hc bundle gate --bundle dist/rco-bundle --keyring trust-keys.json --input rows.jsonl --profile precision",
        examples=(
            "hc bundle gate --bundle dist/rco-bundle --keyring trust-keys.json --input rows.jsonl --profile precision",
            "hc bundle gate dist/rco-bundle --allow-unsigned --features '[0.1, 0.2]' --fail-on-gray --format json",
        ),
        defaults=(
            "--profile defaults to balanced (recall|balanced|precision); --require-provider defaults to cpu.",
            "--format accepts md (default), json, or jsonl; --gray-exit-code defaults to 2 (--fail-on-gray sets 1).",
            "exit codes: 0 accept, 1 reject, 2 gray, 3 verification/signature/trust/schema error, 4 runtime/input/usage error.",
        ),
    ),
    "hc bundle serve": CommandGuide(
        example="hc bundle serve dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766",
        examples=(
            "hc bundle serve dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766",
            "hc bundle serve --bundle dist/rco-bundle --allow-unsigned --reload-token secret --webhook-url http://127.0.0.1:9000/hook",
        ),
        defaults=(
            "binds strictly to 127.0.0.1:8766 by default; non-loopback hosts require --allow-non-local.",
            "endpoints: GET /health, GET /info, POST /score (max 1 MiB body), POST /reload (atomic swap with rollback).",
            "webhooks redact raw input by default (--webhook-redact-input) and drop newest when the bounded queue is full.",
            "--webhook-dead-letter PATH appends redacted JSONL records for dropped or failed webhook deliveries.",
        ),
    ),
    "hc export-onnx": CommandGuide(
        example="hc export-onnx --model BAAI/bge-small-en-v1.5 --output models/bge-small-onnx",
        examples=(
            "hc export-onnx --model BAAI/bge-small-en-v1.5 --output models/bge-small-onnx",
            "hc export-onnx --model BAAI/bge-base-en-v1.5 --output models/bge-base-onnx --quantize int8",
        ),
        defaults=(
            "--quantize defaults to fp32 (matches PyTorch decisions); int8 also writes model.int8.onnx.",
            "--pooling defaults to auto (sentence-transformers 1_Pooling config, else mean).",
            "--allow-download is off unless given (local files only).",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",
        ),
        precedence="precedence: hc export-onnx reads no .toml config; every setting comes from its flags.",
        notes=(
            "needs torch, transformers, and onnx to export; the exported directory is loaded by the onnx extra (pip install 'hybrid-classifier[onnx]').",
            "use the ONNX backend for cold one-shot CLI inference; keep PyTorch or GPU for a warm hc serve and bulk batches.",
        ),
    ),
    "hc telemetry": CommandGuide(
        example="hc telemetry eval --input telemetry.jsonl --baseline-routing 0.7,0.2,0.1",
        examples=(
            "hc telemetry eval --input telemetry.jsonl --baseline-routing 0.7,0.2,0.1",
            "hc telemetry eval --input telemetry.jsonl --max-error-rate 0.02 --max-p95-ms 25 --format json",
        ),
        defaults=(
            "subcommands: eval.",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON.",
        ),
        precedence="precedence: hc telemetry reads no .toml config; every setting comes from its flags.",
    ),
    "hc telemetry eval": CommandGuide(
        example="hc telemetry eval --input telemetry.jsonl --baseline-routing 0.7,0.2,0.1",
        examples=(
            "hc telemetry eval --input telemetry.jsonl --baseline-routing 0.7,0.2,0.1 --max-routing-drift 0.15",
            "hc telemetry eval --input telemetry.jsonl --max-error-rate 0.05 --max-p95-ms 50 --shadow-bundle shadow_bundle --shadow-keyring keyring.json --format json",
        ),
        defaults=(
            "--max-routing-drift defaults to 0.15.",
            "--max-error-rate defaults to 0.05.",
            "--max-corrupt-lines defaults to 0 (fails closed on corrupt JSONL).",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON.",
        ),
        precedence="precedence: hc telemetry eval reads no .toml config; every setting comes from its flags.",
        notes=(
            "hard alerts are 100% deterministic and never use ML; optional --shadow-bundle runs fail-open and never overrides alerts or exit codes.",
        ),
    ),
    "hc bundle service-template": CommandGuide(
        example="hc bundle service-template --platform systemd --bundle /opt/hc/bundle --keyring /etc/hc/keyring.json",
        examples=(
            "hc bundle service-template --platform systemd --bundle /opt/hc/bundle --keyring /etc/hc/keyring.json --output hc-artifactd.service",
            "hc bundle service-template --platform launchd --bundle /opt/hc/bundle --keyring /etc/hc/keyring.json --format json",
            "hc bundle service-template --platform windows --bundle C:/hc/bundle --keyring C:/hc/keyring.json --output hc-artifactd.task.xml",
        ),
        defaults=(
            "--host defaults to 127.0.0.1 (non-loopback requires --allow-non-local).",
            "--port defaults to 8765.",
            "--service-name defaults to hc-artifactd.",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON.",
        ),
        precedence="precedence: hc bundle service-template reads no .toml config; every setting comes from its flags.",
        notes=(
            "never embeds plaintext secrets; pass reload/webhook secrets via systemd EnvironmentFile or OS environment variables.",
        ),
    ),
    "hc augment": CommandGuide(
        example=(
            f"{_cfg('augment')} --classifier rco_concepts "
            "--confusion-pair auth:session --dry-run"
        ),
        examples=(
            f"{_cfg('augment')} --classifier rco_concepts "
            "--confusion-pair auth:session --dry-run",
            f"{_cfg('augment')} --classifier rco_concepts "
            f"--weak-class auth --train {LABELED_EXAMPLE} --kind hard_negative "
            "--kind boundary --count 3 --output synthetic.train.jsonl --dry-run",
        ),
        defaults=(
            "--kind defaults to hard_negative (choices: hard_negative, paraphrase, boundary).",
            "--count defaults to 3 examples per target and kind.",
            "--seed defaults to 0.",
            "--dry-run is off unless given (live mode uses the classifier [judge] endpoint and model).",
            "output defaults to compact markdown; --json (or --format json) prints compact one-line JSON with the same keys.",
        ),
        notes=(
            "every generated row is tagged source=synthetic_hard_negative, verified=false, "
            "and split_policy=train_only; synthetic rows are rejected from eval/test splits.",
        ),
    ),
}


def guide_for(prog: str) -> CommandGuide:
    return GUIDES.get(prog, GUIDES["hc"])


def render_epilog(prog: str) -> str:
    guide = guide_for(prog)
    lines = ["examples:"]
    lines.extend(f"  {ex}" for ex in guide.examples or (guide.example,))
    if guide.defaults:
        lines.append("defaults:")
        lines.extend(f"  {d}" for d in guide.defaults)
    lines.append(guide.precedence)
    lines.extend(guide.notes)
    lines.append("errors: failures print one JSON object on stderr with the valid options and an example fix.")
    return "\n".join(lines) + "\n"


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """keeps epilog examples on separate lines and lists subcommands in definition order."""


_INVALID_CHOICE = re.compile(r"argument (?P<arg>[^:]+): invalid choice: '(?P<bad>.*)' \(choose from (?P<choices>.*)\)")
_REQUIRED = re.compile(r"the following arguments are required: (?P<args>.*)")
_UNRECOGNIZED = re.compile(r"unrecognized arguments: (?P<args>.*)")
_BAD_VALUE = re.compile(r"argument (?P<arg>[^:]+): invalid (?P<type>\w+) value: '(?P<bad>.*)'")


def _choices_from(text: str) -> list[str]:
    # Python 3.10 and 3.11 quote each choice in invalid-choice messages; 3.12+ does not.
    return [c.strip().strip("'") for c in text.split(",") if c.strip()]


class SelfDescribingParser(argparse.ArgumentParser):
    """argument parser whose usage errors are JSON with valid options and an example fix."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("formatter_class", HelpFormatter)
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> Any:  # type: ignore[override]
        payload = usage_error_payload(self, message)
        sys.stderr.write(json.dumps(payload, sort_keys=True) + "\n")
        raise SystemExit(2)


def _option_strings(parser: argparse.ArgumentParser) -> list[str]:
    out: list[str] = []
    for action in parser._actions:
        out.extend(action.option_strings)
    return out


def _parser_for_prog(parser: argparse.ArgumentParser, prog: str) -> argparse.ArgumentParser | None:
    if parser.prog == prog:
        return parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                found = _parser_for_prog(sub, prog)
                if found is not None:
                    return found
    return None


def _subcommands(parser: argparse.ArgumentParser) -> list[str]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return list(action.choices.keys())
    return []


def usage_error_payload(parser: argparse.ArgumentParser, message: str) -> dict[str, Any]:
    prog = parser.prog
    if prog == "hc":
        # the top-level parser reports unrecognized options of a subcommand, so
        # recover the subcommand from argv to point at its options and example.
        from_argv = _command_from_argv(CURRENT_ARGV)
        if from_argv in GUIDES:
            prog = from_argv
    guide = guide_for(prog)
    payload: dict[str, Any] = {
        "error": message,
        "kind": "usage",
        "command": prog,
        "example": guide.example,
        "help": f"{prog} --help",
    }
    subs = _subcommands(parser)
    match = _INVALID_CHOICE.search(message)
    if match:
        choices = _choices_from(match.group("choices"))
        arg = match.group("arg")
        payload["argument"] = arg
        payload["valid_options"] = choices
        close = difflib.get_close_matches(match.group("bad"), choices, n=1)
        if arg in ("command", "loop_command", "budget_command") and close:
            payload["example"] = guide_for(f"{prog} {close[0]}").example if prog != "hc" or close else guide.example
            if prog == "hc":
                payload["example"] = guide_for(close[0]).example
        elif close:
            payload["example"] = f"{guide.example} {arg} {close[0]}" if arg not in guide.example else guide.example
        return payload
    match = _REQUIRED.search(message)
    if match:
        missing = [a.strip() for a in match.group("args").split(",")]
        payload["missing"] = missing
        if subs and any(m in ("command", "loop_command", "budget_command") for m in missing):
            payload["valid_options"] = subs
        else:
            payload["required_options"] = missing
        return payload
    match = _UNRECOGNIZED.search(message)
    if match:
        bad = match.group("args").split()
        options = _option_strings(parser)
        payload["unrecognized"] = bad
        payload["valid_options"] = options
        sub = _parser_for_prog(parser, prog)
        if sub is not None and sub is not parser:
            payload["valid_options"] = _option_strings(sub)
            options = payload["valid_options"]
        hints = {}
        for token in bad:
            close = difflib.get_close_matches(token.split("=")[0], options, n=1)
            if close:
                hints[token] = close[0]
        if hints:
            payload["did_you_mean"] = hints
        return payload
    match = _BAD_VALUE.search(message)
    if match:
        payload["argument"] = match.group("arg")
        payload["expected_type"] = match.group("type")
        return payload
    if subs:
        payload["valid_options"] = subs
    else:
        payload["valid_options"] = _option_strings(parser)
    return payload


def _argv_value(argv: Sequence[str], flag: str) -> str | None:
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def _command_from_argv(argv: Sequence[str]) -> str:
    words: list[str] = []
    for token in argv:
        if token.startswith("-"):
            break
        words.append(token)
        if len(words) == 1 and words[0] not in ("loop", "budget", "bundle", "telemetry"):
            break
        if len(words) == 2:
            break
    return " ".join(["hc", *words])


def _config_names(config_path: str | None) -> tuple[dict[str, list[str]], dict[str, str]]:
    """classifier names to profile names, plus classifier tasks, from the config if it loads."""
    if not config_path or not Path(config_path).is_file():
        return {}, {}
    try:
        from hybrid_classifier.config.loader import load_config

        cfg = load_config(config_path)
    except Exception:
        return {}, {}
    profiles = {name: sorted(spec.profiles.keys()) for name, spec in cfg.classifiers.items()}
    tasks = {name: spec.task for name, spec in cfg.classifiers.items()}
    return profiles, tasks


def enrich_error(payload: dict[str, Any], argv: Sequence[str]) -> dict[str, Any]:
    """add valid options, an example fix, and a help pointer to a runtime CLI error."""
    out = dict(payload)
    message = str(out.get("error", ""))
    folded = message.casefold()
    command = _command_from_argv(argv)
    guide = guide_for(command)
    config_path = _argv_value(argv, "--config")
    profiles, tasks = _config_names(config_path)
    out.setdefault("kind", "runtime")
    out.setdefault("command", command)
    out.setdefault("example", guide.example)
    out.setdefault("help", f"{command} --help")

    if folded.startswith("unknown classifier"):
        out["kind"] = "unknown_classifier"
        if profiles:
            out["valid_options"] = sorted(profiles)
            bad = _quoted(message)
            close = difflib.get_close_matches(bad, sorted(profiles), n=1) if bad else []
            in_example = _flag_in(guide.example, "--classifier")
            if close:
                pick = close[0]
            elif in_example in profiles:
                pick = in_example
            else:
                pick = sorted(profiles)[0]
            out["example"] = _replace_flag(guide.example, "--classifier", pick)
    elif folded.startswith("unknown profile"):
        out["kind"] = "unknown_profile"
        classifier = _argv_value(argv, "--classifier")
        names = profiles.get(classifier or "", [])
        if names:
            out["valid_options"] = names
            out["example"] = f"{guide.example} --profile {names[0]}"
    elif "no such file or directory" in folded or isinstance(out.get("_missing"), str):
        out["kind"] = "missing_file"
        missing = _missing_path(message)
        if missing is not None:
            out["missing_path"] = missing
        if config_path and missing == config_path:
            out["example"] = guide.example
            out["hint"] = f"--config must name an existing .toml file, for example {CONFIG_EXAMPLE}"
        else:
            out["hint"] = "check the path; relative paths resolve from the current working directory"
    elif "expected" in folded and "preset" in folded:
        out["kind"] = "config"
        out["valid_options"] = ["recall", "balanced", "precision"]
    elif "calibration" in folded and ("unknown" in folded or "choose one of" in folded):
        out["kind"] = "config"
        out["valid_options"] = ["none", "temperature", "platt", "isotonic"]
    elif command != "hc collate" and (
        "toml" in folded or "invalid value" in folded or "expected" in folded
    ):
        # hc collate reads no .toml config, so its corrupt-line errors (for example
        # "expected JSON object per line", or an input path containing "toml")
        # keep the hc collate example and help.
        out["kind"] = "config"
        out["example"] = f"hc validate-config --config {config_path or CONFIG_EXAMPLE}"
        out["help"] = "hc validate-config --help"
    elif "requires --text" in folded:
        out["kind"] = "usage"
        out["valid_options"] = ["--text", "--left and --right", "--input"]
    elif "not supported with --daemon-url" in folded:
        out["kind"] = "usage"
        out["hint"] = "drop --daemon-url to apply CLI threshold overrides in-process, or drop the threshold flags"
    elif "does not support task" in folded or "supported tasks" in folded:
        out["kind"] = "unsupported_task"
        if tasks:
            out["classifier_tasks"] = tasks
    elif "cannot bind" in folded or "port must be" in folded:
        out["kind"] = "bind"
        out["valid_options"] = {"port": "0-65535 (0 picks a free port)"}
        out["example"] = f"{_cfg('serve')} --port 0"
    if "task" not in out and tasks:
        classifier = _argv_value(argv, "--classifier")
        if classifier in tasks:
            out["task"] = tasks[classifier]
    out.pop("_missing", None)
    return out


def _quoted(message: str) -> str:
    match = re.search(r"'([^']*)'", message)
    return match.group(1) if match else ""


def _missing_path(message: str) -> str | None:
    match = re.search(r"No such file or directory: '([^']*)'", message)
    return match.group(1) if match else None


def _flag_in(example: str, flag: str) -> str:
    parts = example.split()
    if flag in parts and parts.index(flag) + 1 < len(parts):
        return parts[parts.index(flag) + 1]
    return ""


def _replace_flag(example: str, flag: str, value: str) -> str:
    pattern = re.compile(re.escape(flag) + r" \S+")
    if pattern.search(example):
        return pattern.sub(f"{flag} {value}", example)
    return f"{example} {flag} {value}"


def emit_error(payload: dict[str, Any], argv: Sequence[str]) -> None:
    """print one enriched JSON error object on stderr."""
    print(json.dumps(enrich_error(payload, argv), sort_keys=True), file=sys.stderr)


def apply_guides(parser: argparse.ArgumentParser) -> None:
    """attach the examples/defaults/precedence epilog to a parser and all its subparsers."""
    parser.epilog = render_epilog(parser.prog)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                apply_guides(sub)
