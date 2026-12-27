"""MCP tools exposed by hc mcp, each an adapter over one existing hc CLI command.

Every tool builds the argv of the matching hc command (hc classify, hc search,
hc loop run, hc collate, hc list plus hc monitor, hc loop derivatives, hc loop
gate, hc loop profiles) and runs it in-process, so the tool result is exactly
the output the CLI prints and the same validation, journal, and error messages
apply. strategy: the tool table maps a tool name to its argv builder and
argument schema.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
import io
import json
import sys
from typing import Any, Callable, Mapping

from hybrid_classifier.actions.webhook import WEBHOOK_AUTH_MODES
from hybrid_classifier.calibration import CALIBRATION_METHODS
from hybrid_classifier.loop.derivatives import PROFILE_ORDER

CONFIG_DESC = "path to the hc TOML config (same as CLI --config)."
CLASSIFIER_DESC = "named classifier from the config (same as CLI --classifier)."
COLLATE_FORMATS = ("json", "markdown")


class ToolArgumentError(ValueError):
    """tool arguments are missing or invalid; the message says how to fix them."""

    def __init__(self, message: str, *, example: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.example = example


@dataclass(frozen=True)
class ToolSpec:
    """one MCP tool: name, description, JSON schema, and argv builder."""

    name: str
    description: str
    input_schema: dict[str, Any]
    build_argv: Callable[[Mapping[str, Any]], list[list[str]]]
    example: dict[str, Any] = field(default_factory=dict)

    def listing(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _require_str(args: Mapping[str, Any], key: str, spec: ToolSpec | None = None) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(
            f"missing or empty string argument {key!r}; pass {key!r} as a non-empty string",
            example=spec.example if spec else None,
        )
    return value


def _require_number(args: Mapping[str, Any], key: str, kind: type) -> Any:
    value = args.get(key)
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolArgumentError(f"missing or invalid numeric argument {key!r}")
    if kind is int and not float(value).is_integer():
        raise ToolArgumentError(f"argument {key!r} must be an integer")
    return kind(value)


def _optional_str(args: Mapping[str, Any], key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"argument {key!r} must be a non-empty string when given")
    return value


def _optional_number(args: Mapping[str, Any], key: str, kind: type) -> Any:
    value = args.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolArgumentError(f"argument {key!r} must be a number")
    if kind is int and not float(value).is_integer():
        raise ToolArgumentError(f"argument {key!r} must be an integer")
    return kind(value)


def _optional_bool(args: Mapping[str, Any], key: str) -> bool:
    value = args.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ToolArgumentError(f"argument {key!r} must be a boolean")
    return value


def _optional_choice(args: Mapping[str, Any], key: str, choices: tuple[str, ...]) -> str | None:
    value = _optional_str(args, key)
    if value is None:
        return None
    if value not in choices:
        raise ToolArgumentError(
            f"argument {key!r} must be one of {list(choices)}, got {value!r}"
        )
    return value


def _append_webhook_argv(argv: list[str], args: Mapping[str, Any]) -> None:
    webhook_url = _optional_str(args, "webhook_url")
    if webhook_url is not None:
        argv += ["--webhook-url", webhook_url]
    webhook_secret_env = _optional_str(args, "webhook_secret_env")
    if webhook_secret_env is not None:
        argv += ["--webhook-secret-env", webhook_secret_env]
    webhook_auth_mode = _optional_choice(args, "webhook_auth_mode", WEBHOOK_AUTH_MODES)
    if webhook_auth_mode is not None:
        argv += ["--webhook-auth-mode", webhook_auth_mode]


def _profiles(args: Mapping[str, Any]) -> list[str]:
    value = args.get("profiles")
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(p, str) and p for p in value):
        return list(value)
    raise ToolArgumentError("argument 'profiles' must be a list of profile names")


def _check_known(args: Mapping[str, Any], spec: ToolSpec) -> None:
    known = set(spec.input_schema["properties"])
    unknown = sorted(set(args) - known)
    if unknown:
        raise ToolArgumentError(
            f"unknown argument(s) {unknown} for {spec.name}; valid arguments: {sorted(known)}",
            example=spec.example,
        )


def _classify_argv(args: Mapping[str, Any]) -> list[list[str]]:
    argv = [
        "classify",
        "--config",
        _require_str(args, "config"),
        "--classifier",
        _require_str(args, "classifier"),
    ]
    text = _optional_str(args, "text")
    path = _optional_str(args, "input")
    left = _optional_str(args, "left")
    right = _optional_str(args, "right")
    if text is not None:
        argv += ["--text", text]
    elif path is not None:
        argv += ["--input", path]
    elif left is not None and right is not None:
        argv += ["--left", left, "--right", right]
    else:
        raise ToolArgumentError(
            "hc_classify needs 'text', 'input' (JSONL path), or both 'left' and 'right' (pairwise)"
        )
    for profile in _profiles(args):
        argv += ["--profile", profile]
    if args.get("no_judge") is True:
        argv.append("--no-judge")
    return [argv]


def _search_argv(args: Mapping[str, Any]) -> list[list[str]]:
    argv = [
        "search",
        "--config",
        _require_str(args, "config"),
        "--classifier",
        _require_str(args, "classifier"),
        "--input",
        _require_str(args, "input"),
    ]
    strategy = _optional_str(args, "strategy")
    if strategy is not None:
        from hybrid_classifier.search.cli import SEARCH_STRATEGIES

        if strategy not in SEARCH_STRATEGIES:
            raise ToolArgumentError(
                f"argument 'strategy' must be one of {list(SEARCH_STRATEGIES)}, got {strategy!r}"
            )
        argv += ["--strategy", strategy]
    calibration = _optional_choice(args, "calibration", CALIBRATION_METHODS)
    if calibration is not None:
        argv += ["--calibration", calibration]
    for key, flag, kind in (
        ("trials", "--trials", int),
        ("workers", "--workers", int),
        ("seed", "--seed", int),
        ("heldout_fraction", "--heldout-fraction", float),
        ("val_fraction", "--val-fraction", float),
        ("top_misses", "--top-misses", int),
    ):
        value = _optional_number(args, key, kind)
        if value is not None:
            argv += [flag, str(value)]
    for key, flag in (
        ("val", "--val"),
        ("heldout", "--heldout"),
        ("profile", "--profile"),
        ("space", "--space"),
        ("env_id", "--env-id"),
        ("host_class", "--host-class"),
        ("out_bundle", "--out-bundle"),
    ):
        value = _optional_str(args, key)
        if value is not None:
            argv += [flag, value]
    _append_webhook_argv(argv, args)
    return [argv]


def _loop_argv(args: Mapping[str, Any]) -> list[list[str]]:
    argv = [
        "loop",
        "run",
        "--config",
        _require_str(args, "config"),
        "--classifier",
        _require_str(args, "classifier"),
        "--input",
        _require_str(args, "input"),
    ]
    trainer = _optional_str(args, "trainer")
    if trainer is not None:
        if trainer not in ("linear_logistic", "prototype"):
            raise ToolArgumentError(
                f"argument 'trainer' must be 'linear_logistic' or 'prototype', got {trainer!r}"
            )
        argv += ["--trainer", trainer]
    calibration = _optional_choice(args, "calibration", CALIBRATION_METHODS)
    if calibration is not None:
        argv += ["--calibration", calibration]
    for key, flag, kind in (
        ("heldout_fraction", "--heldout-fraction", float),
        ("val_fraction", "--val-fraction", float),
        ("seed", "--seed", int),
        ("top_misses", "--top-misses", int),
    ):
        value = _optional_number(args, key, kind)
        if value is not None:
            argv += [flag, str(value)]
    for key, flag in (("val", "--val"), ("heldout", "--heldout")):
        value = _optional_str(args, key)
        if value is not None:
            argv += [flag, value]
    logs = args.get("miner_logs")
    if logs is not None:
        if not isinstance(logs, list) or not all(isinstance(p, str) and p for p in logs):
            raise ToolArgumentError("argument 'miner_logs' must be a list of JSONL paths")
        for path in logs:
            argv += ["--miner-log", path]
    _append_webhook_argv(argv, args)
    return [argv]


def _collate_argv(args: Mapping[str, Any]) -> list[list[str]]:
    inputs = args.get("inputs")
    if isinstance(inputs, str):
        inputs = [inputs]
    if not isinstance(inputs, list) or not inputs or not all(isinstance(p, str) and p for p in inputs):
        raise ToolArgumentError(
            "hc_collate needs 'inputs': a non-empty list of bundle JSON, audit JSONL, or directory paths"
        )
    argv = ["collate"]
    for path in inputs:
        argv += ["--input", path]
    output = _optional_str(args, "output")
    if output is not None:
        argv += ["--output", output]
    fmt = _optional_choice(args, "format", COLLATE_FORMATS)
    if fmt is not None:
        argv += ["--format", fmt]
    return [argv]


def _status_argv(args: Mapping[str, Any]) -> list[list[str]]:
    calls: list[list[str]] = []
    config = _optional_str(args, "config")
    if config is not None:
        calls.append(["list", "--config", config])
    monitor = ["monitor"]
    if args.get("probe_gpu") is False:
        monitor.append("--no-gpu")
    calls.append(monitor)
    return calls


def _loop_derivatives_argv(args: Mapping[str, Any]) -> list[list[str]]:
    argv = ["loop", "derivatives", "--input", _require_str(args, "input")]
    eps_hours = _optional_number(args, "eps_hours", float)
    if eps_hours is not None:
        argv += ["--eps-hours", str(eps_hours)]
    if _optional_bool(args, "allow_split_drift"):
        argv.append("--allow-split-drift")
    if _optional_bool(args, "no_sort"):
        argv.append("--no-sort")
    return [argv]


def _loop_gate_argv(args: Mapping[str, Any]) -> list[list[str]]:
    argv = [
        "loop",
        "gate",
        "--input",
        _require_str(args, "input"),
        "--target-metric",
        str(_require_number(args, "target_metric", float)),
    ]
    for key, flag, kind in (
        ("min_delta", "--min-delta", float),
        ("min_class_support", "--min-class-support", int),
        ("max_flat_cycles", "--max-flat-cycles", int),
        ("max_gray_zone_rate", "--max-gray-zone-rate", float),
        ("eps_hours", "--eps-hours", float),
    ):
        value = _optional_number(args, key, kind)
        if value is not None:
            argv += [flag, str(value)]
    for key, flag in (
        ("shadow_verified", "--shadow-verified"),
        ("exploration_active", "--exploration-active"),
        ("allow_split_drift", "--allow-split-drift"),
        ("no_sort", "--no-sort"),
    ):
        if _optional_bool(args, key):
            argv.append(flag)
    for key, flag in (("classifier", "--classifier"), ("artifact_path", "--artifact-path")):
        value = _optional_str(args, key)
        if value is not None:
            argv += [flag, value]
    _append_webhook_argv(argv, args)
    return [argv]


def _loop_profiles_argv(args: Mapping[str, Any]) -> list[list[str]]:
    argv = ["loop", "profiles", "--input", _require_str(args, "input")]
    cfg_profile = _optional_choice(args, "config_profile", PROFILE_ORDER)
    if cfg_profile is not None:
        argv += ["--config-profile", cfg_profile]
    profile = _optional_choice(args, "profile", PROFILE_ORDER)
    if profile is not None:
        argv += ["--profile", profile]
    labels = args.get("labels")
    if labels is not None:
        if isinstance(labels, str) and labels.strip():
            argv += ["--labels", labels.strip()]
        elif isinstance(labels, list) and all(isinstance(x, str) and x.strip() for x in labels):
            argv += ["--labels", ",".join(x.strip() for x in labels)]
        else:
            raise ToolArgumentError("argument 'labels' must be a list of strings or comma-separated string")
    return [argv]


_WEBHOOK_SCHEMA_PROPS: dict[str, Any] = {
    "webhook_url": {
        "type": "string",
        "description": "optional HTTP webhook endpoint for loop lifecycle notifications (CLI --webhook-url).",
    },
    "webhook_secret_env": {
        "type": "string",
        "description": "environment variable name holding webhook auth secret (CLI --webhook-secret-env).",
    },
    "webhook_auth_mode": {
        "type": "string",
        "enum": list(WEBHOOK_AUTH_MODES),
        "default": "bearer",
        "description": "webhook auth header format (CLI --webhook-auth-mode).",
    },
}


_CLASSIFY = ToolSpec(
    name="hc_classify",
    description=(
        "classify text with one named hc classifier (same as hc classify). Returns the CLI "
        "JSON rows: scores and per-profile accepted_labels, decisions, gray_labels, escalated."
    ),
    input_schema=_schema(
        {
            "config": {"type": "string", "description": CONFIG_DESC},
            "classifier": {"type": "string", "description": CLASSIFIER_DESC},
            "text": {"type": "string", "description": "one inline text to classify."},
            "input": {"type": "string", "description": "JSONL path of items to classify."},
            "left": {"type": "string", "description": "left text for a pairwise classifier."},
            "right": {"type": "string", "description": "right text for a pairwise classifier."},
            "profiles": {
                "type": "array",
                "items": {"type": "string"},
                "description": "profile names; default is the classifier default_profile.",
            },
            "no_judge": {"type": "boolean", "description": "disable outbound judge calls."},
        },
        ["config", "classifier"],
    ),
    build_argv=_classify_argv,
    example={
        "config": "examples/hybrid-classifier.toml",
        "classifier": "rco_concepts",
        "text": "http api route",
    },
)

_SEARCH = ToolSpec(
    name="hc_search",
    description=(
        "Run parallel recipe search for one classifier (same as hc search). Returns the "
        "search report JSON with trials, pareto_frontier, promotion, and resource_snapshot."
    ),
    input_schema=_schema(
        {
            "config": {"type": "string", "description": CONFIG_DESC},
            "classifier": {"type": "string", "description": CLASSIFIER_DESC},
            "input": {"type": "string", "description": "labeled JSONL dataset."},
            "val": {"type": "string", "description": "optional explicit validation JSONL (CLI --val)."},
            "val_fraction": {
                "type": "number",
                "default": 0.0,
                "description": "optional validation fraction carved from train (CLI --val-fraction).",
            },
            "heldout": {"type": "string", "description": "optional disjoint held-out JSONL."},
            "calibration": {
                "type": "string",
                "enum": list(CALIBRATION_METHODS),
                "description": "probability calibration method fitted on val (CLI --calibration).",
            },
            "profile": {
                "type": "string",
                "description": "optional operating profile for ranking and test evaluation (CLI --profile).",
            },
            "top_misses": {
                "type": "integer",
                "default": 0,
                "description": "optional top-k worst misses to dump for the winning recipe (CLI --top-misses).",
            },
            "space": {"type": "string", "description": "optional search space TOML file."},
            "strategy": {
                "type": "string",
                "enum": [
                    "monte_carlo",
                    "halving",
                    "grid",
                    "hyperband",
                    "bayesian",
                    "evolutionary",
                    "bandit",
                    "local_search",
                ],
                "default": "monte_carlo",
            },
            "trials": {"type": "integer", "default": 8},
            "workers": {"type": "integer", "default": 2, "description": "capped by runtime.max_workers."},
            "seed": {"type": "integer", "default": 0},
            "heldout_fraction": {"type": "number", "default": 0.25},
            "env_id": {"type": "string", "description": "non-identifying environment label."},
            "host_class": {"type": "string", "default": "workstation"},
            "out_bundle": {"type": "string", "description": "write an env-stamped trial bundle for hc_collate."},
            **_WEBHOOK_SCHEMA_PROPS,
        },
        ["config", "classifier", "input"],
    ),
    build_argv=_search_argv,
    example={
        "config": "examples/hybrid-classifier.toml",
        "classifier": "rco_concepts",
        "input": "examples/rco_concepts.labeled.jsonl",
        "trials": 8,
    },
)

_LOOP = ToolSpec(
    name="hc_loop",
    description=(
        "Run the five-stage self-improvement loop for one classifier (same as hc loop run): "
        "curate, train, calibrate, evaluate, promote. Returns the loop result JSON with decision."
    ),
    input_schema=_schema(
        {
            "config": {"type": "string", "description": CONFIG_DESC},
            "classifier": {"type": "string", "description": CLASSIFIER_DESC},
            "input": {"type": "string", "description": "labeled JSONL (train pool, or all rows)."},
            "val": {"type": "string", "description": "optional explicit validation JSONL (CLI --val)."},
            "val_fraction": {
                "type": "number",
                "default": 0.0,
                "description": "optional validation fraction carved from train (CLI --val-fraction).",
            },
            "heldout": {"type": "string", "description": "optional disjoint held-out JSONL."},
            "calibration": {
                "type": "string",
                "enum": list(CALIBRATION_METHODS),
                "description": "probability calibration method fitted on val (CLI --calibration).",
            },
            "top_misses": {
                "type": "integer",
                "default": 0,
                "description": "optional top-k worst misses to dump on held-out/test (CLI --top-misses).",
            },
            "trainer": {
                "type": "string",
                "enum": ["linear_logistic", "prototype"],
                "default": "linear_logistic",
            },
            "heldout_fraction": {"type": "number", "default": 0.25},
            "seed": {"type": "integer", "default": 0},
            "miner_logs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "escalation JSONL logs mined into stage 1 (CLI --miner-log).",
            },
            **_WEBHOOK_SCHEMA_PROPS,
        },
        ["config", "classifier", "input"],
    ),
    build_argv=_loop_argv,
    example={
        "config": "examples/hybrid-classifier.toml",
        "classifier": "rco_concepts",
        "input": "examples/rco_concepts.labeled.jsonl",
    },
)

_COLLATE = ToolSpec(
    name="hc_collate",
    description=(
        "Merge multi-environment run bundles and audit JSONL files (same as hc collate), "
        "for example search trial bundles written on cloud GPU hosts. Returns the merged JSON "
        "or Markdown report, including search_summary when search trials are present."
    ),
    input_schema=_schema(
        {
            "inputs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "bundle JSON, audit JSONL, or directory paths.",
            },
            "output": {"type": "string", "description": "optional path to write the merged output."},
            "format": {
                "type": "string",
                "enum": list(COLLATE_FORMATS),
                "default": "json",
                "description": "output format: json or markdown (CLI --format).",
            },
        },
        ["inputs"],
    ),
    build_argv=_collate_argv,
    example={"inputs": ["workstation.json", "cloud.json"]},
)

_STATUS = ToolSpec(
    name="hc_status",
    description=(
        "Report hc status: the installed version, a resource snapshot with the bottleneck "
        "(same as hc monitor), and, when 'config' is given, the configured classifiers with "
        "artifact versions (same as hc list)."
    ),
    input_schema=_schema(
        {
            "config": {"type": "string", "description": "optional TOML config to list classifiers."},
            "probe_gpu": {"type": "boolean", "default": True, "description": "probe nvidia-smi."},
        },
        [],
    ),
    build_argv=_status_argv,
    example={"config": "examples/hybrid-classifier.toml"},
)

_LOOP_DERIVATIVES = ToolSpec(
    name="hc_loop_derivatives",
    description=(
        "compute 1st/2nd cycle derivatives, rate per compute-hour, train-eval gap, and "
        "gray-zone trends from a cycle history JSON or JSONL file (same as hc loop derivatives)."
    ),
    input_schema=_schema(
        {
            "input": {"type": "string", "description": "path to cycle history JSON or JSONL file."},
            "eps_hours": {"type": "number", "default": 1e-6},
            "allow_split_drift": {"type": "boolean", "default": False},
            "no_sort": {"type": "boolean", "default": False},
        },
        ["input"],
    ),
    build_argv=_loop_derivatives_argv,
    example={"input": "cycle-history.json"},
)

_LOOP_GATE = ToolSpec(
    name="hc_loop_gate",
    description=(
        "Evaluate loop readiness and stop-and-debug gate decisions over cycle history "
        "(same as hc loop gate)."
    ),
    input_schema=_schema(
        {
            "input": {"type": "string", "description": "path to cycle history JSON or JSONL file."},
            "target_metric": {"type": "number", "description": "target metric threshold for promotion."},
            "min_delta": {"type": "number", "default": 0.0},
            "min_class_support": {"type": "integer", "default": 5},
            "max_flat_cycles": {"type": "integer", "default": 1},
            "max_gray_zone_rate": {"type": "number"},
            "shadow_verified": {"type": "boolean", "default": False},
            "exploration_active": {"type": "boolean", "default": False},
            "eps_hours": {"type": "number", "default": 1e-6},
            "allow_split_drift": {"type": "boolean", "default": False},
            "no_sort": {"type": "boolean", "default": False},
            "classifier": {"type": "string"},
            "artifact_path": {"type": "string"},
            **_WEBHOOK_SCHEMA_PROPS,
        },
        ["input", "target_metric"],
    ),
    build_argv=_loop_gate_argv,
    example={"input": "cycle-history.json", "target_metric": 0.85},
)

_LOOP_PROFILES = ToolSpec(
    name="hc_loop_profiles",
    description=(
        "Evaluate recall, balanced, and precision profiles simultaneously from one calibrated "
        "score file (same as hc loop profiles)."
    ),
    input_schema=_schema(
        {
            "input": {"type": "string", "description": "path to calibrated score + gold JSON/JSONL file."},
            "config_profile": {"type": "string", "enum": list(PROFILE_ORDER), "default": "balanced"},
            "profile": {"type": "string", "enum": list(PROFILE_ORDER)},
            "labels": {
                "type": "array",
                "items": {"type": "string"},
                "description": "optional label list for multi-label score maps.",
            },
        },
        ["input"],
    ),
    build_argv=_loop_profiles_argv,
    example={"input": "calibrated-scores.jsonl"},
)

TOOLS: tuple[ToolSpec, ...] = (
    _CLASSIFY,
    _SEARCH,
    _LOOP,
    _COLLATE,
    _STATUS,
    _LOOP_DERIVATIVES,
    _LOOP_GATE,
    _LOOP_PROFILES,
)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    """run one hc command in-process with stdout and stderr captured."""
    from hybrid_classifier.cli.main import main

    out, err = io.StringIO(), io.StringIO()
    # MCP tools return JSON, so ask the CLI for JSON explicitly (its default is markdown),
    # unless the caller already chose a format (hc_collate format=markdown).
    from hybrid_classifier.cli.output import explicit_formats

    if not explicit_formats(argv):
        argv = [*argv, "--json"]
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = int(main(argv))
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 2
        except Exception as exc:
            # the CLI lets some failures escape as a traceback (for example classify
            # before any artifact is trained); report them as a tool error instead.
            message = str(exc.args[0]) if exc.args else str(exc)
            hint = {}
            if "fitted or loaded" in message:
                hint = {
                    "hint": "no trained artifact for this classifier; run hc_loop (or hc train) first",
                }
            print(
                json.dumps({"error": f"{type(exc).__name__}: {message}", **hint}),
                file=sys.stderr,
            )
            code = 2
    return code, out.getvalue(), err.getvalue()


def _parse_json(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def _last_json_line(text: str) -> Any:
    for line in reversed(text.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return text.strip() or None


class ToolRegistry:
    """looks up MCP tools by name and runs them."""

    def __init__(self, tools: tuple[ToolSpec, ...] = TOOLS) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def names(self) -> list[str]:
        return list(self._tools)

    def list_tools(self) -> list[dict[str, Any]]:
        return [tool.listing() for tool in self._tools.values()]

    def call(self, name: str, arguments: Mapping[str, Any] | None) -> dict[str, Any]:
        """run one tool and return an MCP tools/call result (isError marks tool failures)."""
        spec = self._tools.get(name)
        if spec is None:
            raise KeyError(name)
        args: Mapping[str, Any] = arguments or {}
        if not isinstance(args, Mapping):
            return _tool_error(spec, {"error": "arguments must be a JSON object"})
        try:
            _check_known(args, spec)
            calls = spec.build_argv(args)
        except ToolArgumentError as exc:
            payload: dict[str, Any] = {"error": str(exc), "kind": "arguments"}
            if exc.example:
                payload["example_arguments"] = exc.example
            return _tool_error(spec, payload)

        if spec.name == "hc_status":
            return self._status(spec, calls)
        code, out, err = _run_cli(calls[0])
        if code != 0:
            error = _last_json_line(err)
            payload = error if isinstance(error, dict) else {"error": error or f"exit code {code}"}
            result = _parse_json(out)
            if result is not None:
                payload = {**payload, "result": result}
            return _tool_error(spec, {**payload, "exit_code": code})
        return _tool_ok(_parse_json(out))

    def _status(self, spec: ToolSpec, calls: list[list[str]]) -> dict[str, Any]:
        from hybrid_classifier import __version__

        payload: dict[str, Any] = {"version": __version__}
        for argv in calls:
            code, out, err = _run_cli(argv)
            if code != 0:
                error = _last_json_line(err)
                return _tool_error(spec, error if isinstance(error, dict) else {"error": error})
            if argv[0] == "list":
                payload["classifiers"] = _parse_json(out)
            else:
                payload["resources"] = _parse_json(out)
        resources = payload.get("resources")
        payload["bottleneck"] = resources.get("bottleneck") if isinstance(resources, dict) else None
        return _tool_ok(payload)


def _tool_ok(result: Any) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(result, indent=2, sort_keys=True)}],
        "structuredContent": result if isinstance(result, dict) else {"result": result},
        "isError": False,
    }


def _tool_error(spec: ToolSpec, payload: dict[str, Any]) -> dict[str, Any]:
    payload = {**payload, "tool": spec.name}
    payload.setdefault("example_arguments", spec.example)
    return {
        "content": [{"type": "text", "text": json.dumps(payload, indent=2, sort_keys=True)}],
        "structuredContent": payload,
        "isError": True,
    }
