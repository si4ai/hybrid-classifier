"""CLI stdout formatting: compact markdown for agents, compact JSON for scripts.

agent-facing commands print compact markdown by default. --format md|markdown|json,
--md and --json select the form on the root parser or on any subcommand parser.
JSON keeps the same keys and schema as before, emitted on one compact line.
errors stay one JSON object on stderr (see usage.emit_error).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping, Sequence, TextIO

MD = "md"
JSON = "json"
FORMAT_CHOICES = ("md", "markdown", "json")
# hc export --format selects the bundle model format, not the stdout format.
BUNDLE_FORMAT_CHOICES = ("auto", "linear", "onnx")

_FORMAT_HELP = (
    "stdout format: md (compact markdown) or json (compact one-line JSON, same keys). "
    "markdown is an alias of md. default: md for agent commands, json for serve."
)
_MD_HELP = "shorthand for --format md."
_JSON_HELP = "shorthand for --format json (use it when a script parses stdout)."


class OutputFormatError(ValueError):
    """conflicting output format flags were given."""


def add_format_flags(parser: argparse.ArgumentParser) -> None:
    """add --format, --md and --json; unset flags stay absent so parsers do not overwrite each other."""
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=FORMAT_CHOICES,
        default=argparse.SUPPRESS,
        help=_FORMAT_HELP,
    )
    parser.add_argument("--md", dest="output_md", action="store_true", default=argparse.SUPPRESS, help=_MD_HELP)
    parser.add_argument(
        "--json", dest="output_json", action="store_true", default=argparse.SUPPRESS, help=_JSON_HELP
    )


def add_format_shorthands(parser: argparse.ArgumentParser) -> None:
    """add --md and --json to a parser that already defines --format (hc collate)."""
    parser.add_argument("--md", dest="output_md", action="store_true", default=argparse.SUPPRESS, help=_MD_HELP)
    parser.add_argument(
        "--json", dest="output_json", action="store_true", default=argparse.SUPPRESS, help=_JSON_HELP
    )


def add_format_flags_everywhere(parser: argparse.ArgumentParser) -> None:
    """add the format flags to the root parser and every subcommand parser, nested ones included.

    hc mcp is skipped: it speaks JSON-RPC 2.0 on stdio and takes no format flags.
    """
    seen: set[int] = set()

    def visit(p: argparse.ArgumentParser) -> None:
        if id(p) in seen:
            return
        seen.add(id(p))
        if p.prog.split()[-1:] == ["mcp"]:
            return
        if any("--format" in action.option_strings for action in p._actions):
            add_format_shorthands(p)
        else:
            add_format_flags(p)
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    visit(sub)

    visit(parser)


def normalize_format(value: str) -> str:
    return MD if value in ("md", "markdown") else value


def explicit_formats(argv: Sequence[str]) -> list[str]:
    """every output format named on the command line, in order, normalized to md or json."""
    found: list[str] = []
    tokens = list(argv)
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            break
        if tok == "--md":
            found.append(MD)
        elif tok == "--json":
            found.append(JSON)
        elif tok == "--format" and idx + 1 < len(tokens):
            if tokens[idx + 1] not in BUNDLE_FORMAT_CHOICES:
                found.append(normalize_format(tokens[idx + 1]))
            idx += 1
        elif tok.startswith("--format="):
            value = tok.split("=", 1)[1]
            if value not in BUNDLE_FORMAT_CHOICES:
                found.append(normalize_format(value))
        idx += 1
    return found


def resolve_output_format(args: argparse.Namespace, argv: Sequence[str]) -> str:
    """the requested format, or the command default (md unless the command sets json)."""
    named = explicit_formats(argv)
    distinct = set(named)
    if len(distinct) > 1:
        raise OutputFormatError(
            "conflicting output format flags: "
            + ", ".join(sorted(distinct))
            + "; pass only one of --format md, --format json, --md, --json"
        )
    if named:
        return named[-1]
    return str(getattr(args, "default_output_format", MD))


def dumps_json(payload: Any) -> str:
    """compact one-line JSON with sorted keys and the original schema."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    text = str(value)
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _is_scalar_list(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and all(_is_scalar(v) for v in value)


def _is_cell(value: Any) -> bool:
    return _is_scalar(value) or _is_scalar_list(value)


def _cell(value: Any) -> str:
    if _is_scalar_list(value):
        return ", ".join(_scalar(v) for v in value) if value else "none"
    return _scalar(value)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any] | None:
    """flatten nested dicts into dotted keys; None when a leaf cannot be a table cell."""
    if isinstance(value, Mapping):
        if not value:
            return {prefix or "value": "{}"}
        out: dict[str, Any] = {}
        for key in sorted(value, key=str):
            name = f"{prefix}.{key}" if prefix else str(key)
            child = value[key]
            if isinstance(child, Mapping):
                nested = _flatten(child, name)
                if nested is None:
                    return None
                out.update(nested)
            elif _is_cell(child):
                out[name] = child
            else:
                return None
        return out
    if _is_cell(value):
        return {prefix or "value": value}
    return None


def _table(rows: list[dict[str, Any]], lead: str | None = None) -> list[str]:
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    header = ([lead] if lead else []) + columns
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for idx, row in enumerate(rows, start=1):
        cells = ([str(idx)] if lead else []) + [_cell(row.get(col, "")) for col in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _heading(level: int, text: str) -> str:
    return "#" * min(level, 6) + " " + text


def _render_list(items: Sequence[Any], lines: list[str], level: int) -> None:
    if not items:
        lines.append("- none")
        return
    if all(_is_scalar(v) for v in items):
        lines.append("- " + ", ".join(_scalar(v) for v in items))
        return
    if all(isinstance(v, Mapping) for v in items):
        flat = [_flatten(v) for v in items]
        if all(f is not None for f in flat):
            lines.extend(_table([f for f in flat if f is not None]))
            return
    for idx, item in enumerate(items, start=1):
        lines.append("")
        lines.append(_heading(level, f"item {idx}"))
        lines.append("")
        _render(item, lines, level + 1)


def _render(value: Any, lines: list[str], level: int) -> None:
    if isinstance(value, Mapping):
        if not value:
            lines.append("- none")
            return
        sections: list[tuple[str, Any]] = []
        for key in sorted(value, key=str):
            child = value[key]
            if _is_cell(child):
                lines.append(f"- {key}: {_cell(child)}")
            else:
                sections.append((str(key), child))
        for key, child in sections:
            lines.append("")
            lines.append(_heading(level, key))
            lines.append("")
            _render(child, lines, level + 1)
        return
    if isinstance(value, (list, tuple)):
        _render_list(value, lines, level)
        return
    lines.append("- " + _scalar(value))


def _records_table(payload: Mapping[str, Any]) -> list[str] | None:
    """a mapping of record dicts (eval metrics keyed by profile) as one table, or None."""
    if not payload or not all(isinstance(v, Mapping) and v for v in payload.values()):
        return None
    flat = {str(k): _flatten(v) for k, v in payload.items()}
    if not all(f is not None for f in flat.values()):
        return None
    rows = [{"key": key, **(flat[key] or {})} for key in sorted(flat)]
    return _table(rows)


def render_markdown(payload: Any) -> str:
    """compact markdown that keeps every key and value of the JSON payload."""
    lines: list[str] = []
    if isinstance(payload, Mapping):
        table = _records_table(payload)
        if table is not None:
            return "\n".join(table) + "\n"
    _render(payload, lines, 1)
    text = "\n".join(lines).strip("\n")
    return text + "\n"


def emit(
    payload: Any,
    args: argparse.Namespace,
    *,
    file: TextIO | None = None,
    markdown: str | None = None,
) -> str:
    """write payload to stdout (or file) in the resolved format and return the text written."""
    fmt = getattr(args, "resolved_output_format", MD)
    if fmt == JSON:
        text = dumps_json(payload) + "\n"
    else:
        text = markdown if markdown is not None else render_markdown(payload)
        if not text.endswith("\n"):
            text += "\n"
    stream = file if file is not None else sys.stdout
    stream.write(text)
    stream.flush()
    return text


def render(payload: Any, args: argparse.Namespace, *, markdown: str | None = None) -> str:
    """serialize payload in the resolved format without writing it (for --output files)."""
    fmt = getattr(args, "resolved_output_format", MD)
    if fmt == JSON:
        return dumps_json(payload) + "\n"
    text = markdown if markdown is not None else render_markdown(payload)
    return text if text.endswith("\n") else text + "\n"
