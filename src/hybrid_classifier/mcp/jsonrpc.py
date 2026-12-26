"""JSON-RPC 2.0 message framing and error codes for the MCP stdio transport.

The MCP stdio transport sends one UTF-8 JSON-RPC message per line; a message never
contains an embedded newline. This module only parses and builds messages, so the
server logic stays independent of the byte stream.
"""

from __future__ import annotations

import json
from typing import Any

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class ParseFailure(ValueError):
    """a line that is not valid JSON."""


def parse_message(line: str) -> Any:
    """decode one JSON-RPC message; raise ParseFailure when the line is not JSON."""
    try:
        return json.loads(line)
    except ValueError as exc:
        raise ParseFailure(str(exc)) from exc


def result_message(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def error_message(
    msg_id: Any, code: int, message: str, data: dict[str, Any] | None = None
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": error}


def encode_message(message: dict[str, Any]) -> str:
    """one compact JSON line (ASCII-escaped, no embedded newline) plus the delimiter."""
    return json.dumps(message, separators=(",", ":"), default=str) + "\n"
