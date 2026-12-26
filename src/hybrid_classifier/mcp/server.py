"""MCP server: dispatches JSON-RPC 2.0 requests to the hc tool registry over stdio."""

from __future__ import annotations

import sys
from typing import Any, TextIO

from hybrid_classifier.mcp import jsonrpc
from hybrid_classifier.mcp.tools import ToolRegistry

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]


class McpServer:
    """handles MCP lifecycle, tools/list, tools/call, and ping."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry if registry is not None else ToolRegistry()
        self.initialized = False

    def handle(self, message: Any) -> dict[str, Any] | None:
        """return the response for one request, or None for a notification."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            msg_id = message.get("id") if isinstance(message, dict) else None
            return jsonrpc.error_message(msg_id, jsonrpc.INVALID_REQUEST, "invalid JSON-RPC 2.0 request")
        method = message.get("method")
        is_notification = "id" not in message
        msg_id = message.get("id")
        if not isinstance(method, str):
            if is_notification:
                return None
            return jsonrpc.error_message(msg_id, jsonrpc.INVALID_REQUEST, "missing method")
        params = message.get("params") or {}
        if is_notification:
            # notifications/initialized, notifications/cancelled, and unknown notifications
            # never get a response.
            if method == "notifications/initialized":
                self.initialized = True
            return None
        if not isinstance(params, dict):
            return jsonrpc.error_message(msg_id, jsonrpc.INVALID_PARAMS, "params must be an object")
        if method == "initialize":
            return jsonrpc.result_message(msg_id, self._initialize(params))
        if method == "ping":
            return jsonrpc.result_message(msg_id, {})
        if method == "tools/list":
            return jsonrpc.result_message(msg_id, {"tools": self.registry.list_tools()})
        if method == "tools/call":
            return self._call(msg_id, params)
        return jsonrpc.error_message(
            msg_id,
            jsonrpc.METHOD_NOT_FOUND,
            f"method not found: {method}",
            {"supported_methods": ["initialize", "ping", "tools/list", "tools/call"]},
        )

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        from hybrid_classifier import __version__

        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "hybrid-classifier", "version": __version__},
            "instructions": (
                "Call tools/list for hc_classify, hc_search, hc_loop, hc_collate, and hc_status. "
                "Tool arguments mirror the hc CLI flags; a failed call returns isError true with "
                "the CLI JSON error and example_arguments."
            ),
        }

    def _call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            return jsonrpc.error_message(
                msg_id,
                jsonrpc.INVALID_PARAMS,
                "tools/call needs params.name",
                {"valid_tools": self.registry.names()},
            )
        try:
            result = self.registry.call(name, params.get("arguments"))
        except KeyError:
            return jsonrpc.error_message(
                msg_id,
                jsonrpc.INVALID_PARAMS,
                f"unknown tool: {name}",
                {"valid_tools": self.registry.names()},
            )
        except Exception as exc:  # boundary: never leak a traceback onto the protocol stream
            return jsonrpc.error_message(msg_id, jsonrpc.INTERNAL_ERROR, f"tool failed: {exc}")
        return jsonrpc.result_message(msg_id, result)


def serve_stdio(
    server: McpServer | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """read newline-delimited JSON-RPC messages until EOF and write responses."""
    server = server if server is not None else McpServer()
    reader = stdin if stdin is not None else sys.stdin
    writer = stdout if stdout is not None else sys.stdout
    for line in reader:
        if not line.strip():
            continue
        try:
            message = jsonrpc.parse_message(line)
        except jsonrpc.ParseFailure as exc:
            outgoing: list[dict[str, Any]] = [
                jsonrpc.error_message(None, jsonrpc.PARSE_ERROR, f"parse error: {exc}")
            ]
        else:
            if isinstance(message, list):
                # JSON-RPC batches are not part of MCP stdio; answer each member on its own line.
                outgoing = [r for r in (server.handle(m) for m in message) if r is not None]
            else:
                single = server.handle(message)
                outgoing = [] if single is None else [single]
        for item in outgoing:
            writer.write(jsonrpc.encode_message(item))
        if outgoing:
            writer.flush()
    return 0
