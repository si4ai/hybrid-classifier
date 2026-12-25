"""MCP (Model Context Protocol) stdio server for hc: JSON-RPC 2.0 over stdin/stdout."""

from hybrid_classifier.mcp.server import McpServer, serve_stdio
from hybrid_classifier.mcp.tools import TOOLS, ToolRegistry

__all__ = ["McpServer", "ToolRegistry", "TOOLS", "serve_stdio"]
