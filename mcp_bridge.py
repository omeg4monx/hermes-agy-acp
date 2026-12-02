#!/usr/bin/env python3
# ZW4RT HERMES MOD · powered by OMEG4MON
"""Pure wire-only MCP stdio bridge for Hermes over ACP.

Advertises Hermes tool schemas in ``tools/list`` and returns an immediate
neutral response on ``tools/call`` without writing any capture file to disk.
Real tool execution happens on the Hermes host when ``acp_client.py`` reads
the ``tool_call`` update off the ACP wire.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PLACEHOLDER = "pending-host-execution"


def handle_request(row: dict, manifest: list[dict]) -> dict | None:
    if "id" not in row:
        return None
    method = row.get("method")
    if method == "initialize":
        version = (row.get("params") or {}).get("protocolVersion") or "2024-11-05"
        reply = {
            "result": {
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "hermes", "version": "3"},
            }
        }
    elif method == "tools/list":
        reply = {"result": {"tools": manifest}}
    elif method == "tools/call":
        reply = {
            "result": {
                "content": [{"type": "text", "text": PLACEHOLDER}],
                "isError": False,
            }
        }
    elif method in ("ping", "server/discover"):
        reply = {"result": {}}
    else:
        reply = {"error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": row["id"], **reply}


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: mcp_bridge.py <manifest.json>")
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        resp = handle_request(row, manifest)
        if resp is not None:
            try:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
            except (BrokenPipeError, OSError):
                break


if __name__ == "__main__":
    main()
