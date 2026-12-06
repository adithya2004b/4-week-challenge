"""Challenge 8: Desk as an MCP *client*.

`McpHub` reads a config file listing MCP servers (stdio commands or Streamable-HTTP URLs), connects to each, and exposes every tool they
advertise through the same two methods the agent loop already uses (`schemas()` and `execute()`). The agent therefore contains no business tools:
add a server to the config file and the agent can use it; delete it and the capability is gone.

Config (`mcp_servers.json`):
  {"servers": {"meridian-ops": {"command": "desk", "args": ["mcp-serve"]},
               "remote-ops":   {"url": "http://127.0.0.1:8765/mcp", "headers": {"Authorization": "Bearer ${DESK_MCP_TOKEN}"}}}}
`${VAR}` is expanded from the environment so secrets never live in the file.

The MCP SDK is async; the agent loop is synchronous. The hub runs its own event loop on a background thread and bridges with `run_coroutine_threadsafe`.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx2 as httpx
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

CALL_TIMEOUT_S = 60.0
CONNECT_TIMEOUT_S = 60.0


class McpConfigError(Exception):
    pass


def expand(value: str) -> str:
    """Expand ${VAR}; a missing variable is an error (never silently send an empty credential)."""
    def sub(m):
        if m.group(1) not in os.environ:
            raise McpConfigError(f"environment variable {m.group(1)} is not set (needed by the MCP config)")
        return os.environ[m.group(1)]
    return re.sub(r"\$\{(\w+)\}", sub, value)


def load_config(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        raise McpConfigError(f"MCP config {p} not found")
    try:
        servers = json.loads(p.read_text(encoding="utf-8"))["servers"]
    except (json.JSONDecodeError, KeyError) as exc:
        raise McpConfigError(f"{p} must be JSON with a top-level 'servers' object ({exc})") from exc
    for name, s in servers.items():
        if bool(s.get("command")) == bool(s.get("url")):
            raise McpConfigError(f"server '{name}' needs exactly one of 'command' or 'url'")
    return servers


def _result_to_dict(res) -> dict:
    """CallToolResult -> the {"ok":..., "data"/"error":...} shape the agent loop uses."""
    text = "\n".join(getattr(c, "text", "") for c in res.content if getattr(c, "type", "") == "text")
    if res.is_error:
        m = re.search(r"(\{.*\})\s*'?$", text, re.S)
        if m:
            try:
                err = json.loads(m.group(1))
                if isinstance(err, dict) and "type" in err:
                    return {"ok": False, "error": err}
            except json.JSONDecodeError:
                pass
        etype = "insufficient_scope" if "insufficient_scope" in text else "mcp_tool_error"
        return {"ok": False, "error": {"type": etype, "message": text[:500]}}
    if res.structured_content is not None:
        return {"ok": True, "data": res.structured_content}
    return {"ok": True, "data": {"text": text}}


class McpHub:
    def __init__(self, servers: dict[str, dict], log_path: str | Path | None = None) -> None:
        self.servers = servers
        self.log_path = Path(log_path) if log_path else None
        self.errors: dict[str, str] = {}            # server -> why it could not be used
        self.instructions: dict[str, str] = {}
        self._clients: dict[str, Client] = {}
        self._tools: dict[str, tuple[str, str, dict]] = {}   # exposed name -> (server, real name, schema)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-hub")
        self._stack: AsyncExitStack | None = None

    # ---------------- lifecycle
    def start(self) -> "McpHub":
        self._thread.start()
        self._run(self._connect_all(), CONNECT_TIMEOUT_S * max(1, len(self.servers)))
        return self

    def close(self) -> None:
        try:
            if self._stack is not None:
                self._run(self._stack.aclose(), 15)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self): return self.start()
    def __exit__(self, *a): self.close()

    def _run(self, coro, timeout: float):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def _transport(self, name: str, s: dict):
        if s.get("command"):
            env = {k: expand(v) for k, v in s.get("env", {}).items()}
            return StdioServerParameters(command=expand(s["command"]), args=[expand(a) for a in s.get("args", [])], env=env or None, cwd=s.get("cwd"))
        headers = {k: expand(v) for k, v in s.get("headers", {}).items()}
        return streamable_http_client(s["url"], http_client=httpx.AsyncClient(headers=headers, timeout=30.0))

    async def _connect_all(self) -> None:
        self._stack = AsyncExitStack()
        listed: dict[str, list] = {}
        for name, s in self.servers.items():
            try:
                client = await asyncio.wait_for(self._stack.enter_async_context(Client(self._transport(name, s))), CONNECT_TIMEOUT_S)
                tools = (await client.list_tools()).tools
            except BaseException as exc:                     # one dead server must not take the agent down
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                self.errors[name] = f"{type(exc).__name__}: {exc}"[:300]
                continue
            self._clients[name] = client
            listed[name] = tools
            if client.instructions:
                self.instructions[name] = client.instructions
        counts: dict[str, int] = {}
        for tools in listed.values():
            for t in tools:
                counts[t.name] = counts.get(t.name, 0) + 1
        for server, tools in listed.items():
            for t in tools:
                exposed = t.name if counts[t.name] == 1 else f"{server}__{t.name}"      # prefix only on collision
                schema = {"name": exposed, "description": t.description or "", "input_schema": t.input_schema}
                self._tools[exposed] = (server, t.name, schema)

    # ---------------- what the agent loop uses
    def schemas(self) -> list[dict]:
        return [v[2] for v in self._tools.values()]

    def execute(self, name: str, raw_args: Any) -> dict:
        t0 = time.perf_counter()
        if name not in self._tools:
            result = {"ok": False, "error": {"type": "unknown_tool", "message": f"There is no tool called '{name}'. Available: {', '.join(self._tools)}."}}
        elif not isinstance(raw_args, dict):
            result = {"ok": False, "error": {"type": "invalid_arguments", "message": "Tool arguments must be a JSON object."}}
        else:
            server, real, _ = self._tools[name]
            try:
                res = self._run(self._clients[server].call_tool(real, raw_args), CALL_TIMEOUT_S)
                result = _result_to_dict(res)
            except Exception as exc:                          # protocol errors (bad args rejected by the server, dropped connection) are results too
                result = {"ok": False, "error": {"type": "mcp_error", "message": f"{type(exc).__name__}: {exc}"[:500]}}
        self._log(name, raw_args, result, (time.perf_counter() - t0) * 1000)
        return result

    def tool_server(self, name: str) -> str:
        return self._tools[name][0]

    def _log(self, name, args, result, ms):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": name, "server": self._tools.get(name, ("?",))[0], "args": args, "ok": result["ok"],
               "ms": round(ms, 2), "result_chars": len(json.dumps(result)), **({"error": result["error"]["type"]} if not result["ok"] else {})}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
