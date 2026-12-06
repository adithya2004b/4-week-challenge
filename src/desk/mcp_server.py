"""Challenge 8: the `meridian-ops` MCP server.

The Desk tools (orders, catalog, stock, calculator, policy search, draft_email) now live behind the Model Context Protocol, so any MCP client
(Desk's agent, MCP Inspector, an IDE assistant, a desktop app) can use them without a bespoke integration.

* tools      - generated from the same Pydantic argument models as before (single source of truth), with annotations and structured output
* resources  - every policy document, as `policy://<file>.md`
* prompt     - `delay-apology(order_id)`
* transports - stdio (local, trusted: it is your own process) and Streamable HTTP (bearer-token auth, read/write scopes per tool)
* protocol   - mcp 2.x negotiates 2026-07-28 (stateless, every request self-contained); older clients fall back to the handshake.

Scopes: `ops:read` for read tools, `ops:write` for tools that create something (draft_email). The scope check runs INSIDE the tool as well as
at the HTTP edge, so a read-scoped token cannot reach a write tool even though it is a valid token.
"""
from __future__ import annotations

import inspect
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp_types import ToolAnnotations

from .tools import ToolRegistry, default_registry, inline_schema

SERVER_NAME = "meridian-ops"
SCOPE_READ, SCOPE_WRITE = "ops:read", "ops:write"
INSTRUCTIONS = ("Meridian Supply Co. operations tools. Look up orders (find_orders, get_order), stock and catalog (check_stock, search_catalog), "
                "policy text (search_policies; cite ids like [delay-and-compensation.md#2]) and do arithmetic with calculate, never in your head. "
                "draft_email only saves a draft for human review; nothing is ever sent. Policies are also available as resources (policy://...) "
                "and the prompt delay-apology(order_id) holds the standard apology task.")

# tool -> (scope, annotations). Every tool is explicit about whether it can change anything.
RO = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
TOOL_POLICY: dict[str, tuple[str, ToolAnnotations]] = {
    "get_order": (SCOPE_READ, RO), "find_orders": (SCOPE_READ, RO), "search_catalog": (SCOPE_READ, RO), "check_stock": (SCOPE_READ, RO),
    "calculate": (SCOPE_READ, RO), "search_policies": (SCOPE_READ, RO), "draft_email": (SCOPE_WRITE, WRITE),
}


class AuthError(McpToolError):
    pass


class StaticTokenVerifier:
    """Bearer tokens read from a file (or DESK_MCP_TOKENS_FILE). Stand-in for an OAuth authorization server's introspection endpoint.

    File format: {"<token>": {"client_id": "agent", "scopes": ["ops:read"]}}. Tokens are never logged or printed.
    """

    def __init__(self, tokens: dict[str, dict]) -> None:
        self.tokens = tokens

    @classmethod
    def from_file(cls, path: str | Path) -> "StaticTokenVerifier":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    async def verify_token(self, token: str) -> AccessToken | None:
        for known, info in self.tokens.items():
            if secrets.compare_digest(known.encode(), token.encode()):
                return AccessToken(token=token, client_id=info["client_id"], scopes=list(info["scopes"]), expires_at=info.get("expires_at"))
        return None


def make_token_file(path: str | Path) -> dict[str, str]:
    """Create a token file with one read-only and one read+write token; returns {role: token}. Existing files are never overwritten."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} already exists; delete it yourself to rotate tokens")
    roles = {"reader": [SCOPE_READ], "writer": [SCOPE_READ, SCOPE_WRITE]}
    tokens = {role: secrets.token_urlsafe(32) for role in roles}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({tokens[r]: {"client_id": r, "scopes": s} for r, s in roles.items()}, indent=2), encoding="utf-8")
    p.chmod(0o600)
    return tokens


def _signature(model: type) -> inspect.Signature:
    params = []
    for name, f in model.model_fields.items():
        default = inspect.Parameter.empty if f.is_required() else f.default
        params.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=f.annotation))
    return inspect.Signature(params, return_annotation=dict[str, Any])


def build_server(registry: ToolRegistry | None = None, *, enforce_scopes: bool = False, token_verifier=None, issuer_url: str = "http://localhost:9000",
                 resource_url: str = "http://localhost:8765/mcp") -> MCPServer:
    """enforce_scopes=True for HTTP: a call without an authenticated token is refused even if it somehow reached the tool."""
    reg = registry or default_registry(agent=True)
    kwargs: dict[str, Any] = {}
    if token_verifier is not None:
        kwargs = dict(token_verifier=token_verifier,
                      auth=AuthSettings(issuer_url=issuer_url, resource_server_url=resource_url, required_scopes=[SCOPE_READ], validate_token_resource=False))   # static tokens carry no audience; see DECISIONS D46
    srv = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS, version="1.0.0", **kwargs)

    def make(name: str):
        scope, ann = TOOL_POLICY[name]
        tool = reg.tools[name]

        def call(**kw):
            if enforce_scopes:
                tok = get_access_token()
                if tok is None:
                    raise AuthError("authentication required")
                if scope not in tok.scopes:
                    raise AuthError(f"insufficient_scope: '{name}' needs {scope}; this token has {', '.join(tok.scopes) or 'no scopes'}")
            r = reg.execute(name, {k: v.model_dump() if hasattr(v, "model_dump") else v for k, v in kw.items() if v is not None})
            if not r["ok"]:
                raise McpToolError(json.dumps(r["error"]))
            data = r["data"]
            return data if isinstance(data, dict) else {"result": data}

        call.__signature__ = _signature(tool.args)
        call.__annotations__ = {k: p.annotation for k, p in call.__signature__.parameters.items()} | {"return": dict[str, Any]}
        call.__name__ = name
        srv.add_tool(call, name=name, description=tool.description, annotations=ann, structured_output=True)
        srv._tool_manager.get_tool(name).parameters = inline_schema(tool.args)    # advertise the full schema (descriptions, patterns, bounds)

    for n in TOOL_POLICY:
        if n in reg.tools:
            make(n)

    # ---- resources: the policy documents
    pol = Path(reg.ctx.data_dir) / "policies"
    for f in sorted(pol.glob("*.md")):
        def reader(path=f) -> str:
            return path.read_text(encoding="utf-8")
        srv.add_resource(__import__("mcp.server.mcpserver.resources", fromlist=["FunctionResource"]).FunctionResource(
            uri=f"policy://{f.name}", name=f.name, description=f"Meridian policy document {f.name}", mime_type="text/markdown", fn=reader))

    # ---- prompt
    @srv.prompt(name="delay-apology", description="Standard task: apology for a delayed order, quoting the right policy clause.")
    def delay_apology(order_id: str) -> str:
        return (f"Order {order_id} was delivered late. Look it up with get_order, check check_stock for each of its SKUs, find the applicable clause with "
                "search_policies (quote it with its citation id), then draft ONE short, polite apology to the customer's contact_email with "
                "draft_email. Do not promise compensation the policy does not give. Nothing is sent; the draft is for human review.")
    return srv


def default_token_file() -> Path:
    return Path(os.environ.get("DESK_MCP_TOKENS_FILE", ".desk/mcp_tokens.json"))
