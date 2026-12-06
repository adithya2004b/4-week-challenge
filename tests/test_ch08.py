import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx2 as httpx
import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from desk import cli
from desk.mcp_client import McpConfigError, McpHub, expand, load_config
from desk.mcp_server import SCOPE_READ, SCOPE_WRITE, TOOL_POLICY, StaticTokenVerifier, build_server, make_token_file
from desk.tools import default_registry

ROOT = Path(__file__).resolve().parent.parent
DESK = shutil.which("desk") or str(Path(sys.executable).parent / "desk")
FS_SERVER = ROOT / "mcp_third_party/node_modules/@modelcontextprotocol/server-filesystem/dist/index.js"


def run(coro):
    return asyncio.run(coro)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def reg(tmp_path):
    return default_registry(ROOT / "data", tmp_path / "calls.jsonl", agent=True, outbox=tmp_path / "outbox")


# ---------------------------------------------------------------- the server, in process
def test_server_exposes_tools_resources_prompt_and_current_protocol(reg):
    async def go():
        async with Client(build_server(reg)) as c:
            tools = (await c.list_tools()).tools
            res = (await c.list_resources()).resources
            prompts = (await c.list_prompts()).prompts
            p = await c.get_prompt("delay-apology", {"order_id": "MS-10037"})
            doc = await c.read_resource("policy://returns.md")
            return c.protocol_version, tools, res, prompts, p, doc
    proto, tools, res, prompts, p, doc = run(go())
    assert proto == "2026-07-28"
    assert {t.name for t in tools} == set(TOOL_POLICY)
    assert len(res) == 13 and all(r.uri.startswith("policy://") for r in res)
    assert [x.name for x in prompts] == ["delay-apology"] and "MS-10037" in p.messages[0].content.text
    assert "return" in doc.contents[0].text.lower()


def test_tool_annotations_and_structured_output(reg):
    async def go():
        async with Client(build_server(reg)) as c:
            return (await c.list_tools()).tools, await c.call_tool("get_order", {"order_id": "MS-10422"})
    tools, r = run(go())
    by = {t.name: t for t in tools}
    assert by["get_order"].annotations.read_only_hint is True and by["get_order"].annotations.destructive_hint is False
    assert by["draft_email"].annotations.read_only_hint is False and by["draft_email"].annotations.destructive_hint is False
    assert all(t.output_schema for t in tools)
    assert r.structured_content["id"] == "MS-10422" and r.structured_content["status"] == "shipped"


def test_full_schema_is_advertised_and_errors_are_structured(reg):
    async def go():
        async with Client(build_server(reg)) as c:
            t = {x.name: x for x in (await c.list_tools()).tools}
            return t, await c.call_tool("get_order", {"order_id": "10422"}), await c.call_tool("get_order", {"order_id": "MS-99999"})
    t, bad, missing = run(go())
    assert t["get_order"].input_schema["properties"]["order_id"]["pattern"] == r"^MS-\d{5}$"
    assert bad.is_error and "invalid_arguments" in bad.content[0].text
    assert missing.is_error and "not_found" in missing.content[0].text


def test_in_process_scopes_not_enforced_for_local_transport_but_enforced_when_asked(reg):
    async def go(enforce):
        async with Client(build_server(reg, enforce_scopes=enforce)) as c:
            return await c.call_tool("get_order", {"order_id": "MS-10422"})
    assert not run(go(False)).is_error
    refused = run(go(True))                              # enforcing server, no authenticated token: fails closed
    assert refused.is_error and "authentication required" in refused.content[0].text


# ---------------------------------------------------------------- stdio transport
def test_stdio_server_works_from_a_separate_process():
    async def go():
        async with Client(StdioServerParameters(command=DESK, args=["mcp-serve"], cwd=str(ROOT))) as c:
            return len((await c.list_tools()).tools), (await c.call_tool("check_stock", {"sku": "MS-VLV-0200"})).structured_content, c.protocol_version
    n, stock, proto = run(go())
    assert n == 7 and stock["sku"] == "MS-VLV-0200" and proto == "2026-07-28"


def test_read_only_flag_hides_write_tools():
    async def go():
        async with Client(StdioServerParameters(command=DESK, args=["mcp-serve", "--read-only"], cwd=str(ROOT))) as c:
            return {t.name for t in (await c.list_tools()).tools}
    names = run(go())
    assert "draft_email" not in names and "get_order" in names


# ---------------------------------------------------------------- Streamable HTTP + auth
@pytest.fixture(scope="module")
def http_server(tmp_path_factory):
    d = tmp_path_factory.mktemp("http")
    tokens = make_token_file(d / "tokens.json")
    port = free_port()
    env = {**os.environ, "DESK_OUTBOX": str(d / "outbox"), "DESK_TOOL_LOG": str(d / "calls.jsonl")}
    proc = subprocess.Popen([DESK, "mcp-serve", "--http", "--port", str(port), "--tokens-file", str(d / "tokens.json")], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    url = f"http://127.0.0.1:{port}/mcp"
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.fail("HTTP server did not start: " + proc.stderr.read())
    yield {"url": url, "tokens": tokens, "outbox": d / "outbox", "dir": d}
    proc.terminate()
    proc.wait(5)


def http_client(url, token):
    return Client(streamable_http_client(url, http_client=httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=20)))


def test_unauthenticated_http_request_is_rejected(http_server):
    r = httpx.post(http_server["url"], json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers={"Accept": "application/json, text/event-stream"})
    assert r.status_code == 401 and "www-authenticate" in {k.lower() for k in r.headers}
    r = httpx.post(http_server["url"], json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers={"Authorization": "Bearer not-a-real-token", "Accept": "application/json, text/event-stream"})
    assert r.status_code == 401


def test_client_without_token_cannot_connect(http_server):
    async def go():
        async with http_client(http_server["url"], None) as c:
            return await c.list_tools()
    with pytest.raises(BaseException):
        run(go())


def test_read_token_can_read_but_cannot_call_a_write_tool(http_server):
    async def go():
        async with http_client(http_server["url"], http_server["tokens"]["reader"]) as c:
            tools = (await c.list_tools()).tools
            ok = await c.call_tool("get_order", {"order_id": "MS-10422"})
            denied = await c.call_tool("draft_email", {"to": "a@b.example", "subject": "Hello there", "body": "x" * 30})
            return c.protocol_version, tools, ok, denied
    proto, tools, ok, denied = run(go())
    assert proto == "2026-07-28" and len(tools) == 7 and not ok.is_error
    assert denied.is_error and "insufficient_scope" in denied.content[0].text and SCOPE_WRITE in denied.content[0].text
    assert not (http_server["outbox"].exists() and list(http_server["outbox"].glob("*.txt")))      # nothing was written


def test_write_token_can_call_the_write_tool(http_server):
    async def go():
        async with http_client(http_server["url"], http_server["tokens"]["writer"]) as c:
            return await c.call_tool("draft_email", {"to": "a@b.example", "subject": "Hello there", "body": "x" * 30})
    r = run(go())
    assert not r.is_error and r.structured_content["sent"] is False
    assert len(list(http_server["outbox"].glob("draft-*.txt"))) == 1


def test_token_file_is_private_and_never_overwritten(tmp_path):
    p = tmp_path / "t.json"
    tokens = make_token_file(p)
    assert oct(p.stat().st_mode & 0o777) == "0o600" and len(set(tokens.values())) == 2
    with pytest.raises(FileExistsError):
        make_token_file(p)
    v = StaticTokenVerifier.from_file(p)
    assert run(v.verify_token(tokens["reader"])).scopes == [SCOPE_READ] and run(v.verify_token("nope")) is None


def test_two_instances_behind_a_round_robin_balancer(tmp_path):
    """Stretch: stateless HTTP means any instance can serve any request."""
    tf = tmp_path / "tokens.json"
    tokens = make_token_file(tf)
    ports = [free_port(), free_port()]
    lb = free_port()
    env = {**os.environ, "DESK_OUTBOX": str(tmp_path / "ob"), "DESK_TOOL_LOG": str(tmp_path / "log.jsonl")}
    procs = [subprocess.Popen([DESK, "mcp-serve", "--http", "--port", str(p), "--tokens-file", str(tf)], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for p in ports]
    proxy = subprocess.Popen([sys.executable, str(ROOT / "scripts/rr_proxy.py"), str(lb), *map(str, ports)], stdout=subprocess.PIPE, text=True)
    try:
        for port in [*ports, lb]:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), 0.2).close()
                    break
                except OSError:
                    time.sleep(0.1)
        async def go():
            out = []
            for _ in range(6):                      # six independent clients -> six connections -> alternate backends
                async with http_client(f"http://127.0.0.1:{lb}/mcp", tokens["reader"]) as c:
                    out.append((await c.call_tool("get_order", {"order_id": "MS-10422"})).structured_content["status"])
            return out
        assert run(go()) == ["shipped"] * 6
    finally:
        for p in [*procs, proxy]:
            p.terminate()
        lines = proxy.communicate(timeout=5)[0]
    used = set(re.findall(r"backend (\d+)", lines))
    assert used == {str(p) for p in ports}, lines


# ---------------------------------------------------------------- the client hub
def write_cfg(tmp_path, servers):
    p = tmp_path / "mcp.json"
    p.write_text(json.dumps({"servers": servers}))
    return p


OPS = {"command": DESK, "args": ["mcp-serve"], "cwd": str(ROOT)}


def test_hub_discovers_tools_and_executes_them(tmp_path):
    with McpHub(load_config(write_cfg(tmp_path, {"ops": OPS})), log_path=tmp_path / "calls.jsonl") as hub:
        names = {s["name"] for s in hub.schemas()}
        ok = hub.execute("get_order", {"order_id": "MS-10422"})
        bad_args = hub.execute("get_order", {"order_id": "x"})
        missing = hub.execute("get_order", {"order_id": "MS-99999"})
        unknown = hub.execute("nope", {})
        notobj = hub.execute("get_order", ["MS-10422"])
        assert hub.instructions["ops"].startswith("Meridian Supply Co.")
    assert names == set(TOOL_POLICY)
    assert ok["ok"] and ok["data"]["id"] == "MS-10422"
    assert not bad_args["ok"] and bad_args["error"]["type"] == "invalid_arguments"
    assert not missing["ok"] and missing["error"]["type"] == "not_found"
    assert unknown["error"]["type"] == "unknown_tool" and notobj["error"]["type"] == "invalid_arguments"
    rows = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and rows[0]["server"] == "ops" and rows[0]["ok"] is True


def test_hub_survives_a_dead_server_and_reports_it(tmp_path):
    cfg = write_cfg(tmp_path, {"ops": OPS, "dead": {"command": "definitely-not-a-program-xyz"}})
    with McpHub(load_config(cfg)) as hub:
        assert "dead" in hub.errors and len(hub.schemas()) == 7
        assert hub.execute("check_stock", {"sku": "MS-VLV-0200"})["ok"]


def test_name_collisions_are_prefixed_with_the_server_name(tmp_path):
    cfg = write_cfg(tmp_path, {"a": OPS, "b": OPS})
    with McpHub(load_config(cfg)) as hub:
        names = {s["name"] for s in hub.schemas()}
        assert len(names) == 14 and "a__get_order" in names and "b__get_order" in names and "get_order" not in names
        assert hub.execute("b__get_order", {"order_id": "MS-10422"})["ok"]
        assert hub.tool_server("b__get_order") == "b"


def test_config_validation_and_env_expansion(tmp_path, monkeypatch):
    with pytest.raises(McpConfigError):
        load_config(tmp_path / "missing.json")
    with pytest.raises(McpConfigError):
        load_config(write_cfg(tmp_path, {"x": {"command": "a", "url": "http://b"}}))
    with pytest.raises(McpConfigError):
        load_config(write_cfg(tmp_path, {"x": {}}))
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(McpConfigError):
        load_config(tmp_path / "bad.json")
    monkeypatch.delenv("DESK_TEST_TOKEN", raising=False)
    with pytest.raises(McpConfigError, match="DESK_TEST_TOKEN"):
        expand("Bearer ${DESK_TEST_TOKEN}")
    monkeypatch.setenv("DESK_TEST_TOKEN", "abc")
    assert expand("Bearer ${DESK_TEST_TOKEN}") == "Bearer abc"


def test_hub_over_http_with_scoped_tokens(http_server, tmp_path, monkeypatch):
    monkeypatch.setenv("DESK_MCP_TOKEN", http_server["tokens"]["reader"])
    cfg = write_cfg(tmp_path, {"remote": {"url": http_server["url"], "headers": {"Authorization": "Bearer ${DESK_MCP_TOKEN}"}}})
    with McpHub(load_config(cfg)) as hub:
        assert hub.execute("get_order", {"order_id": "MS-10422"})["ok"]
        denied = hub.execute("draft_email", {"to": "a@b.example", "subject": "Hello there", "body": "x" * 30})
    assert not denied["ok"] and denied["error"]["type"] == "insufficient_scope"


@pytest.mark.skipif(not FS_SERVER.exists(), reason="run `npm ci` in mcp_third_party/")
def test_third_party_filesystem_server_is_usable(tmp_path):
    (tmp_path / "hello.txt").write_text("hi from the filesystem server")
    cfg = write_cfg(tmp_path, {"ops": OPS, "fs": {"command": "node", "args": [str(FS_SERVER), str(tmp_path)]}})
    with McpHub(load_config(cfg)) as hub:
        names = {s["name"] for s in hub.schemas()}
        assert {"read_text_file", "list_directory"} <= names and "get_order" in names
        r = hub.execute("read_text_file", {"path": str(tmp_path / "hello.txt")})
        assert r["ok"] and "hi from the filesystem server" in json.dumps(r["data"])
        assert hub.tool_server("read_text_file") == "fs"


# ---------------------------------------------------------------- the agent uses only what servers advertise
def test_agent_module_contains_no_business_tools():
    src = (ROOT / "src/desk/agent.py").read_text()
    for name in TOOL_POLICY:
        assert name not in src, f"agent.py still mentions the business tool {name}"
    assert "sqlite" not in src and "catalog.csv" not in src


def test_agent_runs_the_apex_task_over_mcp_with_no_in_process_tools(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock")
    cfg = write_cfg(tmp_path, {"ops": {**OPS, "env": {"DESK_OUTBOX": str(tmp_path / "ob"), "DESK_TOOL_LOG": str(tmp_path / "srv.jsonl")}}})
    monkeypatch.setenv("DESK_TOOL_LOG", str(tmp_path / "hub.jsonl"))
    monkeypatch.chdir(ROOT)
    code = cli.main(["run", "--mcp-config", str(cfg), "For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause."])
    out = capsys.readouterr().out
    assert code == 0 and "status finished" in out and "tool calls 26" in out
    drafts = sorted((tmp_path / "ob").glob("draft-*.txt"))
    assert len(drafts) == 6 and all(d.read_text().startswith("DRAFT - NOT SENT") for d in drafts)
    rows = [json.loads(l) for l in (tmp_path / "hub.jsonl").read_text().splitlines()]
    assert len(rows) == 26 and {r["server"] for r in rows} == {"ops"}


def test_cli_without_usable_servers_fails_clearly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock")
    cfg = write_cfg(tmp_path, {"dead": {"command": "definitely-not-a-program-xyz"}})
    assert cli.main(["run", "--mcp-config", str(cfg), "hello"]) == 1
    err = capsys.readouterr().err
    assert "unavailable" in err and "no MCP tools available" in err
    assert cli.main(["run", "--mcp-config", str(tmp_path / "nope.json"), "hello"]) == 1


def test_mcp_tools_command_reports_counts_and_tokens(tmp_path, capsys):
    assert cli.main(["mcp-tools", "--mcp-config", str(write_cfg(tmp_path, {"ops": OPS}))]) == 0
    out = capsys.readouterr().out
    assert "ops: 7 tools" in out and re.search(r"TOTAL 7 tools, \d+ chars \(~\d+ tokens", out)
