import inspect
import json
import sqlite3
from datetime import date
from pathlib import Path

import anthropic
import pytest

from desk import cli
from desk.config import Settings
from desk.llm import MockBackend
from desk.mock_tools import _obj, _resp, _use
from desk.toolcall import answer_with_tools
from desk.tools import ToolContext, ToolRegistry, default_registry, safe_eval, ToolError

ROOT = Path(__file__).resolve().parent.parent
S = Settings(provider="mock", api_key=None, model="m", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=0.0)


@pytest.fixture
def reg(tmp_path):
    return default_registry(ROOT / "data", tmp_path / "calls.jsonl")


# ---------------------------------------------------------------- schemas
def test_tool_schemas_are_valid_and_complete(reg):
    names = {s["name"] for s in reg.schemas()}
    assert names == {"get_order", "search_catalog", "check_stock", "calculate", "search_policies"}
    for s in reg.schemas():
        assert len(s["description"]) > 120, f"{s['name']} description too thin for a model to choose well"
        assert s["input_schema"]["type"] == "object" and "$ref" not in json.dumps(s) and "$defs" not in json.dumps(s)
    assert reg.schemas()[1]["input_schema"]["properties"]["filters"]["anyOf"][0]["properties"]["in_stock_only"]["type"] == "boolean"


def test_request_with_tools_matches_real_sdk_signature(reg):
    mb = MockBackend()
    answer_with_tools("Where is order MS-10422?", S, reg, backend=mb)
    sig = inspect.signature(anthropic.Anthropic(api_key="x").messages.create)
    sig.bind(**mb.last_request)
    assert mb.last_request["tool_choice"] == {"type": "none"}     # final call forces words


# ---------------------------------------------------------------- get_order
def test_get_order_reads_database(reg):
    r = reg.execute("get_order", {"order_id": "MS-10422"})
    d = r["data"]
    assert r["ok"] and d["customer"] == "Bharat Pumps Pvt Ltd" and d["status"] == "shipped" and d["carrier"] == "BlueDart"
    assert d["days_late"] == 3 and d["delayed_more_than_5_days"] is False and d["lines"]
    con = sqlite3.connect(ROOT / "data/orders.db")
    assert d["total_inr"] == con.execute("SELECT total FROM orders WHERE id='MS-10422'").fetchone()[0]


def test_get_order_reflects_database_changes(tmp_path):
    import shutil
    dd = tmp_path / "data"; dd.mkdir(); shutil.copy(ROOT / "data/orders.db", dd / "orders.db")
    reg = default_registry(dd, tmp_path / "l.jsonl")
    assert reg.execute("get_order", {"order_id": "MS-10422"})["data"]["status"] == "shipped"
    con = sqlite3.connect(dd / "orders.db"); con.execute("UPDATE orders SET status='delivered', delivered_date='2026-12-04' WHERE id='MS-10422'"); con.commit(); con.close()
    assert reg.execute("get_order", {"order_id": "MS-10422"})["data"]["status"] == "delivered"   # live, not cached


def test_apex_delayed_order_flagged(reg):
    d = reg.execute("get_order", {"order_id": "MS-10037"})["data"]
    assert d["customer"] == "Apex Industries" and d["delayed_more_than_5_days"] is True and d["days_late"] == 6


def test_unknown_and_malformed_order_ids_are_structured_errors(reg):
    r = reg.execute("get_order", {"order_id": "MS-99999"})
    assert r == {"ok": False, "error": {"type": "not_found", "message": r["error"]["message"]}} and "MS-99999" in r["error"]["message"]
    r = reg.execute("get_order", {"order_id": "10422"})
    assert not r["ok"] and r["error"]["type"] == "invalid_arguments" and "pattern" in r["error"]["message"] and "expected" in r["error"]
    assert reg.execute("get_order", {})["error"]["type"] == "invalid_arguments"
    assert reg.execute("get_order", {"order_id": "MS-10422", "extra": 1})["error"]["type"] == "invalid_arguments"
    assert reg.execute("get_order", "MS-10422")["error"]["type"] == "invalid_arguments"


def test_order_db_is_opened_read_only(reg):
    with reg._db() as con, pytest.raises(sqlite3.OperationalError):
        con.execute("UPDATE orders SET status='cancelled'")


def test_missing_database_is_a_structured_error(tmp_path):
    r = default_registry(tmp_path, tmp_path / "l.jsonl").execute("get_order", {"order_id": "MS-10422"})
    assert not r["ok"] and r["error"]["type"] == "data_unavailable"


# ---------------------------------------------------------------- calculator
@pytest.mark.parametrize("expr,expected", [
    ("340*1875*0.12", 76500), ("340 * 1875 * (1 - 0.12)", 561000), ("1,875 * 340", 637500), ("₹1875×2", 3750), ("7 // 2", 3), ("7 % 4", 3),
    ("2 ** 10", 1024), ("-3 + 5", 2), ("10 / 4", 2.5), ("0.1 + 0.2", 0.3), ("(1+2)*(3+4)", 21),
])
def test_calculator_correct(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('id')", "open('/etc/passwd')", "x + 1", "len('a')", "(1).__class__", "[1,2][0]", "lambda: 1", "'a' * 3",
    "True + 1", "1 if 1 else 2", "[i for i in range(3)]", "1 < 2", "not 1", "2 ** 1000", "9 ** 9 ** 9", "1 / 0", "5 % 0", "", "((", "1e999 * 1e999",
])
def test_calculator_rejects_everything_but_arithmetic(expr, reg):
    r = reg.execute("calculate", {"expression": expr or " "})
    assert r["ok"] is False and r["error"]["type"] in {"invalid_expression", "calculation_error", "invalid_arguments"}


def test_calculator_error_types():
    with pytest.raises(ToolError) as e: safe_eval("1/0")
    assert e.value.type == "calculation_error"
    with pytest.raises(ToolError) as e: safe_eval("abs(1)")
    assert e.value.type == "invalid_expression"


# ---------------------------------------------------------------- catalog / stock / policies
def test_check_stock(reg):
    d = reg.execute("check_stock", {"sku": "MS-VLV-0200"})["data"]
    assert d["name"] == "Brass Ball Valve 2in" and d["stock"] == 40 and d["in_stock"] and d["unit_price_inr"] == 1875
    r = reg.execute("check_stock", {"sku": "MS-VLV-9999"})
    assert r["error"]["type"] == "not_found" and "search_catalog" in r["error"]["message"]
    assert reg.execute("check_stock", {"sku": "valve"})["error"]["type"] == "invalid_arguments"


def test_search_catalog_filters(reg):
    all_ = reg.execute("search_catalog", {"query": "brass ball valve"})["data"]
    cheap = reg.execute("search_catalog", {"query": "brass ball valve", "filters": {"max_unit_price": 1000}})["data"]
    assert all_["count"] >= 2 and 0 < cheap["count"] < all_["count"]
    assert all(p["unit_price_inr"] <= 1000 for p in cheap["products"])
    assert reg.execute("search_catalog", {"query": "brass", "filters": {"category": "Pumps"}})["data"]["count"] == 0
    assert all(p["stock"] > 0 for p in reg.execute("search_catalog", {"query": "valve", "filters": {"in_stock_only": True}})["data"]["products"])
    assert reg.execute("search_catalog", {"query": "zzzqqq"})["data"]["hint"]
    assert reg.execute("search_catalog", {"query": "valve", "filters": {"colour": "red"}})["error"]["type"] == "invalid_arguments"


def test_search_policies_wraps_ch5_retriever(reg):
    d = reg.execute("search_policies", {"query": "return window for opened items"})["data"]
    assert d["passages"][0]["citation"] == "returns-update-2026.md#2" and any("supersedes" in n for n in d["notes"])
    old = reg.execute("search_policies", {"query": "return window for opened items", "as_of": "2026-01-01"})["data"]
    assert old["passages"][0]["citation"] == "returns.md#2"
    assert reg.execute("search_policies", {"query": "return window", "as_of": "last week"})["error"]["type"] == "invalid_arguments"


def test_unknown_tool_and_tool_bug_never_raise(reg):
    assert reg.execute("delete_everything", {})["error"]["type"] == "unknown_tool"
    reg.tools["check_stock"].fn = lambda a: 1 / 0
    r = reg.execute("check_stock", {"sku": "MS-VLV-0200"})
    assert r["ok"] is False and r["error"]["type"] == "tool_failure" and "ZeroDivisionError" in r["error"]["message"]


def test_every_call_is_logged_including_failures(tmp_path):
    reg = default_registry(ROOT / "data", tmp_path / "calls.jsonl")
    reg.execute("get_order", {"order_id": "MS-10422"}); reg.execute("get_order", {"order_id": "bad"}); reg.execute("nope", {})
    rows = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [(r["tool"], r["ok"]) for r in rows] == [("get_order", True), ("get_order", False), ("nope", False)]
    assert rows[1]["error"] == "invalid_arguments" and rows[0]["args"] == {"order_id": "MS-10422"} and rows[0]["ms"] >= 0


# ---------------------------------------------------------------- round trip
class Script:
    """Scripted model: returns the queued responses and records each request."""
    def __init__(self, *responses): self.q, self.requests = list(responses), []
    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        return self.q.pop(0)


def text(t, n=10): return _resp([_obj(type="text", text=t)], "end_turn", n)


def test_round_trip_structure(reg):
    use = _use("get_order", order_id="MS-10422")
    b = Script(_resp([_obj(type="text", text="Let me check."), use], "tool_use", 100), text("It is shipped."))
    rep = answer_with_tools("Where is MS-10422?", S, reg, backend=b)
    assert rep.text == "It is shipped." and rep.model_calls == 2 and len(rep.calls) == 1 and rep.calls[0].ok
    second = b.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"][1] == {"type": "tool_use", "id": use.id, "name": "get_order", "input": {"order_id": "MS-10422"}}
    tr = second[2]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == use.id and json.loads(tr["content"])["data"]["id"] == "MS-10422"
    assert b.requests[1]["tool_choice"] == {"type": "none"} and "tool_choice" not in b.requests[0]
    assert rep.input_tokens == 110 and rep.output_tokens == 80


def test_two_tools_at_once_are_all_answered_in_order(reg):
    a, c = _use("get_order", order_id="MS-10422"), _use("check_stock", sku="MS-VLV-0200")
    b = Script(_resp([a, c], "tool_use", 50), text("done"))
    rep = answer_with_tools("q", S, reg, backend=b)
    results = b.requests[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in results] == [a.id, c.id] and len(rep.calls) == 2 and rep.model_calls == 2


def test_tool_error_goes_back_as_is_error_result_and_answer_still_comes(reg):
    b = Script(_resp([_use("get_order", order_id="MS-99999")], "tool_use", 50), text("That order does not exist."))
    rep = answer_with_tools("q", S, reg, backend=b)
    tr = b.requests[1]["messages"][2]["content"][0]
    assert tr["is_error"] is True and json.loads(tr["content"])["error"]["type"] == "not_found"
    assert rep.text == "That order does not exist." and rep.calls[0].ok is False


def test_malformed_arguments_do_not_crash(reg, monkeypatch):
    monkeypatch.setenv("DESK_MOCK_TOOLS", "bad-args")
    rep = answer_with_tools("Where is order MS-10422?", S, reg, backend=MockBackend())
    assert rep.calls[0].ok is False and "could not complete" in rep.text


def test_no_tool_needed_is_a_single_model_call(reg):
    b = Script(text("Hello!"))
    rep = answer_with_tools("hi", S, reg, backend=b)
    assert rep.model_calls == 1 and rep.calls == [] and rep.text == "Hello!"


def test_second_round_requests_are_reported_not_served(reg):
    b = Script(_resp([_use("get_order", order_id="MS-10422")], "tool_use", 10),
               _resp([_use("check_stock", sku="MS-VLV-0200")], "tool_use", 10))
    rep = answer_with_tools("q", S, reg, backend=b)
    assert rep.unanswered_tool_requests == 1 and len(rep.calls) == 1 and "cannot make" in rep.text


# ---------------------------------------------------------------- CLI
def test_cli_tools_prints_trace_and_answer(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_DATA_DIR", str(ROOT / "data")); monkeypatch.setenv("DESK_TOOL_LOG", str(tmp_path / "t.jsonl"))
    assert cli.main(["ask", "--tools", "What is a 12% bulk discount on 340 units at ₹1,875 each?"]) == 0
    out = capsys.readouterr().out
    assert "tool> calculate(" in out and "76500" in out and "tool calls 1" in out and "MOCK PROVIDER" in out
