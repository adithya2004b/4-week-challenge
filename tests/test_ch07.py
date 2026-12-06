import inspect
import json
import re
from pathlib import Path

import anthropic
import pytest

from desk import cli
from desk.agent import AGENT_SYSTEM, Limits, format_step, run_agent
from desk.config import Settings
from desk.llm import MockBackend
from desk.mock_tools import _obj, _resp, _use
from desk.tools import default_registry

ROOT = Path(__file__).resolve().parent.parent
S = Settings(provider="mock", api_key=None, model="m", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=0.0)
APEX = "For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause."


@pytest.fixture
def reg(tmp_path):
    return default_registry(ROOT / "data", tmp_path / "calls.jsonl", agent=True, outbox=tmp_path / "outbox")


class Script:
    def __init__(self, *responses): self.q, self.requests = list(responses), []
    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        return self.q.pop(0)


def text(t, n=10): return _resp([_obj(type="text", text=t)], "end_turn", n)
def calls(*c, n=10): return _resp(list(c), "tool_use", n)


# ---------------------------------------------------------------- the loop
def test_loop_runs_until_the_model_stops_asking_for_tools(reg):
    b = Script(calls(_use("get_order", order_id="MS-10422")), calls(_use("check_stock", sku="MS-VLV-0200")), text("All done."))
    r = run_agent("task", S, reg, backend=b)
    assert r.status == "finished" and r.text == "All done." and len(r.steps) == 3 and r.tool_calls == 2
    msgs = b.requests[2]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]       # history keeps growing, results fed back
    assert msgs[2]["content"][0]["type"] == "tool_result" and msgs[4]["content"][0]["type"] == "tool_result"
    assert all("tool_choice" not in q for q in b.requests)                                        # unlike Ch6 the model may keep going


def test_a_later_step_depends_on_an_earlier_result(reg):
    """The reason for the loop: the second call's argument comes from the first call's result (Ch6 could not do this)."""
    first = reg.execute("find_orders", {"customer": "Apex", "min_days_late": 6})["data"]["orders"][0]["id"]
    b = Script(calls(_use("find_orders", customer="Apex", min_days_late=6)), calls(_use("get_order", order_id=first)), text("ok"))
    r = run_agent("t", S, reg, backend=b)
    assert r.status == "finished" and r.steps[1].calls[0].args == {"order_id": first}


def test_tool_errors_are_fed_back_and_the_loop_recovers(reg):
    b = Script(calls(_use("get_order", order_id="10422")), calls(_use("get_order", order_id="MS-10422")), text("fixed"))
    r = run_agent("t", S, reg, backend=b)
    err = json.loads(b.requests[1]["messages"][2]["content"][0]["content"])
    assert err["error"]["type"] == "invalid_arguments" and b.requests[1]["messages"][2]["content"][0]["is_error"] is True
    assert r.status == "finished" and [c.ok for s in r.steps for c in s.calls] == [False, True]


def test_request_matches_real_sdk_signature(reg):
    b = Script(text("hi"))
    run_agent("t", S, reg, backend=b)
    mb = MockBackend(); run_agent("Where is MS-10422?", S, reg, backend=mb)
    inspect.signature(anthropic.Anthropic(api_key="x").messages.create).bind(**mb.last_request)


# ---------------------------------------------------------------- Apex task end to end
def test_apex_task_completes_end_to_end(reg, tmp_path):
    r = run_agent(APEX, S, reg, backend=MockBackend())
    assert r.status == "finished" and 4 <= len(r.steps) <= 8
    drafts = sorted((tmp_path / "outbox").glob("draft-*.txt"))
    assert len(drafts) == 6 and len(r.drafts) == 6
    expected = {o["id"] for o in reg.execute("find_orders", {"customer": "Apex Industries", "min_days_late": 6})["data"]["orders"]}
    seen = set()
    for d in drafts:
        body = d.read_text()
        oid = re.search(r"order (MS-\d{5})", body).group(1); seen.add(oid)
        assert body.startswith("DRAFT - NOT SENT") and "To: purchasing@apex.example" in body
        assert "[delay-and-compensation.md#2]" in body and "clause 2" in body
        for sku, stock in re.findall(r"x (MS-[A-Z]{3}-\d{4}): (\d+) now in stock", body):             # stock figures match the catalog
            assert reg.execute("check_stock", {"sku": sku})["data"]["stock"] == int(stock)
    assert seen == expected
    names = [c.name for s in r.steps for c in s.calls]
    assert names.count("find_orders") == 1 and names.count("search_policies") == 1 and names.count("draft_email") == 6   # agentic RAG: searched once, when it decided to
    assert "Nothing was sent" in r.text


def test_agentic_rag_is_just_a_tool_the_model_chooses_to_call(reg):
    r = run_agent("Where is MS-10422?", S, reg, backend=MockBackend())
    assert [c.name for s in r.steps for c in s.calls] == ["get_order"]            # no policy search because none was needed


def test_nothing_is_ever_sent():
    import desk.tools
    src = Path(desk.tools.__file__).read_text()
    assert "smtplib" not in src and "sendmail" not in src.lower() and "requests" not in src


# ---------------------------------------------------------------- stop conditions
def endless():
    return Script(*[calls(_use("get_order", order_id=f"MS-{10001 + i}"), n=1000) for i in range(100)])


def test_stops_on_max_steps_and_reports_what_it_did(reg):
    r = run_agent("t", S, reg, backend=endless(), limits=Limits(max_steps=3))
    assert r.status == "max_steps" and len(r.steps) == 3 and r.tool_calls == 3
    assert "STOPPED EARLY (max_steps)" in r.text and "get_order x3" in r.text and "NOT complete" in r.text


def test_stops_on_token_budget(reg):
    r = run_agent("t", S, reg, backend=endless(), limits=Limits(max_tokens=2500))
    assert r.status == "token_budget" and len(r.steps) == 3 and "budget 2500" in r.detail     # checked before each call: overshoot <= one step


def test_stops_on_cost_budget(reg):
    r = run_agent("t", S, reg, backend=endless(), limits=Limits(max_cost_usd=0.005))
    assert r.status == "cost_budget" and "$" in r.detail


def test_stops_on_wall_clock_timeout(reg):
    t = iter(range(0, 1000, 20))
    r = run_agent("t", S, reg, backend=endless(), limits=Limits(timeout_s=50), clock=lambda: float(next(t)))
    assert r.status == "timeout" and "limit 50s" in r.detail and len(r.steps) >= 1


def test_repeat_detector_allows_two_stops_on_third(reg):
    same = lambda: calls(_use("get_order", order_id="MS-10422"))
    r = run_agent("t", S, reg, backend=Script(same(), same(), same(), same()))
    assert r.status == "repeated_call" and r.tool_calls == 2 and "3 times" in r.detail
    assert "REPEATED" not in r.text and "refused repeated call" in format_step(r.steps[-1])


def test_repeat_detector_ignores_argument_order(reg):
    a = lambda: calls(_use("search_catalog", query="valve", filters={"category": "Valves", "in_stock_only": True}))
    b = lambda: calls(_use("search_catalog", filters={"in_stock_only": True, "category": "Valves"}, query="valve"))
    r = run_agent("t", S, reg, backend=Script(a(), b(), a(), a()))
    assert r.status == "repeated_call"


def test_different_arguments_are_not_repeats(reg):
    b = Script(*[calls(_use("get_order", order_id=f"MS-{10001 + i}")) for i in range(5)], text("done"))
    assert run_agent("t", S, reg, backend=b).status == "finished"


def test_impossible_task_stops_on_budget_and_reports_partial_work(reg):
    r = run_agent("Check the stock of every SKU in the entire catalog.", S, reg, backend=MockBackend(), limits=Limits(max_steps=8))
    assert r.status == "max_steps" and r.tool_calls == 8 and "check_stock" in r.text and "NOT complete" in r.text
    r2 = run_agent("Check the stock of every SKU in the entire catalog.", S, reg, backend=MockBackend(), limits=Limits(max_tokens=9000))
    assert r2.status == "token_budget" and 3 <= len(r2.steps) <= 6


def test_partial_report_lists_drafts_already_saved(reg):
    r = run_agent(APEX, S, reg, backend=MockBackend(), limits=Limits(max_steps=5))      # stops after the drafts are requested but before the final report? 5 steps = all work, no final
    assert r.status == "max_steps" and len(r.drafts) == 6 and "draft-0001" in r.text and "nothing was sent" in r.text


def test_provider_outage_ends_the_run_cleanly(reg):
    class Down:
        def create(self, **kw):
            raise anthropic.APIConnectionError(message="down", request=__import__("httpx2").Request("POST", "http://x"))
    r = run_agent("t", S, reg, backend=Down(), sleep=lambda s: None)
    assert r.status == "error" and "unreachable" in r.detail and r.steps == []


# ---------------------------------------------------------------- trace
def test_trace_is_readable(reg):
    shown = []
    r = run_agent("Where is MS-10422?", S, reg, backend=MockBackend(), on_step=lambda s: shown.append(format_step(s)))
    out = "\n".join(shown)
    assert len(shown) == len(r.steps) == 2
    assert "step  1" in out and "get_order(order_id='MS-10422')" in out and re.search(r"-> \d+ chars", out) and "cumulative" in out and "final answer" in out


# ---------------------------------------------------------------- new tools
def test_find_orders_filters(reg):
    apex = reg.execute("find_orders", {"customer": "apex"})["data"]
    late = reg.execute("find_orders", {"customer": "apex", "min_days_late": 6})["data"]
    assert apex["count"] == 32 and late["count"] == 6 and all(o["days_late"] >= 6 for o in late["orders"])
    assert reg.execute("find_orders", {"status": "cancelled"})["data"]["count"] > 0
    capped = reg.execute("find_orders", {"limit": 5})["data"]
    assert capped["returned"] == 5 and capped["truncated"] is True and capped["count"] == 500
    assert reg.execute("find_orders", {"status": "lost"})["error"]["type"] == "invalid_arguments"
    assert reg.execute("find_orders", {"limit": 1000})["error"]["type"] == "invalid_arguments"


def test_get_order_now_returns_contact_email(reg):
    assert reg.execute("get_order", {"order_id": "MS-10037"})["data"]["contact_email"] == "purchasing@apex.example"


def test_draft_email_saves_and_validates(reg, tmp_path):
    ok = reg.execute("draft_email", {"to": "a@b.example", "subject": "Hello there", "body": "This is a long enough body for a draft."})
    assert ok["ok"] and ok["data"]["sent"] is False and ok["data"]["draft_id"] == "draft-0001"
    assert (tmp_path / "outbox/draft-0001.txt").read_text().startswith("DRAFT - NOT SENT\nTo: a@b.example\nSubject: Hello there")
    assert reg.execute("draft_email", {"to": "c@d.example", "subject": "Second one", "body": "x" * 25})["data"]["draft_id"] == "draft-0002"
    for bad in [dict(to="nobody"), dict(to="a@b.example, c@d.example"), dict(to="a@b.example\nBcc: x@y.z"), dict(subject="Two\nlines"), dict(body="short")]:
        args = {"to": "a@b.example", "subject": "Fine subject", "body": "x" * 25, **bad}
        assert reg.execute("draft_email", args)["ok"] is False
    assert len(list((tmp_path / "outbox").glob("*.txt"))) == 2


def test_ch6_registry_is_unchanged_without_agent_flag():
    names = {t["name"] for t in default_registry(ROOT / "data").schemas()}
    assert names == {"get_order", "search_catalog", "check_stock", "calculate", "search_policies"}


# ---------------------------------------------------------------- CLI
def test_cli_run_exit_codes_and_trace_file(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("DESK_TOOL_LOG", str(tmp_path / "t.jsonl")); monkeypatch.setenv("DESK_OUTBOX", str(tmp_path / "ob"))
    tf = tmp_path / "trace.jsonl"
    assert cli.main(["run", "Where is MS-10422?", "--trace-file", str(tf)]) == 0
    out = capsys.readouterr().out
    assert "status finished" in out and "MOCK PROVIDER" in out
    rows = [json.loads(l) for l in tf.read_text().splitlines()]
    assert rows[0]["calls"][0]["tool"] == "get_order" and rows[-1]["calls"] == []
    assert cli.main(["run", "Check the stock of every SKU in the entire catalog.", "--max-steps", "3"]) == 2
    assert "STOPPED EARLY (max_steps)" in capsys.readouterr().out


def test_system_prompt_forbids_sending_and_guessing():
    p = AGENT_SYSTEM.lower()
    assert "nothing is ever sent" in p and "never invent" in p and "operations agent" in p
