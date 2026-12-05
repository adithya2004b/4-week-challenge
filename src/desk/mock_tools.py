"""Rule-based stand-in for a tool-calling model. It is NOT a model: it pattern-matches the question to pick tools and then
summarises whatever the tools returned. It exists so the round trip, validation, parallel calls and error paths can be tested offline.
DESK_MOCK_TOOLS=bad-args makes it send malformed arguments to exercise the error path."""
from __future__ import annotations

import json
import os
import re
from itertools import count

_ids = count(1)


def _obj(**kw):
    return type("O", (), kw)()


def _use(name: str, **inp):
    return _obj(type="tool_use", id=f"toolu_mock_{next(_ids)}", name=name, input=inp)


def _resp(content, stop, n_in, n_out=40):
    return _obj(content=content, stop_reason=stop, usage=_obj(input_tokens=n_in, output_tokens=n_out))


def mock_tool_response(kw: dict):
    msgs = kw["messages"]
    n_in = max(1, (len(kw.get("system", "")) + len(json.dumps(msgs, default=str)) + len(json.dumps(kw.get("tools", [])))) // 4)
    last = msgs[-1]
    if isinstance(last["content"], list) and last["content"] and isinstance(last["content"][0], dict) and last["content"][0].get("type") == "tool_result":
        parts = []
        for tr in last["content"]:
            r = json.loads(tr["content"])
            if r["ok"]:
                d = r["data"]
                if "lines" in d: parts.append(f"Order {d['id']} ({d['customer']}) is {d['status']}, {d['days_late']} day(s) late as of {d['days_late_as_of']}, carrier {d['carrier']}.")
                elif "passages" in d: parts.append("Policy: " + (d["passages"][0]["text"][:160] if d["passages"] else "no passage found") + (f" [{d['passages'][0]['citation']}]" if d["passages"] else ""))
                elif "result" in d: parts.append(f"{d['expression']} = {d['result']}")
                elif "products" in d: parts.append(f"{d['count']} product(s) found" + (f", e.g. {d['products'][0]['sku']} at INR {d['products'][0]['unit_price_inr']}" if d["products"] else ""))
                elif "in_stock" in d: parts.append(f"{d['sku']}: {d['stock']} in stock.")
            else:
                parts.append(f"I could not complete a lookup: {r['error']['message']}")
        return _resp([_obj(type="text", text="[MOCK PROVIDER - rule-based stand-in, not a model] " + " ".join(parts))], "end_turn", n_in)
    q = last["content"] if isinstance(last["content"], str) else ""
    calls = []
    bad = os.environ.get("DESK_MOCK_TOOLS") == "bad-args"
    for oid in dict.fromkeys(re.findall(r"MS-\d{5}", q)):
        calls.append(_use("get_order", order_id=oid[3:] if bad else oid))
    for sku in dict.fromkeys(re.findall(r"MS-[A-Z]{3}-\d{4}", q)):
        calls.append(_use("check_stock", sku=sku))
    m = re.search(r"(\d+(?:\.\d+)?)\s*%.*?(\d[\d,]*)\s*units?.*?[₹]\s?([\d,]+)", q)
    if m:
        pct, units, price = m.group(1), m.group(2).replace(",", ""), m.group(3).replace(",", "")
        calls.append(_use("calculate", expression=f"{units} * {price} * {pct} / 100"))
    if re.search(r"\b(return|warranty|policy|shipping|refund|window|discount tiers?)\b", q, re.I):
        calls.append(_use("search_policies", query=q[:200]))
    if re.search(r"\b(valve|pump|bolt|catalog|price of)\b", q, re.I) and not re.findall(r"MS-[A-Z]{3}-\d{4}", q):
        calls.append(_use("search_catalog", query=re.sub(r"[^\w\s.-]", "", q)[:60]))
    if calls:
        return _resp(calls, "tool_use", n_in)
    return _resp([_obj(type="text", text="[MOCK PROVIDER - rule-based stand-in, not a model] I do not need a tool for that.")], "end_turn", n_in)
