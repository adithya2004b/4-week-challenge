"""Rule-based stand-in for a model running inside the agent loop. NOT an LLM.

Each step it reads the tool calls and results already in the message history and chooses the next calls, so the loop, its stop conditions and the
trace can be exercised offline. Scenarios (picked from the task text; DESK_MOCK_AGENT overrides):
  apex     : delayed-order apology workflow  find_orders -> get_order -> check_stock -> search_policies -> draft_email x N -> report
  endless  : "every SKU" task that can never finish (one check_stock per step across the whole catalog)  -> must stop on a budget
  repeat   : keeps requesting the same call (DESK_MOCK_AGENT=repeat)  -> must stop on the repeat detector
  lookup   : get_order for any order ids in the task, then report
Any decision it makes is derived from history, not from a fixed script of step numbers.
"""
from __future__ import annotations

import json
import os
import re

from .mock_tools import _obj, _resp, _use

WORDS = ["valve", "fitting", "bolt", "pump", "safety", "hazard", "cable", "wrench", "bearing", "hose", "gasket", "filter"]


def _history(msgs: list[dict]):
    """-> (task, [(name, input, parsed_result)]) in call order."""
    names, out = {}, []
    for m in msgs[1:]:
        if isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_use":
                    names[b["id"]] = (b["name"], b["input"])
                elif b.get("type") == "tool_result" and b["tool_use_id"] in names:
                    n, i = names[b["tool_use_id"]]
                    out.append((n, i, json.loads(b["content"])))
    return msgs[0]["content"], out


def _ok(res, name):
    return [(i, r["data"]) for n, i, r in res if n == name and r["ok"]]


def mock_agent_response(kw: dict):
    msgs = kw["messages"]
    n_in = max(1, (len(kw.get("system", "")) + len(json.dumps(msgs, default=str)) + len(json.dumps(kw.get("tools", [])))) // 4)
    task, res = _history(msgs)
    mode = os.environ.get("DESK_MOCK_AGENT") or ("endless" if re.search(r"every (sku|product)|entire catalog|whole catalog", task, re.I)
                                                 else "apex" if re.search(r"delayed|apolog", task, re.I) else "lookup")
    say = lambda t: _resp([_obj(type="text", text="[MOCK PROVIDER - rule-based stand-in, not a model] " + t)], "end_turn", n_in, 60)
    calls = lambda *c: _resp(list(c), "tool_use", n_in, 40 + 15 * len(c))

    if mode == "repeat":
        return calls(_use("get_order", order_id="MS-10422"))

    if mode == "endless":
        seen_skus = {i["sku"] for n, i, r in res if n == "check_stock"}
        known = [p["sku"] for _, d in _ok(res, "search_catalog") for p in d["products"]]
        todo = [s for s in dict.fromkeys(known) if s not in seen_skus]
        if todo:
            return calls(_use("check_stock", sku=todo[0]))               # one SKU per step
        used = {i["query"] for n, i, r in res if n == "search_catalog"}
        nxt = next((w for w in WORDS if w not in used), None)
        return calls(_use("search_catalog", query=nxt)) if nxt else say("Checked every SKU I could find.")

    if mode == "lookup":
        ids = list(dict.fromkeys(re.findall(r"MS-\d{5}", task)))
        have = {i["order_id"] for i, _ in _ok(res, "get_order")}
        miss = [x for x in ids if x not in have]
        if miss:
            return calls(*[_use("get_order", order_id=x) for x in miss])
        if ids:
            return say(" ".join(f"{d['id']}: {d['status']}, {d['days_late']} day(s) late." for _, d in _ok(res, "get_order")))
        return say("I do not need a tool for that.")

    # ---- apex: derive every next step from what has already been learned
    cust = next((c for c in ("Apex Industries",) if c.lower() in task.lower()), None) or "Apex Industries"
    found = _ok(res, "find_orders")
    if not found:
        return calls(_use("find_orders", customer=cust, min_days_late=6))
    ids = [o["id"] for o in found[0][1]["orders"]]
    got = {d["id"]: d for _, d in _ok(res, "get_order")}
    if any(x not in got for x in ids):
        return calls(*[_use("get_order", order_id=x) for x in ids if x not in got])
    skus = list(dict.fromkeys(l["sku"] for d in got.values() for l in d["lines"]))
    stocked = {i["sku"]: d for i, d in _ok(res, "check_stock")}
    # a check_stock that errored still counts as "tried": do not loop on it
    tried = {i["sku"] for n, i, r in res if n == "check_stock"}
    if any(s not in tried for s in skus):
        return calls(*[_use("check_stock", sku=s) for s in skus if s not in tried])
    pol = _ok(res, "search_policies")
    if not pol:
        return calls(_use("search_policies", query="delay apology clause compensation for delayed orders"))
    cite = next((p["citation"] for p in pol[0][1]["passages"] if "apolog" in p["text"].lower()), pol[0][1]["passages"][0]["citation"] if pol[0][1]["passages"] else "policy")
    drafted = " ".join(i["body"] for i, _ in _ok(res, "draft_email"))
    todo = [x for x in ids if x not in drafted]
    if todo:
        out = []
        for x in todo:
            d = got[x]
            lines = "\n".join(f"- {l['qty']} x {l['sku']}: " + (f"{stocked[l['sku']]['stock']} now in stock" if l["sku"] in stocked else "stock could not be checked") for l in d["lines"])
            body = (f"Dear {d['customer']} team,\n\nWe apologise that order {d['id']} (promised {d['promised_date']}) was {d['days_late']} days late. "
                    f"Under clause 2 of our Delay and Compensation Policy [{cite}] you are entitled to a written apology and a credit note.\n\nCurrent stock for your items:\n{lines}\n\nRegards,\nMeridian Supply Co. Customer Operations")
            out.append(_use("draft_email", to=d["contact_email"], subject=f"Apology for delayed order {d['id']}", body=body))
        return calls(*out)
    return say(f"Checked {len(ids)} delayed Apex orders ({', '.join(ids)}), looked up stock for {len(skus)} SKU(s), and saved {len(_ok(res, 'draft_email'))} draft apology email(s) citing [{cite}]. Nothing was sent.")
