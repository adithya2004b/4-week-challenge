"""Rule-based stand-in for a model, used ONLY offline to exercise the extraction/repair/eval plumbing.

It is a regex heuristic, not an LLM: accuracy numbers produced with it say nothing about model quality.
DESK_MOCK_BAD controls failure injection:
  invalid-first : the first attempt for every email is malformed (prose-wrapped JSON); repairs succeed
  bad-sku-first : first attempt has an invalid SKU format (schema-level validation failure); repairs succeed
  always        : every attempt is invalid (so the email must land in needs_review)
"""
from __future__ import annotations

import json
import os
import re

SKU = re.compile(r"MS-[A-Z]{3}-\d{4}")
ORDER = re.compile(r"MS-\d{5}")
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _guess(email: str) -> dict:
    head, _, body = email.partition("\n\n")
    subj = re.search(r"^Subject: (.*)$", head, re.M).group(1)
    sender = re.search(r"^From: ([^<]+)<", head, re.M).group(1).strip()
    sent = re.search(r"^Date: (\d{4})-(\d\d)-(\d\d)", head, re.M)
    low = (subj + " " + body).lower()
    intents = []
    if re.search(r"\bwhere is|status|eta\b|tracking|has my .* shipped", low): intents.append("status")
    if re.search(r"\border\b|need|please supply|please send|pls send|reorder|want \d|we want", low) and not re.search(r"^(where|what is the eta)", low): intents.append("order")
    if re.search(r"\breturn|refund|send back", low): intents.append("return")
    if re.search(r"late|damaged|crushed|wrong|disappointed|awful|nobody replied|overcharged|failed|unacceptable", low): intents.append("complaint")
    intents = list(dict.fromkeys(intents)) or ["other"]
    if subj.lower().startswith("where") and "status" in intents: intents = ["status"] + [i for i in intents if i != "status"]
    primary, secondary = intents[0], intents[1:]
    lines = []
    for q, s in re.findall(r"(\d+)\s*x\s*(MS-[A-Z]{3}-\d{4})", body):
        lines.append({"sku": s, "description": None, "quantity": int(q), "unit": None, "for_intent": primary if primary in ("order", "return") else "order"})
    oids = list(dict.fromkeys(ORDER.findall(body)))
    d = None
    m = re.search(r"by (\d{1,2}) (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", low) or re.search(r"required by (\d{1,2}) (\w{3})", low)
    if m and sent and m.group(2)[:3] in MONTHS:
        d = f"{sent.group(1)}-{MONTHS[m.group(2)[:3]]:02d}-{int(m.group(1)):02d}"
    iso = re.search(r"date: (\d{4}-\d\d-\d\d)", low)
    if iso: d = iso.group(1)
    cust = None
    sig = re.findall(r"^([A-Z][\w&. ]+(?:Ltd|Industries|Works|Services|Steelworks|Hydraulics|Engineering|Systems|Pumps Pvt Ltd))\s*$", body, re.M)
    if sig: cust = sig[-1].strip()
    else:
        c = re.search(r",\s*([A-Z][\w ]+(?:Ltd|Industries|Works|Services|Steelworks|Hydraulics|Engineering|Systems))\b", body)
        cust = c.group(1) if c else sender
    urgency = "critical" if re.search(r"plant is down|line stopped", low) else "high" if re.search(r"urgent|asap|by friday", low) else "normal"
    return {"customer": cust, "intent": primary, "secondary_intents": secondary, "order_ids": oids, "line_items": lines,
            "requested_date": d, "urgency": urgency, "confidence": 0.55}


def mock_response(params: dict) -> str:
    mode = os.environ.get("DESK_MOCK_BAD", "")
    msgs = params["messages"]
    repair = len(msgs) > 1
    email = msgs[0]["content"]
    good = _guess(email)
    if mode == "always" or (not repair and mode in ("invalid-first", "bad-sku-first")):
        if mode == "bad-sku-first":
            bad = json.loads(json.dumps(good))
            bad["line_items"] = bad["line_items"] or [{"sku": "valve-2in", "description": None, "quantity": 1, "unit": None, "for_intent": bad["intent"]}]
            bad["line_items"][0]["sku"] = "valve-2in"
            return json.dumps(bad)
        return "Sure! Here is the data you asked for: " + json.dumps(good)[:-1]  # prose wrapper + truncated JSON
    return json.dumps(good)
