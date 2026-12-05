"""Challenge 6: ONE round of tool calling.

request -> model emits tool call(s) -> we validate + execute ALL of them -> results go back -> model writes the final answer.
Deliberately NOT a loop: if a task needs the result of one call to decide the next, this cannot do it (that is Challenge 7's job).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import Settings
from .llm import create_with_retry, estimate_cost, make_backend
from .tools import ToolRegistry

TOOL_SYSTEM = """\
You are Desk, the customer-operations assistant for Meridian Supply Co. (B2B industrial supplies). Answer using the tools; do not guess.
- Order facts (status, dates, carrier, totals, lines): call get_order. Never state order details you did not get from a tool.
- Product, price or stock questions: call search_catalog / check_stock. Never invent SKUs or prices.
- ANY arithmetic (totals, discounts, percentages): call calculate; do not compute in your head.
- Policy questions: call search_policies and quote only what it returns, citing ids like [returns-update-2026.md#2]. If two policies differ, use the one the tool says supersedes the other and say so.
- If several independent lookups are needed, request them together in one step.
- If a tool returns an error, say plainly what failed and what the user could do. If the tools cannot answer, say so; do not make something up.
Be concise and professional."""


@dataclass
class ToolCallRecord:
    id: str
    name: str
    args: dict
    ok: bool
    ms: float
    result_chars: int


@dataclass
class ToolReply:
    text: str
    calls: list[ToolCallRecord] = field(default_factory=list)
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    model: str = ""
    mock: bool = False
    unanswered_tool_requests: int = 0   # tool calls the model asked for AFTER the single round (we cannot serve them)


def _blocks(resp) -> list[dict]:
    out = []
    for b in resp.content:
        if getattr(b, "type", "") == "text":
            out.append({"type": "text", "text": b.text})
        elif getattr(b, "type", "") == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
    return out


def _text(resp) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def answer_with_tools(question: str, settings: Settings, registry: ToolRegistry, *, backend=None, model: str | None = None,
                      history: list[dict] | None = None, sleep: Callable[[float], None] = time.sleep) -> ToolReply:
    backend = backend or make_backend(settings)
    model = model or settings.model
    rep = ToolReply(text="", model=model, mock=settings.provider == "mock")
    messages = list(history or []) + [{"role": "user", "content": question}]
    tools = registry.schemas()
    t0 = time.perf_counter()

    def call(extra: dict):
        params = dict(model=model, max_tokens=1024, system=TOOL_SYSTEM, messages=list(messages), tools=tools, **extra)
        resp, _, _ = create_with_retry(backend, params, settings, sleep)
        rep.model_calls += 1
        rep.input_tokens += resp.usage.input_tokens
        rep.output_tokens += resp.usage.output_tokens
        rep.cost_usd += estimate_cost(settings, resp.usage.input_tokens, resp.usage.output_tokens)
        return resp

    resp = call({})
    uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
    if not uses:                              # answered directly, no tools needed
        rep.text, rep.latency_s = _text(resp), time.perf_counter() - t0
        return rep

    messages.append({"role": "assistant", "content": _blocks(resp)})
    results = []
    for u in uses:                            # every requested call is executed and answered, in order, even when there are several
        t1 = time.perf_counter()
        r = registry.execute(u.name, dict(u.input) if isinstance(u.input, dict) else u.input)
        payload = json.dumps(r, ensure_ascii=False, default=str)
        rep.calls.append(ToolCallRecord(u.id, u.name, dict(u.input) if isinstance(u.input, dict) else {}, r["ok"], (time.perf_counter() - t1) * 1000, len(payload)))
        results.append({"type": "tool_result", "tool_use_id": u.id, "content": payload, **({} if r["ok"] else {"is_error": True})})
    messages.append({"role": "user", "content": results})

    final = call({"tool_choice": {"type": "none"}})     # one round only: the model must now answer in words
    rep.unanswered_tool_requests = sum(1 for b in final.content if getattr(b, "type", "") == "tool_use")
    rep.text = _text(final) or "(The model asked for more tool calls, which this single-round implementation cannot make.)"
    rep.latency_s = time.perf_counter() - t0
    return rep
