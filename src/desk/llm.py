"""One-shot LLM call with retry/backoff. Raw provider SDK only (no agent frameworks)."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable

import anthropic

from .config import Settings

SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of "
    "industrial supplies (valves, fittings, fasteners, pumps, safety gear, electrical items, tools, "
    "bearings, hoses). You help staff and customers with orders, products, and company policy. "
    "Be concise and professional. If you do not know something, say so plainly instead of guessing."
)


class DeskError(Exception):
    """A user-facing failure with a clear message."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int
    model: str
    cost_usd: float
    mock: bool = False


def estimate_cost(settings: Settings, input_tokens: int, output_tokens: int) -> float:
    return input_tokens * settings.price_in / 1e6 + output_tokens * settings.price_out / 1e6


RETRYABLE = (anthropic.RateLimitError, anthropic.APITimeoutError, anthropic.APIConnectionError, anthropic.InternalServerError)


class MockBackend:
    """Deterministic offline stand-in for the SDK. Never evidence of model quality.

    DESK_SIMULATE=429:N (or timeout:N / conn:N) makes the first N calls fail, to exercise retry logic.
    DESK_MOCK_LATENCY=<seconds> adds artificial latency.
    """

    def __init__(self) -> None:
        self.calls = 0
        spec = os.environ.get("DESK_SIMULATE", "")
        self.kind, _, n = spec.partition(":")
        self.fail_n = int(n) if n.isdigit() else 0
        self.last_request: dict | None = None

    def create(self, **kw):
        import httpx2 as httpx

        self.calls += 1
        self.last_request = kw
        time.sleep(float(os.environ.get("DESK_MOCK_LATENCY", 0)))
        if self.calls <= self.fail_n:
            req = httpx.Request("POST", "https://mock.invalid/v1/messages")
            if self.kind == "429":
                raise anthropic.RateLimitError("simulated 429", response=httpx.Response(429, request=req), body=None)
            if self.kind == "timeout":
                raise anthropic.APITimeoutError(request=req)
            raise anthropic.APIConnectionError(message="simulated network failure", request=req)
        if "tools" in kw and "operations agent" in kw.get("system", ""):  # agent-loop request (Ch7)
            from .mock_agent import mock_agent_response
            return mock_agent_response(kw)
        if "tools" in kw:  # tool-calling request: rule-based mock planner
            from .mock_tools import mock_tool_response
            return mock_tool_response(kw)
        if "output_config" in kw:  # structured-output request: answer with the rule-based mock extractor
            from .mock_extract import mock_response
            text = mock_response(kw)
            n_in = max(1, (len(kw.get("system", "")) + sum(len(m["content"]) for m in kw["messages"])) // 4)
            return _Obj(content=[_Obj(type="text", text=text)], usage=_Obj(input_tokens=n_in, output_tokens=max(1, len(text) // 4)))
        q = kw["messages"][-1]["content"]
        if "REWRITE_TASK" in kw.get("system", ""):
            from .mock_rag import mock_rewrite
            text = mock_rewrite(q)
            return _Obj(content=[_Obj(type="text", text=text)], usage=_Obj(input_tokens=max(1, len(q) // 4), output_tokens=max(1, len(text) // 4)))
        if "<context>" in kw.get("system", ""):
            from .mock_rag import mock_rag_answer
            text = mock_rag_answer(kw["system"], q)
            n_in = max(1, (len(kw["system"]) + len(q)) // 4)
            return _Obj(content=[_Obj(type="text", text=text)], usage=_Obj(input_tokens=n_in, output_tokens=max(1, len(text) // 4)))
        text = f"[MOCK PROVIDER - not a real model answer] You asked: {q}"
        n_in = max(1, (len(kw.get("system", "")) + len(q)) // 4)
        return _Obj(content=[_Obj(type="text", text=text)], usage=_Obj(input_tokens=n_in, output_tokens=max(1, len(text) // 4)))


    def stream(self, **kw):
        """Mimics `client.messages.stream(...)`: a context manager with .text_stream and .get_final_message()."""
        self.calls += 1
        self.last_request = kw
        if self.calls <= self.fail_n:
            self.calls -= 1  # reuse the failure path of create()
            self.create(**kw)
        msgs = kw["messages"]
        users = [m["content"] for m in msgs if m["role"] == "user"]
        if "<context>" in kw.get("system", ""):
            from .mock_rag import mock_rag_answer
            text = mock_rag_answer(kw["system"], users[-1])
            return _MockStream(text, max(1, (len(kw["system"]) + sum(len(m["content"]) for m in msgs)) // 4))
        text = (f"[MOCK PROVIDER - not a real model answer] I can see {len(msgs)} message(s) in this request "
                f"({len(users)} from you). Your latest message: {users[-1]}")
        n_in = max(1, (len(kw.get("system", "")) + sum(len(m["content"]) for m in msgs)) // 4)
        return _MockStream(text, n_in)


class _MockStream:
    def __init__(self, text: str, n_in: int) -> None:
        self.text, self.n_in = text, n_in
        self.text_stream = self._gen()

    def _gen(self):
        delay = float(os.environ.get("DESK_MOCK_TOKEN_DELAY", 0))
        for w in self.text.split(" "):
            time.sleep(delay)
            yield w + " "

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return _Obj(content=[_Obj(type="text", text=self.text)], usage=_Obj(input_tokens=self.n_in, output_tokens=max(1, len(self.text) // 4)))


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def make_backend(settings: Settings):
    if settings.provider == "mock":
        return MockBackend()
    if not settings.api_key:
        raise DeskError("ANTHROPIC_API_KEY is not set. Export it, put it in .env, or run with DESK_PROVIDER=mock for offline mode.")
    # max_retries=0: Desk owns the retry policy so it is visible, testable and capped at 3 attempts.
    client = anthropic.Anthropic(api_key=settings.api_key, timeout=settings.timeout_s, max_retries=0)
    return client.messages


def create_with_retry(backend, params: dict, settings: Settings, sleep: Callable[[float], None] = time.sleep):
    """One model call with the shared retry policy. Returns (response, attempts, latency_of_successful_call)."""
    last: Exception | None = None
    for attempt in range(1, settings.max_attempts + 1):
        t0 = time.perf_counter()
        try:
            resp = backend.create(**params)
        except RETRYABLE as exc:
            last = exc
            if attempt < settings.max_attempts:
                sleep(settings.base_backoff_s * (2 ** (attempt - 1)))  # 1s, 2s, ...
                continue
            break
        except anthropic.AuthenticationError as exc:
            raise DeskError("Authentication failed: check ANTHROPIC_API_KEY.") from exc
        except anthropic.APIStatusError as exc:
            raise DeskError(f"The API rejected the request (HTTP {exc.status_code}): {exc.message}") from exc
        return resp, attempt, time.perf_counter() - t0
    kind = {anthropic.RateLimitError: "was rate limited (HTTP 429)", anthropic.APITimeoutError: "timed out",
            anthropic.APIConnectionError: "was unreachable (network error)"}.get(type(last), f"failed ({type(last).__name__})")
    raise DeskError(f"The model service {kind}; gave up after {settings.max_attempts} attempts.")


def ask(question: str, settings: Settings, *, backend=None, model: str | None = None, temperature: float | None = None,
        sleep: Callable[[float], None] = time.sleep) -> Reply:
    if not question.strip():
        raise DeskError("Question is empty.")
    backend = backend or make_backend(settings)
    model = model or settings.model
    params: dict = dict(model=model, max_tokens=1024, system=SYSTEM_PROMPT, messages=[{"role": "user", "content": question}])
    if temperature is not None:
        # anthropic 2.17.0's create()/stream() have no `temperature` keyword (TypeError), so it goes in the body.
        params["extra_body"] = {"temperature": temperature}
    resp, attempts, latency = create_with_retry(backend, params, settings, sleep)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    u = resp.usage
    return Reply(text, u.input_tokens, u.output_tokens, latency, attempts, model,
                 estimate_cost(settings, u.input_tokens, u.output_tokens), mock=settings.provider == "mock")
