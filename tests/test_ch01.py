import dataclasses

import anthropic
import httpx2 as httpx
import pytest

from desk import cli
from desk.config import Settings
from desk.llm import DeskError, MockBackend, ask, estimate_cost

S = Settings(provider="mock", api_key=None, model="test-model", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=1.0)


class Seq:
    """Backend that yields a scripted sequence of exceptions/responses and records calls."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def create(self, **kw):
        self.calls += 1
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def ok(text="hi", i=10, o=5):
    ns = lambda **k: type("O", (), k)()
    return ns(content=[ns(type="text", text=text)], usage=ns(input_tokens=i, output_tokens=o))


def rate_limit():
    return anthropic.RateLimitError("429", response=httpx.Response(429, request=httpx.Request("POST", "http://x")), body=None)


def test_basic_reply_has_usage_and_cost():
    r = ask("hello", S, backend=Seq(ok("answer", 1000, 500)))
    assert r.text == "answer" and (r.input_tokens, r.output_tokens) == (1000, 500)
    assert r.cost_usd == pytest.approx(1000 * 3 / 1e6 + 500 * 15 / 1e6)
    assert r.latency_s >= 0 and r.attempts == 1


def test_footer_present_on_every_call(capsys, monkeypatch):
    monkeypatch.setenv("DESK_PROVIDER", "mock")
    assert cli.main(["ask", "--no-rag", "What do you do?"]) == 0
    out = capsys.readouterr().out
    assert "tokens in" in out and "latency" in out and "est. cost $" in out and "MOCK PROVIDER" in out


def test_retry_then_success_with_exponential_backoff():
    sleeps = []
    b = Seq(rate_limit(), rate_limit(), ok())
    r = ask("q", S, backend=b, sleep=sleeps.append)
    assert b.calls == 3 and r.attempts == 3 and sleeps == [1.0, 2.0]


def test_gives_up_after_three_attempts_with_clear_message():
    sleeps = []
    b = Seq(rate_limit(), rate_limit(), rate_limit(), ok())
    with pytest.raises(DeskError) as e:
        ask("q", S, backend=b, sleep=sleeps.append)
    assert b.calls == 3 and sleeps == [1.0, 2.0]
    assert "rate limited" in str(e.value) and "3 attempts" in str(e.value)


@pytest.mark.parametrize("kind,word", [("429", "rate limited"), ("timeout", "timed out"), ("conn", "unreachable")])
def test_simulated_failures_via_env(monkeypatch, kind, word):
    monkeypatch.setenv("DESK_SIMULATE", f"{kind}:99")
    s = dataclasses.replace(S, base_backoff_s=0.0)
    with pytest.raises(DeskError, match=word):
        ask("q", s, backend=MockBackend())


def test_cli_forced_429_exits_nonzero_with_message(capsys, monkeypatch):
    monkeypatch.setenv("DESK_PROVIDER", "mock")
    monkeypatch.setenv("DESK_SIMULATE", "429:99")
    monkeypatch.setenv("DESK_BACKOFF_S", "0")
    assert cli.main(["ask", "--no-rag", "hi"]) == 1
    assert "gave up after 3 attempts" in capsys.readouterr().err


def test_non_retryable_error_fails_fast():
    resp = httpx.Response(400, request=httpx.Request("POST", "http://x"))
    b = Seq(anthropic.BadRequestError("bad", response=resp, body=None), ok())
    with pytest.raises(DeskError, match="HTTP 400"):
        ask("q", S, backend=b, sleep=lambda s: None)
    assert b.calls == 1


def test_missing_key_message(monkeypatch):
    s = dataclasses.replace(S, provider="anthropic")
    with pytest.raises(DeskError, match="ANTHROPIC_API_KEY"):
        ask("q", s)


def test_model_and_temperature_flags_reach_the_request():
    mb = MockBackend()
    r = ask("q", S, backend=mb, model="other-model", temperature=0.0)
    assert mb.last_request["model"] == "other-model" and mb.last_request["extra_body"] == {"temperature": 0.0} and r.model == "other-model"
    mb2 = MockBackend()
    ask("q", S, backend=mb2)
    assert "extra_body" not in mb2.last_request


def test_every_call_is_stateless_single_message():
    mb = MockBackend()
    ask("My name is Ravi", S, backend=mb)
    ask("What is my name?", S, backend=mb)
    assert mb.last_request["messages"] == [{"role": "user", "content": "What is my name?"}]  # Ravi is not sent


def test_empty_question_rejected():
    with pytest.raises(DeskError):
        ask("   ", S, backend=MockBackend())


def test_estimate_cost():
    assert estimate_cost(S, 1_000_000, 1_000_000) == pytest.approx(18.0)


def test_request_params_are_valid_for_the_real_sdk_signature():
    """Regression: the mock accepts any kwargs, the real SDK does not (temperature TypeError)."""
    import inspect
    mb = MockBackend()
    ask("q", S, backend=mb, temperature=0.3)
    real = anthropic.Anthropic(api_key="x").messages
    inspect.signature(real.create).bind(**mb.last_request)
    inspect.signature(real.stream).bind(**mb.last_request)
