import dataclasses
import inspect
import json

import anthropic
import httpx2 as httpx
import pytest

from desk.chat import (CHAT_SYSTEM_PROMPT, Session, TurnStream, history_tokens, load_session, run_chat, save_session, trim_window)
from desk.config import Settings
from desk.llm import DeskError, MockBackend

S = Settings(provider="mock", api_key=None, model="m", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=0.0)


def drive(inputs, base, backend=None, **kw):
    """Run the chat loop with scripted input; return (session, output text, backend)."""
    out, it = [], iter(inputs)
    backend = backend or MockBackend()
    sess = run_chat(S, backend=backend, read=lambda _p: next(it), write=out.append, base=base, sleep=lambda s: None, **kw)
    return sess, "".join(out), backend


def test_full_history_is_resent_every_turn(tmp_path):
    sess, out, b = drive(["My name is Ravi", "What is my name?", "and the second one?", "/quit"], tmp_path)
    roles = [m["role"] for m in b.last_request["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]       # 3rd request carries turns 1-2 + new msg
    assert b.last_request["messages"][0]["content"] == "My name is Ravi"      # earliest turn is still present
    assert len(sess.messages) == 6


def test_tokens_stream_incrementally_and_running_totals(tmp_path):
    out = []
    it = iter(["hello", "again", "/quit"])
    sess = run_chat(S, backend=MockBackend(), read=lambda _p: next(it), write=out.append, base=tmp_path)
    reply_chunks = [c for c in out if c.endswith(" ") and "MOCK" not in c and c.strip() and not c.startswith("Desk chat")]
    assert len(reply_chunks) > 5                                                # many separate write() calls, not one blob
    text = "".join(out)
    assert text.count("[turn:") == 2 and "total in" in text
    assert sess.total_in > 0 and sess.total_out > 0 and sess.total_cost > 0


def test_reset_clears_history(tmp_path):
    sess, out, b = drive(["one", "/reset", "two", "/quit"], tmp_path)
    assert [m["content"] for m in b.last_request["messages"]] == ["two"] and len(sess.messages) == 2


def test_save_load_roundtrip_and_continue(tmp_path):
    drive(["first topic", "/save work", "/quit"], tmp_path)
    assert (tmp_path / "sessions" / "work.json").is_file()
    sess, out, b = drive(["/load work", "continue please", "/quit"], tmp_path)
    contents = [m["content"] for m in b.last_request["messages"]]
    assert contents[0] == "first topic" and contents[-1] == "continue please" and "Loaded 'work'" in out
    assert len(sess.messages) == 4


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", "x" * 65, "sp ace"])
def test_session_names_are_validated(tmp_path, bad):
    with pytest.raises(DeskError):
        save_session(Session(), bad, tmp_path)


def test_load_missing_and_corrupt(tmp_path):
    with pytest.raises(DeskError, match="No saved session"):
        load_session("nope", tmp_path)
    d = tmp_path / "sessions"; d.mkdir()
    (d / "bad.json").write_text("{not json")
    with pytest.raises(DeskError, match="corrupt"):
        load_session("bad", tmp_path)
    (d / "bad2.json").write_text(json.dumps({"messages": [{"role": "system", "content": "x"}]}))
    with pytest.raises(DeskError, match="corrupt"):
        load_session("bad2", tmp_path)


def _msgs(n):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 400} for i in range(n)]


def test_sliding_window_drops_oldest_pairs_and_keeps_alternation():
    msgs = _msgs(9)  # ends with a user message
    out, dropped = trim_window(msgs, limit=history_tokens(msgs[-5:]) + 1)
    assert dropped == 4 and out == msgs[4:]
    assert out[0]["role"] == "user" and out[-1] is msgs[-1]
    assert all(a["role"] != b["role"] for a, b in zip(out, out[1:]))


def test_window_never_drops_newest_user_message():
    msgs = _msgs(3)
    out, _ = trim_window(msgs, limit=1)
    assert out[-1] == msgs[-1] and out[0]["role"] == "user"


def test_pin_first_keeps_first_message():
    msgs = _msgs(9)
    out, dropped = trim_window(msgs, limit=history_tokens(msgs[-5:]) + history_tokens(msgs[:1]) + 1, pin_first=True)
    assert out[0] == msgs[0] and out[-1] == msgs[-1] and dropped >= 2
    assert all(a["role"] != b["role"] for a, b in zip(out, out[1:]))


def test_no_trim_when_under_limit():
    msgs = _msgs(5)
    assert trim_window(msgs, limit=10**6) == (msgs, 0)


def test_window_applied_in_chat_and_reported(tmp_path):
    long = "y" * 2000
    sess, out, b = drive([long, long, long, long, "/quit"], tmp_path, window=1200)
    assert "window dropped" in out and sess.dropped > 0
    assert len(b.last_request["messages"]) < 7


class Flaky:
    """stream() fails N times before producing anything, or mid-stream."""

    def __init__(self, fail_before=0, fail_mid=False):
        self.fail_before, self.fail_mid, self.n = fail_before, fail_mid, 0

    def stream(self, **kw):
        self.n += 1
        if self.n <= self.fail_before:
            raise anthropic.APIConnectionError(message="down", request=httpx.Request("POST", "http://x"))
        return _Stream(self.fail_mid)


class _Stream:
    def __init__(self, mid): self.mid = mid
    def __enter__(self): return self
    def __exit__(self, *a): return False
    @property
    def text_stream(self):
        yield "partial "
        if self.mid:
            raise anthropic.APIConnectionError(message="drop", request=httpx.Request("POST", "http://x"))
        yield "done"
    def get_final_message(self):
        o = lambda **k: type("O", (), k)()
        return o(usage=o(input_tokens=5, output_tokens=2))


def test_stream_retries_before_first_token():
    f = Flaky(fail_before=2)
    ts = TurnStream(f, {}, S, sleep=lambda s: None)
    assert "".join(ts) == "partial done" and ts.attempts == 3 and (ts.input_tokens, ts.output_tokens) == (5, 2)


def test_stream_gives_up_after_three():
    with pytest.raises(DeskError, match="3 attempts"):
        "".join(TurnStream(Flaky(fail_before=9), {}, S, sleep=lambda s: None))


def test_stream_failure_mid_answer_is_not_silently_retried():
    f = Flaky(fail_mid=True)
    with pytest.raises(DeskError, match="mid-answer"):
        "".join(TurnStream(f, {}, S, sleep=lambda s: None))
    assert f.n == 1


def test_failed_turn_is_not_added_to_history(tmp_path):
    it = iter(["hello", "/quit"]); out = []
    sess = run_chat(S, backend=Flaky(fail_before=9), read=lambda _p: next(it), write=out.append, base=tmp_path, sleep=lambda s: None)
    assert sess.messages == [] and "gave up" in "".join(out)


def test_system_prompt_has_role_tone_and_dont_know_rule():
    p = CHAT_SYSTEM_PROMPT.lower()
    assert "role" in p and "tone" in p and "if you don't know" in p and "say so" in p


def test_stream_request_matches_real_sdk_signature(tmp_path):
    _, _, b = drive(["hi", "/quit"], tmp_path)
    inspect.signature(anthropic.Anthropic(api_key="x").messages.stream).bind(**b.last_request)
