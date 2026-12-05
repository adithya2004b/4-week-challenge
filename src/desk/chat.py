"""Challenge 2: interactive chat. "Memory" is just resending the message list every turn."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import anthropic

from .config import Settings
from .llm import RETRYABLE, DeskError, estimate_cost, make_backend

CHAT_SYSTEM_PROMPT = """\
You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of industrial supplies
(valves, fittings, fasteners, pumps, safety gear, electrical items, tools, bearings, hoses).

Role: help staff and customers with product questions, orders, and company policy.
Tone: professional, concise and friendly. Prefer short answers; use a list only for several items.
Conversation: you can see the earlier turns of this chat. Resolve follow-ups such as "the second one" from them.
Honesty: if you don't know something, say so plainly. Never invent SKUs, prices, order details or policy terms;
you have no access to Meridian's catalog, orders or policy documents yet, so say that when it matters."""

SESSION_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def est_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token); real usage comes back from the API after each call."""
    return max(1, len(text) // 4)


def history_tokens(messages: list[dict]) -> int:
    return sum(est_tokens(m["content"]) + 4 for m in messages)


def trim_window(messages: list[dict], limit: int, *, system_tokens: int = 0, pin_first: bool = False) -> tuple[list[dict], int]:
    """Drop the oldest turns (a user+assistant pair at a time) until the estimate fits `limit`.

    The newest user message is never dropped. With pin_first, the first user message stays and the pairs
    after it are dropped instead. Returns (new_messages, number_of_messages_dropped).
    """
    msgs, dropped = list(messages), 0
    start = 1 if pin_first and msgs else 0
    while system_tokens + history_tokens(msgs) > limit and len(msgs) - start > 2:
        del msgs[start:start + 2]
        dropped += 2
    return msgs, dropped


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)
    total_in: int = 0
    total_out: int = 0
    total_cost: float = 0.0
    dropped: int = 0


def session_dir(base: Path | None = None) -> Path:
    return (base or Path.cwd() / ".desk") / "sessions"


def save_session(sess: Session, name: str, base: Path | None = None) -> Path:
    if not SESSION_NAME.match(name):
        raise DeskError("Session names may only contain letters, digits, '_' and '-' (max 64).")
    d = session_dir(base)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.json"
    path.write_text(json.dumps({"version": 1, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **sess.__dict__}, indent=2), encoding="utf-8")
    return path


def load_session(name: str, base: Path | None = None) -> Session:
    if not SESSION_NAME.match(name):
        raise DeskError("Invalid session name.")
    path = session_dir(base) / f"{name}.json"
    if not path.is_file():
        raise DeskError(f"No saved session called '{name}'.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        msgs = data["messages"]
        assert all(m["role"] in ("user", "assistant") and isinstance(m["content"], str) for m in msgs)
        return Session(msgs, data.get("total_in", 0), data.get("total_out", 0), data.get("total_cost", 0.0), data.get("dropped", 0))
    except (ValueError, KeyError, AssertionError, TypeError) as exc:
        raise DeskError(f"Session '{name}' is corrupt and could not be loaded.") from exc


class TurnStream:
    """Iterate to get text chunks; afterwards .input_tokens/.output_tokens/.text are set."""

    def __init__(self, backend, params: dict, settings: Settings, sleep=time.sleep):
        self.backend, self.params, self.settings, self.sleep = backend, params, settings, sleep
        self.text, self.input_tokens, self.output_tokens, self.attempts = "", 0, 0, 0

    def __iter__(self) -> Iterator[str]:
        s = self.settings
        for attempt in range(1, s.max_attempts + 1):
            self.attempts = attempt
            emitted = False
            try:
                with self.backend.stream(**self.params) as st:
                    for chunk in st.text_stream:
                        emitted = True
                        self.text += chunk
                        yield chunk
                    final = st.get_final_message()
                self.input_tokens, self.output_tokens = final.usage.input_tokens, final.usage.output_tokens
                return
            except RETRYABLE as exc:
                if emitted:  # cannot transparently retry after the user has seen partial output
                    raise DeskError(f"The connection dropped mid-answer ({type(exc).__name__}). Partial text above; ask again.") from exc
                if attempt < s.max_attempts:
                    self.sleep(s.base_backoff_s * 2 ** (attempt - 1))
                    continue
                raise DeskError(f"The model service failed ({type(exc).__name__}); gave up after {s.max_attempts} attempts.") from exc
            except anthropic.AuthenticationError as exc:
                raise DeskError("Authentication failed: check ANTHROPIC_API_KEY.") from exc
            except anthropic.APIStatusError as exc:
                raise DeskError(f"The API rejected the request (HTTP {exc.status_code}): {exc.message}") from exc


RAG_CHAT_RULES = ("Answer policy and catalog questions using ONLY the CONTEXT below and cite excerpts like [returns.md#1]. "
                  "If excerpts disagree, the later effective date governs: say which document you used. "
                  "If the CONTEXT does not contain the answer, reply exactly: Not in the documents.")
HELP = "Commands: /reset  /save <name>  /load <name>  /help  /quit"


def run_chat(settings: Settings, *, backend=None, model: str | None = None, window: int = 8000, pin_first: bool = False,
             read: Callable[[str], str] = input, write: Callable[[str], None] = lambda s: print(s, end="", flush=True),
             base: Path | None = None, sleep=time.sleep, retriever: Callable[[str, list[str]], tuple[list, str, list[str]]] | None = None, debug: bool = False) -> Session:
    backend = backend or make_backend(settings)
    model = model or settings.model
    sess = Session()
    sys_tok = est_tokens(CHAT_SYSTEM_PROMPT)
    write(f"Desk chat ({model}{', MOCK PROVIDER' if settings.provider == 'mock' else ''}). {HELP}\n")
    while True:
        try:
            line = read("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            write("\n")
            return sess
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            arg = arg.strip()
            try:
                if cmd in ("/quit", "/exit"):
                    return sess
                elif cmd == "/reset":
                    sess = Session()
                    write("Conversation cleared.\n")
                elif cmd == "/save":
                    write(f"Saved to {save_session(sess, arg or 'default', base)}\n")
                elif cmd == "/load":
                    sess = load_session(arg or "default", base)
                    write(f"Loaded '{arg or 'default'}': {len(sess.messages)} messages, {sess.total_in + sess.total_out} tokens so far.\n")
                elif cmd == "/help":
                    write(HELP + "\n")
                else:
                    write(f"Unknown command {cmd}. {HELP}\n")
            except DeskError as exc:
                write(f"desk: {exc}\n")
            continue

        candidate = sess.messages + [{"role": "user", "content": line}]
        sent, dropped = trim_window(candidate, window, system_tokens=sys_tok, pin_first=pin_first)
        system, hits = CHAT_SYSTEM_PROMPT, []
        if retriever is not None:
            from .rag import format_hits, rag_system
            user_turns = [m["content"] for m in sess.messages if m["role"] == "user"]
            hits, rq, notes = retriever(line, user_turns)   # Ch5: the callback may rewrite the query using earlier user turns
            system = rag_system(hits, base=CHAT_SYSTEM_PROMPT + "\n\n" + RAG_CHAT_RULES, notes=notes)
            if debug:
                write((f"search query: {rq}\n" if rq != line else "") + format_hits(hits) + "\n")
        params = dict(model=model, max_tokens=1024, system=system, messages=sent)
        ts = TurnStream(backend, params, settings, sleep)
        write("desk> ")
        t0 = time.perf_counter()
        try:
            for chunk in ts:
                write(chunk)
        except DeskError as exc:
            write(f"\ndesk: {exc}\n")  # failed turn is not added to history
            continue
        latency = time.perf_counter() - t0
        sess.messages = sent + [{"role": "assistant", "content": ts.text.strip()}]
        sess.dropped += dropped
        sess.total_in += ts.input_tokens
        sess.total_out += ts.output_tokens
        sess.total_cost += estimate_cost(settings, ts.input_tokens, ts.output_tokens)
        note = f" | window dropped {dropped} old message(s)" if dropped else ""
        write(f"\n[turn: in {ts.input_tokens} out {ts.output_tokens} | total in {sess.total_in} out {sess.total_out} "
              f"| {latency:.2f}s | est ${sess.total_cost:.6f} | {len(sess.messages)} msgs in history{note}]\n")
