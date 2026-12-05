"""Offline stand-in for a model answering from <context>. A lexical extractor, NOT a model: it proves wiring only."""
from __future__ import annotations

import re

from .embed import tokens

NOT_IN_DOCS = "Not in the documents."


def mock_rag_answer(system: str, question: str) -> str:
    ID = r"[\w.-]+\.(?:md#\d+|csv#[\w-]+)"
    blocks = re.findall(rf"^\[({ID})\]\n(.*?)(?=\n\n\[{ID}\]\n|\n</context>)", system, re.S | re.M)
    q = set(tokens(question))
    best, best_sent, best_score = None, "", 0
    for cid, text in blocks:
        for sent in re.split(r"(?<=[.!?])\s+|\n", text):
            score = len(q & set(tokens(sent)))
            if score > best_score:
                best, best_sent, best_score = cid, sent.strip(" -#|"), score
    if best is None or best_score < 2:
        return NOT_IN_DOCS
    return f"[MOCK PROVIDER - extractive stand-in, not a model] {best_sent} [{best}]"


def mock_rewrite(convo: str) -> str:
    """Heuristic stand-in for an LLM query rewriter: if the latest message is short or starts with a connective, prepend the last earlier message's content words."""
    earlier = [l[len("Earlier: "):] for l in convo.split("\n") if l.startswith("Earlier: ")]
    latest = convo.split("Latest: ", 1)[-1]
    if earlier and (len(tokens(latest)) <= 6 or re.match(r"(and|what about|how about|then|so)\b", latest.strip().lower())):
        return f"{earlier[-1]} {latest}"
    return latest
