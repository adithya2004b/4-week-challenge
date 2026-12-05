"""Offline stand-in for a model answering from <context>. A lexical extractor, NOT a model: it proves wiring only."""
from __future__ import annotations

import re

from .embed import tokens

NOT_IN_DOCS = "Not in the documents."


def mock_rag_answer(system: str, question: str) -> str:
    blocks = re.findall(r"^\[([\w.-]+\.md#\d+)\]\n(.*?)(?=\n\n\[[\w.-]+\.md#\d+\]\n|\n</context>)", system, re.S | re.M)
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
