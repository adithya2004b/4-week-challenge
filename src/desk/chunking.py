"""Challenge 4: naive fixed-size chunking (about 500 tokens, 50 overlap). Deliberately structure-blind."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

WORDS_PER_TOKEN = 0.75   # rule of thumb: 1 token ~ 0.75 English words
SPAN = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    id: str        # "<doc>#<n>", n starts at 1: this is also the citation
    doc: str
    n: int
    text: str
    meta: dict = field(default_factory=dict, compare=False)   # Ch5: title, section, effective_date, supersedes, kind


def chunk_text(doc: str, text: str, chunk_tokens: int = 500, overlap_tokens: int = 50) -> list[Chunk]:
    if chunk_tokens <= overlap_tokens or overlap_tokens < 0:
        raise ValueError("chunk_tokens must be larger than overlap_tokens (and overlap >= 0)")
    size, step = max(1, int(chunk_tokens * WORDS_PER_TOKEN)), max(1, int((chunk_tokens - overlap_tokens) * WORDS_PER_TOKEN))
    spans = [m.span() for m in SPAN.finditer(text)]
    if not spans:
        return []
    chunks, start, n = [], 0, 1
    while True:
        end = min(start + size, len(spans))
        piece = text[spans[start][0]:spans[end - 1][1]]   # slice the original text so newlines and tables keep their raw layout
        chunks.append(Chunk(f"{doc}#{n}", doc, n, piece))
        if end >= len(spans):
            return chunks
        start += step
        n += 1
