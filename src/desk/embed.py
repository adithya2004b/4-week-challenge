"""Embeddings behind a small interface.

No pretrained embedding model is reachable in this sandbox (huggingface.co is blocked by the proxy) and Anthropic offers no
embeddings endpoint, so the offline default is `HashEmbedder`: a deterministic hashing-trick vector over words and character
trigrams. It is LEXICAL (shared spellings), not semantic: "refund window" and "money back period" will not be close.
Any real embedder only needs `.dim`, `.name` and `.embed(list[str]) -> float32 array [n, dim]` with L2-normalised rows.
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

STOP = frozenset("a an and are as at be by can do does for from has have how i if in is it its me my of on or our so than that the their them then there these this to us was we what when where which who why will with you your".split())
TOKEN = re.compile(r"[a-z0-9][a-z0-9.%-]*|₹[0-9,]+", re.I)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def tokens(text: str) -> list[str]:
    return [t.lower().strip(".-") for t in TOKEN.findall(text) if t.lower().strip(".-") not in STOP and t.strip(".-")]


class HashEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.name = f"hash-lexical-{dim}"

    def _slot(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokens(text):
                j, s = self._slot("w:" + tok)
                out[i, j] += 1.0 * s            # whole word (strong signal: exact SKUs, numbers, terms of art)
                if len(tok) >= 4:
                    padded = f"<{tok}>"
                    for k in range(len(padded) - 2):  # character trigrams (partial matches: "returns" ~ "return")
                        j, s = self._slot("c:" + padded[k:k + 3])
                        out[i, j] += 0.35 * s
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms
