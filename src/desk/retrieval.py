"""Challenge 5: hybrid retrieval pipeline.

question -> [query rewrite] -> dense top20 + BM25 top20 -> Reciprocal Rank Fusion (top20) -> rerank -> effective-date handling -> top5

Reranker note: the spec asks for a cross-encoder. Its weights live on huggingface.co, which is blocked (HTTP 403) in this sandbox,
so `LexicalReranker` (a pairwise query-chunk scorer: IDF-weighted overlap, header and bigram bonuses, exact-identifier bonus) stands in behind
the same `rerank(query, hits)` interface. It is NOT a cross-encoder and every number produced with it is labelled accordingly.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .config import Settings
from .embed import Embedder, HashEmbedder, tokens
from .llm import create_with_retry
from .store import Hit

RRF_K = 60
SKU_RE = re.compile(r"MS-[A-Z]{3}-\d{4}", re.I)


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over lists of chunk indices (best first). Returns [(index, fused_score)] best first."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))


class LexicalReranker:
    """Stand-in for a cross-encoder: scores each (query, chunk) pair jointly."""
    name = "lexical-pairwise (stand-in for cross-encoder)"

    def __init__(self, chunks: list[Chunk]) -> None:
        df: Counter = Counter()
        for c in chunks:
            df.update(set(tokens(c.text)))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query: str, chunk: Chunk) -> float:
        q = tokens(query)
        if not q:
            return 0.0
        ct = tokens(chunk.text)
        tf = Counter(ct)
        head = set(tokens(f"{chunk.meta.get('title', '')} {chunk.meta.get('section', '')}"))
        s = 0.0
        for t in set(q):
            w = self.idf.get(t, math.log(1 + 0.5 / 0.5))
            if tf[t]:
                s += w * (1 + math.log(tf[t]))
                if t in head:
                    s += 0.5 * w                      # matches the document title / section heading
        bigrams = {(a, b) for a, b in zip(q, q[1:])}
        cb = set(zip(ct, ct[1:]))
        s += 1.5 * len(bigrams & cb)                   # adjacent-pair (phrase) matches
        for sku in SKU_RE.findall(query):              # exact identifier
            if sku.lower() in chunk.text.lower():
                s += 25.0
        return s / math.sqrt(1 + len(q))

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        scored = sorted(((self.score(query, h.chunk), -i, h) for i, h in enumerate(hits)), key=lambda x: (x[0], x[1]), reverse=True)
        return [Hit(h.chunk, s) for s, _, h in scored]


@dataclass
class RetrievalConfig:
    dense: bool = True
    bm25: bool = True
    rerank: bool = True
    effective_date: bool = True
    k_candidates: int = 20
    k_final: int = 5


@dataclass
class Trace:
    query: str
    dense: list[Hit] = field(default_factory=list)
    bm25: list[Hit] = field(default_factory=list)
    fused: list[Hit] = field(default_factory=list)
    reranked: list[Hit] = field(default_factory=list)
    final: list[Hit] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)   # chunk ids removed as not-yet-effective


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None, config: RetrievalConfig | None = None) -> None:
        self.chunks = chunks
        self.embedder = embedder or HashEmbedder()
        self.config = config or RetrievalConfig()
        vecs = self.embedder.embed([c.text for c in chunks])
        self._index = faiss.IndexFlatIP(vecs.shape[1])
        self._index.add(vecs)
        self._bm25 = BM25Okapi([tokens(c.text) or ["_"] for c in chunks])
        self._reranker = LexicalReranker(chunks)
        self._superseded_by: dict[str, str] = {}      # doc -> doc that supersedes it
        for c in chunks:
            if c.meta.get("supersedes"):
                self._superseded_by[c.meta["supersedes"]] = c.doc
        self._doc_date = {c.doc: c.meta.get("effective_date", "") for c in chunks}

    # ---- stages
    def _dense(self, q: str, k: int) -> list[int]:
        _, ids = self._index.search(self.embedder.embed([q]), min(k, len(self.chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def _bm25_rank(self, q: str, k: int) -> list[int]:
        scores = self._bm25.get_scores(tokens(q) or ["_"])
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in order if scores[i] > 0]

    def _hits(self, idxs: list[int], scores: dict[int, float] | None = None) -> list[Hit]:
        return [Hit(self.chunks[i], (scores or {}).get(i, 0.0)) for i in idxs]

    def search(self, query: str, as_of: date | None = None) -> Trace:
        cfg, tr = self.config, Trace(query)
        d = self._dense(query, cfg.k_candidates) if cfg.dense else []
        b = self._bm25_rank(query, cfg.k_candidates) if cfg.bm25 else []
        tr.dense, tr.bm25 = self._hits(d), self._hits(b)
        fused = rrf([r for r in (d, b) if r])[:cfg.k_candidates]
        tr.fused = self._hits([i for i, _ in fused], dict(fused))
        ranked = tr.fused
        if cfg.rerank:
            ranked = self._reranker.rerank(query, tr.fused)
        tr.reranked = ranked
        if cfg.effective_date:
            ranked, tr.excluded = self._apply_dates(ranked, as_of)
        tr.final = ranked[:cfg.k_final]
        return tr

    def _apply_dates(self, hits: list[Hit], as_of: date | None) -> tuple[list[Hit], list[str]]:
        """Drop chunks of documents not yet effective at `as_of`; rank a superseding document ahead of the one it supersedes."""
        keep, excluded = [], []
        for h in hits:
            eff = h.chunk.meta.get("effective_date", "")
            if as_of and eff and date.fromisoformat(eff) > as_of:
                excluded.append(h.chunk.id)
                continue
            keep.append(h)
        present = {h.chunk.doc for h in keep}
        newer = [h for h in keep if not (self._superseded_by.get(h.chunk.doc) in present)]
        older = [h for h in keep if self._superseded_by.get(h.chunk.doc) in present]
        return newer + older, excluded       # stable: relative order inside each group is preserved

    def superseded_note(self, hits: list[Hit], as_of: date | None = None) -> list[str]:
        """Notes for the answerer: whenever a retrieved document supersedes another, say so (even if the older one was not retrieved)."""
        notes, seen = [], set()
        for h in hits:
            old = h.chunk.meta.get("supersedes")
            if old and h.chunk.doc not in seen:
                seen.add(h.chunk.doc)
                notes.append(f"{h.chunk.doc} (effective {h.chunk.meta.get('effective_date', '?')}) supersedes {old}; where they differ, {h.chunk.doc} governs and the answer must say so")
        for h in hits:
            new = self._superseded_by.get(h.chunk.doc)
            if new and as_of and date.fromisoformat(self._doc_date.get(new, "0001-01-01")) > as_of:
                continue  # the superseding document is not yet in force at `as_of`: do not mention it
            if new and h.chunk.doc not in seen:
                seen.add(h.chunk.doc)
                notes.append(f"{h.chunk.doc} is superseded by {new} (effective {self._doc_date.get(new, '?')}); do not use it where {new} covers the topic")
        return notes


# ---------------------------------------------------------------- query rewriting
REWRITE_SYSTEM = ("You rewrite the user's latest message into ONE standalone search query for Meridian Supply Co.'s policy and catalog index. "
                  "Use the earlier user messages only to resolve references such as 'it', 'that', 'and for Zone A?'. Keep every identifier "
                  "(SKUs, order numbers, numbers, zone letters). Output only the query, with no explanation. REWRITE_TASK")


def rewrite_query(history_user_turns: list[str], question: str, settings: Settings, backend, sleep: Callable[[float], None] = time.sleep) -> str:
    if not history_user_turns:
        return question
    convo = "\n".join(f"Earlier: {t}" for t in history_user_turns[-3:]) + f"\nLatest: {question}"
    params = dict(model=settings.model, max_tokens=80, system=REWRITE_SYSTEM, messages=[{"role": "user", "content": convo}])
    resp, _, _ = create_with_retry(backend, params, settings, sleep)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip().strip('"')
    return text or question
