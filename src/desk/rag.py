"""Challenge 4: answer only from retrieved context, with citations and a "not in the documents" refusal."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import Settings
from .llm import create_with_retry, estimate_cost, make_backend
from .store import Hit, VectorStore

NOT_IN_DOCS = "Not in the documents."
CITE = re.compile(r"\[([\w.-]+\.(?:md#\d+|csv#[\w-]+))\]")

RAG_RULES = f"""\
You are Desk, the customer-operations assistant for Meridian Supply Co. Answer the user's question using ONLY the CONTEXT below,
which contains excerpts of Meridian's policy documents. Rules:
1. Every factual claim must carry a citation in square brackets naming the excerpt it came from, exactly as labelled, e.g. [returns.md#1].
2. If the CONTEXT does not contain the answer, reply with exactly: {NOT_IN_DOCS}
3. Do not use outside knowledge, do not guess, and do not invent SKUs, prices or policy terms.
4. Be concise."""


RAG_RULES_V2 = RAG_RULES + """
5. Excerpts carry a header with the document title, section and effective date. If two excerpts disagree, the one with the LATER effective
   date governs: answer from it, say which document and effective date you used, and mention that an older document says otherwise.
6. Catalog excerpts describe products: quote SKU, name, price and stock exactly as written."""


def build_context(hits: list[Hit]) -> str:
    blocks = "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text.strip()}" for h in hits)
    return f"<context>\n{blocks}\n</context>"


def rag_system(hits: list[Hit], base: str = RAG_RULES, notes: list[str] | None = None) -> str:
    extra = ("\n\nNOTES:\n" + "\n".join(f"- {n}" for n in notes)) if notes else ""
    return f"{base}{extra}\n\n{build_context(hits)}"


def check_citations(answer: str, hits: list[Hit]) -> tuple[list[str], list[str]]:
    """Return (cited_ids, invalid_ids): invalid = cited but not among the retrieved chunks."""
    cited = list(dict.fromkeys(CITE.findall(answer)))
    valid = {h.chunk.id for h in hits}
    return cited, [c for c in cited if c not in valid]


@dataclass
class RagReply:
    text: str
    hits: list[Hit]
    cited: list[str]
    invalid_citations: list[str]
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float
    model: str
    refused: bool = False
    mock: bool = False
    query: str = ""                       # the (possibly rewritten) search query actually used
    notes: list[str] = field(default_factory=list)


def answer(question: str, settings: Settings, store: VectorStore, *, backend=None, model: str | None = None, k: int = 4,
           sleep: Callable[[float], None] = time.sleep) -> RagReply:
    backend = backend or make_backend(settings)
    model = model or settings.model
    hits = store.search(question, k)
    params = dict(model=model, max_tokens=1024, system=rag_system(hits), messages=[{"role": "user", "content": question}])
    resp, _, latency = create_with_retry(backend, params, settings, sleep)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    cited, invalid = check_citations(text, hits)
    return RagReply(text, hits, cited, invalid, resp.usage.input_tokens, resp.usage.output_tokens, latency,
                    estimate_cost(settings, resp.usage.input_tokens, resp.usage.output_tokens), model,
                    refused=text.rstrip(".").lower() == NOT_IN_DOCS.rstrip(".").lower(), mock=settings.provider == "mock")


def format_hits(hits: list[Hit], width: int = 110) -> str:
    rows = [f"  {i}. {h.chunk.id:<28} score {h.score:.3f} | " + " ".join(h.chunk.text.split())[:width] for i, h in enumerate(hits, 1)]
    return "retrieved chunks:\n" + "\n".join(rows)


def load_retriever(data_dir=None, config=None):
    """Build the Ch5 retriever (structure-aware policies + catalog rows) from the data folder. Takes well under a second."""
    import os
    from pathlib import Path
    from .chunk_struct import build_corpus
    from .retrieval import Retriever
    d = Path(data_dir or os.environ.get("DESK_DATA_DIR", "data"))
    if not (d / "policies").is_dir():
        from .llm import DeskError
        raise DeskError(f"No policies folder at {d / 'policies'}. Run from the repo root or set DESK_DATA_DIR.")
    return Retriever(build_corpus(d / "policies", d / "catalog.csv"), config=config)


def answer_hybrid(question: str, settings: Settings, retriever, *, history: list[str] | None = None, backend=None, model: str | None = None,
                  as_of=None, sleep: Callable[[float], None] = time.sleep) -> RagReply:
    """Ch5 path: rewrite follow-ups, hybrid search + rerank + date handling, answer with the date-aware rules."""
    from .retrieval import rewrite_query
    backend = backend or make_backend(settings)
    model = model or settings.model
    query = rewrite_query(history or [], question, settings, backend, sleep)
    tr = retriever.search(query, as_of)
    notes = retriever.superseded_note(tr.final, as_of) if retriever.config.effective_date else []
    params = dict(model=model, max_tokens=1024, system=rag_system(tr.final, RAG_RULES_V2, notes), messages=[{"role": "user", "content": question}])
    resp, _, latency = create_with_retry(backend, params, settings, sleep)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    cited, invalid = check_citations(text, tr.final)
    return RagReply(text, tr.final, cited, invalid, resp.usage.input_tokens, resp.usage.output_tokens, latency,
                    estimate_cost(settings, resp.usage.input_tokens, resp.usage.output_tokens), model,
                    refused=text.rstrip(".").lower() == NOT_IN_DOCS.rstrip(".").lower(), mock=settings.provider == "mock", query=query, notes=notes)
