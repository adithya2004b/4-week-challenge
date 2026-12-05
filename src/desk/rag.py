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
CITE = re.compile(r"\[([\w.-]+\.md#\d+)\]")

RAG_RULES = f"""\
You are Desk, the customer-operations assistant for Meridian Supply Co. Answer the user's question using ONLY the CONTEXT below,
which contains excerpts of Meridian's policy documents. Rules:
1. Every factual claim must carry a citation in square brackets naming the excerpt it came from, exactly as labelled, e.g. [returns.md#1].
2. If the CONTEXT does not contain the answer, reply with exactly: {NOT_IN_DOCS}
3. Do not use outside knowledge, do not guess, and do not invent SKUs, prices or policy terms.
4. Be concise."""


def build_context(hits: list[Hit]) -> str:
    blocks = "\n\n".join(f"[{h.chunk.id}]\n{h.chunk.text.strip()}" for h in hits)
    return f"<context>\n{blocks}\n</context>"


def rag_system(hits: list[Hit], base: str = RAG_RULES) -> str:
    return f"{base}\n\n{build_context(hits)}"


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
