"""Challenge 5: golden-set metrics (recall@5, MRR), ablation table, and answer faithfulness."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

from .chunk_struct import build_corpus
from .config import Settings
from .embed import tokens
from .retrieval import RetrievalConfig, Retriever, rewrite_query
from .store import Hit

K = 5


def load_golden(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def is_match(hit: Hit, expect: list[dict]) -> bool:
    return any(hit.chunk.doc == e["doc"] and e["contains"] in hit.chunk.text for e in expect)


def first_rank(hits: list[Hit], expect: list[dict]) -> int | None:
    return next((i for i, h in enumerate(hits, 1) if is_match(h, expect)), None)


@dataclass
class Step:
    name: str
    chunking: str            # "fixed" | "structured"
    cfg: RetrievalConfig
    rewrite: bool = False


STEPS = [
    Step("0 baseline: fixed chunks, dense only (Ch4)", "fixed", RetrievalConfig(bm25=False, rerank=False, effective_date=False)),
    Step("1 + structure-aware chunking", "structured", RetrievalConfig(bm25=False, rerank=False, effective_date=False)),
    Step("2 + BM25 hybrid (RRF)", "structured", RetrievalConfig(rerank=False, effective_date=False)),
    Step("3 + rerank (20 -> 5)", "structured", RetrievalConfig(effective_date=False)),
    Step("4 + query rewriting", "structured", RetrievalConfig(effective_date=False), rewrite=True),
    Step("5 + effective-date filtering", "structured", RetrievalConfig(), rewrite=True),
]


def evaluate(step: Step, golden: list[dict], policies: Path, catalog: Path, settings: Settings, backend, *, as_of: date | None = None,
             embedder=None) -> dict:
    ret = Retriever(build_corpus(policies, catalog, mode=step.chunking), embedder, step.cfg)
    per, by_cat = [], {}
    for g in golden:
        q = rewrite_query(g["history"], g["question"], settings, backend, sleep=lambda s: None) if step.rewrite else g["question"]
        tr = ret.search(q, as_of)
        rank = first_rank(tr.final, g["expect"])
        per.append({"id": g["id"], "category": g["category"], "rank": rank, "query": q, "top": [h.chunk.id for h in tr.final]})
        by_cat.setdefault(g["category"], []).append(rank)
    n = len(per)
    return {"step": step.name, "recall": sum(p["rank"] is not None for p in per) / n,
            "mrr": sum(1 / p["rank"] for p in per if p["rank"]) / n, "n": n, "per": per,
            "by_category": {c: sum(r is not None for r in rs) / len(rs) for c, rs in by_cat.items()}}


def ablation(golden, policies, catalog, settings, backend, **kw) -> list[dict]:
    return [evaluate(s, golden, policies, catalog, settings, backend, **kw) for s in STEPS]


def format_ablation(results: list[dict]) -> str:
    cats = list(results[-1]["by_category"])
    head = f"{'step':<46}{'recall@5':>9}{'MRR':>7}  " + " ".join(f"{c[:7]:>8}" for c in cats)
    rows = [head, "-" * len(head)]
    for r in results:
        rows.append(f"{r['step']:<46}{r['recall']:>9.3f}{r['mrr']:>7.3f}  " + " ".join(f"{r['by_category'].get(c, 0):>8.2f}" for c in cats))
    return "\n".join(rows)


# ---------------------------------------------------------------- faithfulness
CITE = re.compile(r"\[[\w.-]+\.md#[\w.-]+\]|\[[\w.-]+\.csv#[\w.-]+\]")


def faithfulness_proxy(answer: str, hits: list[Hit], threshold: float = 0.7) -> float | None:
    """LEXICAL proxy: fraction of answer sentences whose content words appear in the retrieved context. None if the answer is a refusal.

    It cannot detect a wrong claim built from context words, which is why the spec asks for an LLM judge plus a manual spot check.
    """
    body = CITE.sub("", answer).replace("[MOCK PROVIDER - extractive stand-in, not a model]", "").strip()
    if not body or body.lower().startswith("not in the documents"):
        return None
    ctx = set()
    for h in hits:
        ctx |= set(tokens(h.chunk.text))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", body) if len(tokens(s)) >= 3]
    if not sents:
        return None
    ok = sum(1 for s in sents if len(set(tokens(s)) & ctx) / len(set(tokens(s))) >= threshold)
    return ok / len(sents)


JUDGE_SYSTEM = ("You are a strict grader. Given CONTEXT excerpts and an ANSWER, decide whether every factual claim in the ANSWER is supported by the CONTEXT. "
                'Reply with JSON only: {"supported": true|false, "unsupported_claims": [..]}. A refusal ("Not in the documents.") is supported.')


def judge_faithfulness_llm(answer: str, hits: list[Hit], settings: Settings, backend) -> dict:
    """LLM-as-judge faithfulness. Requires a real model; with the mock backend this is not meaningful (see NOTES)."""
    from .llm import create_with_retry
    from .rag import build_context
    params = dict(model=settings.model, max_tokens=300, system=JUDGE_SYSTEM,
                  messages=[{"role": "user", "content": f"{build_context(hits)}\n\nANSWER:\n{answer}"}])
    resp, _, _ = create_with_retry(backend, params, settings)
    raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"supported": None, "unsupported_claims": [], "raw": raw[:300]}
