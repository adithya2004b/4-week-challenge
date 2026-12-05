#!/usr/bin/env python3
"""Informal Challenge-4 retrieval probe: recall@k over 12 hand-written questions. NOT the Challenge-5 golden set.

A hit means: among the top-k chunks there is one from the expected document whose text contains the expected phrase.
Usage: python scripts/ch04_probe.py [--chunk-tokens N --overlap-tokens M -k K]
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from desk.store import VectorStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--chunk-tokens", type=int, default=500)
ap.add_argument("--overlap-tokens", type=int, default=50)
ap.add_argument("-k", type=int, default=4)
a = ap.parse_args()
store = VectorStore(Path(tempfile.mkdtemp()))
rep = store.ingest(ROOT / "data/policies", a.chunk_tokens, a.overlap_tokens)
rows = [json.loads(l) for l in (ROOT / "data/eval/ch04_probe.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
hits_n, rr = 0, 0.0
for r in rows:
    res = store.search(r["q"], a.k)
    rank = next((i for i, h in enumerate(res, 1) if h.chunk.doc == r["doc"] and r["contains"] in h.chunk.text), None)
    hits_n += rank is not None
    rr += 1 / rank if rank else 0
    print(f"{'HIT ' if rank else 'MISS'} rank={rank or '-'} | {r['q']:<58} | top1={res[0].chunk.id}")
print(f"\nchunks={rep.total_chunks} (chunk_tokens={a.chunk_tokens}, overlap={a.overlap_tokens}) | recall@{a.k} = {hits_n}/{len(rows)} = {hits_n/len(rows):.2f} | MRR = {rr/len(rows):.2f} | embedder=hash-lexical (NOT semantic)")
