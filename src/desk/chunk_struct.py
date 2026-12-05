"""Challenge 5: structure-aware chunking. Split on headings, keep tables whole, prepend a context header."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from .chunking import WORDS_PER_TOKEN, Chunk

FM = re.compile(r"\A---\n(.*?)\n---\n", re.S)
MAX_WORDS = int(500 * WORDS_PER_TOKEN)


def parse_front_matter(text: str) -> tuple[dict, str]:
    m = FM.match(text)
    if not m:
        return {}, text
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
    return meta, text[m.end():]


def _blocks(body: str) -> list[str]:
    """Paragraph-level blocks; a run of table lines is ONE block so a table is never split."""
    out, cur, in_table = [], [], False
    for line in body.strip("\n").split("\n"):
        is_t = line.lstrip().startswith("|")
        if not line.strip():
            if cur: out.append("\n".join(cur)); cur, in_table = [], False
            continue
        if cur and is_t != in_table:
            out.append("\n".join(cur)); cur = []
        cur.append(line); in_table = is_t
    if cur: out.append("\n".join(cur))
    return out


def chunk_policy(doc: str, text: str) -> list[Chunk]:
    meta, body = parse_front_matter(text)
    title = meta.get("title", doc)
    eff = meta.get("effective_date", "")
    sup = meta.get("supersedes", "")
    sections: list[tuple[str, str]] = []
    heading, buf = None, []
    for line in body.split("\n"):
        if line.startswith("## "):
            if heading is not None or "\n".join(buf).strip(): sections.append((heading or "Overview", "\n".join(buf)))
            heading, buf = line[3:].strip(), []
        elif line.startswith("# ") and heading is None:
            continue
        else:
            buf.append(line)
    if heading is not None or "\n".join(buf).strip():
        sections.append((heading or "Overview", "\n".join(buf)))
    chunks, n = [], 0
    for heading, sbody in sections:
        if not sbody.strip():
            continue
        groups, cur, words = [], [], 0
        for b in _blocks(sbody):
            w = len(b.split())
            if cur and words + w > MAX_WORDS:      # only split between blocks; an oversized table stays whole
                groups.append(cur); cur, words = [], 0
            cur.append(b); words += w
        if cur: groups.append(cur)
        for g in groups:
            n += 1
            header = f"[{title} | {heading} | effective {eff}" + (f" | supersedes {sup}" if sup else "") + "]"
            chunks.append(Chunk(f"{doc}#{n}", doc, n, header + "\n" + "\n\n".join(g),
                                {"title": title, "section": heading, "effective_date": eff, "supersedes": sup, "kind": "policy"}))
    return chunks


def chunk_catalog(path: Path) -> list[Chunk]:
    out = []
    for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8")), 1):
        text = (f"[Catalog | {r['category']}] SKU {r['sku']} | {r['name']} | category {r['category']} | unit price ₹{r['unit_price']} | "
                f"stock {r['stock']} | {r['specs']}")
        out.append(Chunk(f"catalog.csv#{r['sku']}", "catalog.csv", i, text, {"title": "Catalog", "section": r["category"], "effective_date": "", "supersedes": "", "kind": "catalog"}))
    return out


def build_corpus(policies_dir: Path, catalog_csv: Path | None, *, mode: str = "structured") -> list[Chunk]:
    """mode='structured' (Ch5) or 'fixed' (Ch4 baseline chunking of policies). The catalog is one chunk per product in both."""
    from .chunking import chunk_text
    chunks: list[Chunk] = []
    for p in sorted(Path(policies_dir).glob("*.md")):
        text = p.read_text(encoding="utf-8")
        if mode == "structured":
            chunks += chunk_policy(p.name, text)
        else:
            meta, _ = parse_front_matter(text)
            for c in chunk_text(p.name, text, 500, 50):
                c.meta.update({"title": meta.get("title", p.name), "section": "", "effective_date": meta.get("effective_date", ""),
                               "supersedes": meta.get("supersedes", ""), "kind": "policy"})
                chunks.append(c)
    if catalog_csv and Path(catalog_csv).is_file():
        chunks += chunk_catalog(Path(catalog_csv))
    assert len({c.id for c in chunks}) == len(chunks), "duplicate chunk ids"
    return chunks
