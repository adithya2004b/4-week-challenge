"""Challenge 4: ingest into a persisted FAISS index and search it. Idempotent by content hash."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .chunking import Chunk, chunk_text
from .embed import Embedder, HashEmbedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass
class IngestReport:
    docs_added: list[str]
    docs_updated: list[str]
    docs_removed: list[str]
    docs_unchanged: list[str]
    total_chunks: int

    def __str__(self) -> str:
        return (f"docs: +{len(self.docs_added)} added, ~{len(self.docs_updated)} updated, -{len(self.docs_removed)} removed, "
                f"{len(self.docs_unchanged)} unchanged | chunks in index: {self.total_chunks}")


class VectorStore:
    """Files in `root`: manifest.json (doc -> sha256, settings), chunks.jsonl, vectors.npy. FAISS index built on load."""

    def __init__(self, root: Path, embedder: Embedder | None = None) -> None:
        self.root = Path(root)
        self.embedder = embedder or HashEmbedder()
        self.manifest: dict = {"embedder": self.embedder.name, "docs": {}, "chunk_tokens": 500, "overlap_tokens": 50}
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._index = None
        if (self.root / "manifest.json").is_file():
            self._load()

    # ---- persistence
    def _load(self) -> None:
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads(l) for l in (self.root / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.chunks = [Chunk(r["id"], r["doc"], r["n"], r["text"]) for r in rows]
        self.vectors = np.load(self.root / "vectors.npy")

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "chunks.jsonl").write_text("".join(json.dumps({"id": c.id, "doc": c.doc, "n": c.n, "text": c.text}) + "\n" for c in self.chunks), encoding="utf-8")
        np.save(self.root / "vectors.npy", self.vectors)
        (self.root / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        self._index = None

    # ---- ingest
    def ingest(self, docs_dir: Path, chunk_tokens: int = 500, overlap_tokens: int = 50) -> IngestReport:
        files = {p.name: p for p in sorted(Path(docs_dir).glob("*.md"))}
        settings_changed = (self.manifest.get("embedder") != self.embedder.name or self.manifest.get("chunk_tokens") != chunk_tokens
                            or self.manifest.get("overlap_tokens") != overlap_tokens)
        known = {} if settings_changed else dict(self.manifest["docs"])
        keep = [i for i, c in enumerate(self.chunks) if c.doc in known and c.doc in files and known[c.doc] == _sha(files[c.doc])] if not settings_changed else []
        kept_docs = {self.chunks[i].doc for i in keep}
        report = IngestReport([], [], [d for d in known if d not in files], [], 0)
        new_chunks: list[Chunk] = []
        for name, path in files.items():
            digest = _sha(path)
            if name in kept_docs:
                report.docs_unchanged.append(name)
                continue
            (report.docs_updated if name in known else report.docs_added).append(name)
            new_chunks += chunk_text(name, path.read_text(encoding="utf-8"), chunk_tokens, overlap_tokens)
        new_vecs = self.embedder.embed([c.text for c in new_chunks]) if new_chunks else np.zeros((0, self.embedder.dim), dtype=np.float32)
        self.chunks = [self.chunks[i] for i in keep] + new_chunks
        self.vectors = np.vstack([self.vectors[keep] if keep else np.zeros((0, self.embedder.dim), dtype=np.float32), new_vecs])
        self.manifest = {"embedder": self.embedder.name, "chunk_tokens": chunk_tokens, "overlap_tokens": overlap_tokens,
                         "docs": {n: _sha(p) for n, p in files.items()}}
        assert len({c.id for c in self.chunks}) == len(self.chunks), "duplicate chunk ids"
        report.total_chunks = len(self.chunks)
        self._save()
        return report

    # ---- search
    def search(self, query: str, k: int = 4) -> list[Hit]:
        if not self.chunks:
            return []
        if self._index is None:
            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)
        q = self.embedder.embed([query])
        scores, ids = self._index.search(q, min(k, len(self.chunks)))
        return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
