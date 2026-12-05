import inspect
import json
from pathlib import Path

import anthropic
import numpy as np
import pytest

from desk import cli
from desk.chat import run_chat
from desk.chunking import chunk_text
from desk.config import Settings
from desk.embed import HashEmbedder, tokens
from desk.llm import DeskError, MockBackend
from desk.rag import NOT_IN_DOCS, answer, check_citations, rag_system
from desk.store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
POL = ROOT / "data/policies"
S = Settings(provider="mock", api_key=None, model="m", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=0.0)


@pytest.fixture
def store(tmp_path):
    vs = VectorStore(tmp_path / "idx")
    vs.ingest(POL)
    return vs


# ---------------------------------------------------------------- chunking
def test_chunks_are_about_500_tokens_with_overlap():
    text = " ".join(f"w{i}" for i in range(2000))
    cs = chunk_text("d.md", text, 500, 50)
    sizes = [len(c.text.split()) for c in cs]
    assert sizes[0] == 375 and all(s <= 375 for s in sizes)
    assert cs[0].text.split()[-38:] == cs[1].text.split()[:38]            # 50 tokens ~ 38 words of overlap (size 375, step 337)
    assert [c.id for c in cs] == [f"d.md#{i}" for i in range(1, len(cs) + 1)]


def test_chunking_loses_no_words_and_keeps_layout():
    text = "# T\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n" + " ".join(f"x{i}" for i in range(300))
    cs = chunk_text("d.md", text, 100, 10)
    seen = {w for c in cs for w in c.text.split()}
    assert seen == set(text.split()) and "\n" in cs[0].text and len(cs) > 1


def test_chunking_edge_cases():
    assert chunk_text("d.md", "   \n ") == []
    assert len(chunk_text("d.md", "short text")) == 1
    with pytest.raises(ValueError):
        chunk_text("d.md", "x", 50, 50)
    assert chunk_text("d.md", "a b c " * 400) == chunk_text("d.md", "a b c " * 400)


# ---------------------------------------------------------------- embedder
def test_embedder_deterministic_normalised_and_safe_on_empty():
    e = HashEmbedder()
    a, b = e.embed(["return window opened items"]), e.embed(["return window opened items"])
    assert np.array_equal(a, b) and abs(np.linalg.norm(a[0]) - 1) < 1e-5
    z = e.embed(["the of and"])                      # only stopwords
    assert not np.isnan(z).any() and np.linalg.norm(z[0]) == 0


def test_embedder_prefers_shared_vocabulary_and_is_not_semantic():
    e = HashEmbedder()
    q, same, other, synonym = e.embed(["refund window"]), e.embed(["refund window opened"]), e.embed(["bearing pillow block"]), e.embed(["money back period"])
    assert (q @ same.T)[0, 0] > 0.5 > (q @ other.T)[0, 0] and (q @ synonym.T)[0, 0] < 0.1   # documents the lexical limitation


def test_sku_is_kept_as_one_token():
    assert "ms-vlv-0200" in tokens("Is MS-VLV-0200 in stock?")


# ---------------------------------------------------------------- ingest / store
def test_ingest_is_idempotent(tmp_path):
    vs = VectorStore(tmp_path / "i")
    r1 = vs.ingest(POL)
    snap = ((tmp_path / "i/chunks.jsonl").read_text(), np.load(tmp_path / "i/vectors.npy").copy())
    r2 = VectorStore(tmp_path / "i").ingest(POL)
    r3 = VectorStore(tmp_path / "i").ingest(POL)
    assert len(r1.docs_added) == 13 and r2.docs_added == [] and len(r2.docs_unchanged) == 13 and r3.total_chunks == r1.total_chunks
    assert (tmp_path / "i/chunks.jsonl").read_text() == snap[0] and np.array_equal(np.load(tmp_path / "i/vectors.npy"), snap[1])
    ids = [json.loads(l)["id"] for l in (tmp_path / "i/chunks.jsonl").read_text().splitlines()]
    assert len(ids) == len(set(ids))


def test_ingest_updates_changed_and_removes_deleted(tmp_path):
    d = tmp_path / "docs"; d.mkdir()
    (d / "a.md").write_text("alpha policy about pumps"); (d / "b.md").write_text("beta policy about hoses")
    vs = VectorStore(tmp_path / "i"); vs.ingest(d)
    (d / "a.md").write_text("alpha policy about valves"); (d / "b.md").unlink(); (d / "c.md").write_text("gamma new")
    rep = VectorStore(tmp_path / "i").ingest(d)
    assert (rep.docs_updated, rep.docs_removed, rep.docs_added) == (["a.md"], ["b.md"], ["c.md"])
    vs2 = VectorStore(tmp_path / "i")
    assert sorted(c.id for c in vs2.chunks) == ["a.md#1", "c.md#1"] and "valves" in vs2.chunks[0].text


def test_changing_chunk_settings_reindexes_without_duplicates(tmp_path):
    vs = VectorStore(tmp_path / "i"); vs.ingest(POL, 500, 50)
    rep = VectorStore(tmp_path / "i").ingest(POL, 60, 10)
    ids = [c.id for c in VectorStore(tmp_path / "i").chunks]
    assert len(ids) == len(set(ids)) == rep.total_chunks > 13


def test_search_persisted_index_and_empty_store(tmp_path, store):
    again = VectorStore(tmp_path / "idx")
    assert [h.chunk.id for h in again.search("warranty period for pumps")] == [h.chunk.id for h in store.search("warranty period for pumps")]
    assert VectorStore(tmp_path / "empty").search("anything") == []


def test_retrieval_finds_the_right_policy(store):
    assert store.search("How long is the warranty on pumps?")[0].chunk.id == "warranty.md#1"
    assert {h.chunk.doc for h in store.search("What is the return window for opened items?")[:2]} == {"returns.md", "returns-update-2026.md"}


def test_probe_file_is_consistent():
    rows = [json.loads(l) for l in (ROOT / "data/eval/ch04_probe.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    for r in rows:
        assert r["contains"] in (POL / r["doc"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------- rag
def test_citation_checker():
    class H:  # minimal hit
        def __init__(self, i): self.chunk = type("C", (), {"id": i})()
    cited, bad = check_citations("A [returns.md#1] and B [fake.md#9] and again [returns.md#1].", [H("returns.md#1"), H("x.md#1")])
    assert cited == ["returns.md#1", "fake.md#9"] and bad == ["fake.md#9"]


def test_system_prompt_carries_rules_and_labelled_context(store):
    s = rag_system(store.search("warranty pumps"))
    assert "ONLY the CONTEXT" in s and "Not in the documents." in s and "[warranty.md#1]" in s and "<context>" in s


def test_answer_cites_a_retrieved_chunk(store):
    r = answer("What is the freight charge for Zone C?", S, store, backend=MockBackend())
    assert not r.refused and r.cited and not r.invalid_citations and r.cited[0] in {h.chunk.id for h in r.hits}


def test_out_of_scope_gets_not_in_the_documents(store):
    r = answer("What is the capital of France?", S, store, backend=MockBackend())
    assert r.refused and r.text == NOT_IN_DOCS


def test_fabricated_citation_is_flagged(store):
    class Liar:
        def create(self, **kw):
            o = lambda **k: type("O", (), k)()
            return o(content=[o(type="text", text="Yes [made-up.md#7]")], usage=o(input_tokens=1, output_tokens=1))
    r = answer("anything", S, store, backend=Liar())
    assert r.invalid_citations == ["made-up.md#7"]


def test_rag_request_matches_real_sdk_signature(store):
    mb = MockBackend()
    answer("q", S, store, backend=mb)
    inspect.signature(anthropic.Anthropic(api_key="x").messages.create).bind(**mb.last_request)


# ---------------------------------------------------------------- cli + chat
def test_cli_ask_requires_index_then_works(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_INDEX_DIR", str(tmp_path / "ix"))
    assert cli.main(["ask", "--naive", "return window?"]) == 1 and "desk ingest" in capsys.readouterr().err
    assert cli.main(["ingest", "--policies", str(POL)]) == 0 and "+13 added" in capsys.readouterr().out
    assert cli.main(["ingest", "--policies", str(POL)]) == 0 and "13 unchanged" in capsys.readouterr().out
    assert cli.main(["ask", "--naive", "--debug", "What is the freight charge for Zone C?"]) == 0
    out = capsys.readouterr().out
    assert "retrieved chunks" in out and "[shipping.md#1]" in out and "cited 1" in out
    assert cli.main(["ask", "--no-rag", "hello"]) == 0 and "You asked" in capsys.readouterr().out


def test_ingest_missing_folder_is_a_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_INDEX_DIR", str(tmp_path / "ix"))
    assert cli.main(["ingest", "--policies", str(tmp_path / "nope")]) == 1 and "not found" in capsys.readouterr().err


def test_chat_rag_uses_raw_message_and_keeps_context_out_of_history(tmp_path, store):
    queries, it, out = [], iter(["What is the freight charge for Zone C?", "what about for bulk?", "/quit"]), []
    mb = MockBackend()
    sess = run_chat(S, backend=mb, read=lambda _p: next(it), write=out.append, base=tmp_path,
                    retriever=lambda q, h: (queries.append(q), store.search(q, 4))[1:] and (store.search(q, 4), q, []), debug=True)
    assert queries == ["What is the freight charge for Zone C?", "what about for bulk?"]     # this test's callback does no rewriting (the Ch4 behaviour)
    assert all("<context>" not in m["content"] for m in sess.messages)
    assert "<context>" in mb.last_request["system"] and "retrieved chunks" in "".join(out)


def test_rag_path_retries_and_fails_clearly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_INDEX_DIR", str(tmp_path / "ix")); monkeypatch.setenv("DESK_BACKOFF_S", "0")
    assert cli.main(["ingest", "--policies", str(POL)]) == 0
    monkeypatch.setenv("DESK_SIMULATE", "429:99")
    capsys.readouterr()
    assert cli.main(["ask", "--naive", "What is the freight charge for Zone C?"]) == 1
    assert "gave up after 3 attempts" in capsys.readouterr().err
