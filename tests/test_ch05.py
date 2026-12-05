import inspect
import json
import re
from datetime import date
from pathlib import Path

import anthropic
import pytest

from desk import cli
from desk.chat import run_chat
from desk.chunk_struct import build_corpus, chunk_catalog, chunk_policy, parse_front_matter
from desk.chunking import Chunk
from desk.config import Settings
from desk.llm import MockBackend
from desk.rag import answer_hybrid, load_retriever
from desk.rag_eval import (STEPS, ablation, evaluate, faithfulness_proxy, first_rank, judge_faithfulness_llm, load_golden)
from desk.retrieval import LexicalReranker, RetrievalConfig, Retriever, rewrite_query, rrf
from desk.store import Hit

ROOT = Path(__file__).resolve().parent.parent
POL, CAT = ROOT / "data/policies", ROOT / "data/catalog.csv"
S = Settings(provider="mock", api_key=None, model="m", price_in=3.0, price_out=15.0, timeout_s=5, base_backoff_s=0.0)


@pytest.fixture(scope="module")
def corpus():
    return build_corpus(POL, CAT)


@pytest.fixture(scope="module")
def ret(corpus):
    return Retriever(corpus)


# ---------------------------------------------------------------- chunking
def test_front_matter_parsed():
    meta, body = parse_front_matter((POL / "returns-update-2026.md").read_text())
    assert meta["effective_date"] == "2026-06-01" and meta["supersedes"] == "returns.md" and body.lstrip().startswith("# Returns")


def test_chunks_split_on_headings_with_context_header(corpus):
    ids = [c.id for c in corpus if c.doc == "returns.md"]
    assert ids == ["returns.md#1", "returns.md#2", "returns.md#3", "returns.md#4"]       # one per "## " section
    c = next(c for c in corpus if c.id == "returns-update-2026.md#2")
    assert c.text.startswith("[Returns Policy (2026 revision) | 2. Return window | effective 2026-06-01 | supersedes returns.md]")
    assert c.meta["effective_date"] == "2026-06-01" and c.meta["kind"] == "policy"


def test_tables_are_never_split():
    for name in ("warranty.md", "shipping.md", "bulk-pricing.md", "delay-and-compensation.md", "refunds-and-approvals.md"):
        chunks = chunk_policy(name, (POL / name).read_text())
        table_lines = [l for l in (POL / name).read_text().splitlines() if l.startswith("|")]
        for tl in table_lines:
            assert sum(tl in c.text for c in chunks) == 1
        assert any("|---" in c.text and "| Zone" in c.text or "|---" in c.text for c in chunks)
        owner = [c for c in chunks if table_lines[0] in c.text][0]
        assert all(tl in owner.text for tl in table_lines[:1] + table_lines[2:]) or len({next(c.id for c in chunks if tl in c.text) for tl in table_lines}) == 1


def test_oversized_table_stays_whole_and_long_sections_split_between_blocks():
    rows = "\n".join(f"| r{i} | " + "word " * 30 + "|" for i in range(30))   # ~1000 words of table
    text = f"---\ntitle: T\neffective_date: 2026-01-01\n---\n# T\n## A\nintro paragraph\n\n| h | v |\n|---|---|\n{rows}\n\ntrailing paragraph\n"
    cs = chunk_policy("t.md", text)
    owners = {c.id for c in cs for i in range(30) if f"| r{i} |" in c.text}
    assert len(owners) == 1                                   # the whole table is in a single chunk
    assert any("trailing paragraph" in c.text for c in cs) and len(cs) >= 2


def test_no_text_lost_by_structure_chunking():
    for p in POL.glob("*.md"):
        meta, body = parse_front_matter(p.read_text())
        words = set(re.findall(r"\w+", body))
        got = {w for c in chunk_policy(p.name, p.read_text()) for w in re.findall(r"\w+", c.text)}
        assert words <= got, (p.name, words - got)


def test_catalog_chunks(corpus):
    cat = chunk_catalog(CAT)
    assert len(cat) == 201 and cat[0].id.startswith("catalog.csv#MS-") and "₹" in cat[0].text
    assert len({c.id for c in corpus}) == len(corpus) == 44 + 201


# ---------------------------------------------------------------- fusion / stages
def test_rrf_math_and_tie_stability():
    out = dict(rrf([[1, 2, 3], [3, 1, 4]], k=60))
    assert out[1] == pytest.approx(1 / 61 + 1 / 62) and out[3] == pytest.approx(1 / 63 + 1 / 61) and out[2] == pytest.approx(1 / 62)
    assert [i for i, _ in rrf([[1, 2, 3], [3, 1, 4]])][:2] == [1, 3]
    assert rrf([[7, 8], [8, 7]]) == rrf([[7, 8], [8, 7]])            # deterministic


def test_pipeline_stage_sizes(ret):
    tr = ret.search("What is the freight charge for Zone C?")
    assert len(tr.dense) == 20 and 0 < len(tr.bm25) <= 20          # BM25 returns only chunks that share a term with the query
    assert len(tr.fused) <= 20 and len(tr.final) == 5 and len(tr.fused) >= len(tr.bm25)
    assert tr.final[0].chunk.id.startswith("shipping.md")


def test_config_toggles_disable_stages(corpus):
    dense_only = Retriever(corpus, config=RetrievalConfig(bm25=False, rerank=False, effective_date=False)).search("warranty pumps")
    assert dense_only.bm25 == [] and [h.chunk.id for h in dense_only.fused][:3] == [h.chunk.id for h in dense_only.dense][:3]


def test_exact_sku_lookup_works_with_and_without_dense(corpus):
    full = Retriever(corpus).search("MS-VLV-0200")
    assert full.final[0].chunk.id == "catalog.csv#MS-VLV-0200"
    bm25_only = Retriever(corpus, config=RetrievalConfig(dense=False, rerank=False, effective_date=False)).search("MS-VLV-0200")
    assert bm25_only.final[0].chunk.id == "catalog.csv#MS-VLV-0200"      # keyword search alone finds the identifier


def test_reranker_prefers_phrase_and_exact_identifier():
    a = Chunk("a#1", "a", 1, "restocking fee applies to opened items", {"title": "x", "section": "y"})
    b = Chunk("b#1", "b", 1, "items opened fee restocking applies to", {"title": "x", "section": "y"})
    rr = LexicalReranker([a, b])
    out = rr.rerank("restocking fee opened items", [Hit(b, 0), Hit(a, 0)])
    assert out[0].chunk.id == "a#1"
    s = Chunk("catalog.csv#MS-VLV-0200", "catalog.csv", 1, "SKU MS-VLV-0200 Brass Ball Valve")
    o = Chunk("catalog.csv#MS-VLV-0210", "catalog.csv", 2, "SKU MS-VLV-0210 Brass Ball Valve")
    assert LexicalReranker([s, o]).rerank("MS-VLV-0200", [Hit(o, 1), Hit(s, 0)])[0].chunk.id == "catalog.csv#MS-VLV-0200"


# ---------------------------------------------------------------- effective dates
def test_newer_policy_ranks_ahead_of_the_one_it_supersedes(ret):
    docs = [h.chunk.doc for h in ret.search("What is the return window for opened items?", date(2026, 12, 5)).final]
    assert docs.index("returns-update-2026.md") < docs.index("returns.md") if "returns.md" in docs else True
    assert docs[0] == "returns-update-2026.md"


def test_as_of_before_effective_date_excludes_newer_policy(ret):
    tr = ret.search("What is the return window for opened items?", date(2026, 1, 1))
    assert all(h.chunk.doc != "returns-update-2026.md" for h in tr.final) and tr.excluded
    assert tr.final[0].chunk.doc == "returns.md"


def test_superseded_note(ret):
    tr = ret.search("What is the return window for opened items?", date(2026, 12, 5))
    notes = ret.superseded_note(tr.final)
    assert any("returns-update-2026.md (effective 2026-06-01) supersedes returns.md" in n and "must say so" in n for n in notes)
    older_only = ret.search("What is the return window for opened items?", date(2026, 1, 1))
    assert not any("supersedes" in n and "returns-update" in n.split()[0] for n in ret.superseded_note(older_only.final))
    assert any("returns.md is superseded by returns-update-2026.md (effective 2026-06-01)" in n for n in ret.superseded_note(older_only.final))


# ---------------------------------------------------------------- query rewriting
def test_rewrite_skips_llm_without_history():
    mb = MockBackend()
    assert rewrite_query([], "and for Zone A?", S, mb) == "and for Zone A?" and mb.calls == 0


def test_rewrite_uses_history_and_valid_request():
    mb = MockBackend()
    q = rewrite_query(["What is the freight charge for Zone C?"], "and for Zone A?", S, mb)
    assert "freight" in q and "Zone A" in q and mb.calls == 1
    inspect.signature(anthropic.Anthropic(api_key="x").messages.create).bind(**mb.last_request)


def test_rewriting_fixes_followup_retrieval(ret):
    plain = [h.chunk.id for h in ret.search("what does it exclude?").final]
    fixed = [h.chunk.id for h in ret.search(rewrite_query(["How long is the warranty on pumps?"], "what does it exclude?", S, MockBackend())).final]
    assert any(c.startswith("warranty.md") for c in fixed) and fixed != plain


# ---------------------------------------------------------------- golden set + metrics
def test_golden_set_shape_and_expectations_exist(corpus):
    g = load_golden(ROOT / "data/eval/golden.jsonl")
    assert len(g) == 40 and len({x["id"] for x in g}) == 40
    assert {x["category"] for x in g} >= {"policy", "table", "sku", "followup", "contradiction"}
    for x in g:
        for e in x["expect"]:
            assert any(c.doc == e["doc"] and e["contains"] in c.text for c in corpus), (x["id"], e)


def test_first_rank_and_metric_arithmetic():
    mk = lambda d, t: Hit(Chunk(f"{d}#1", d, 1, t), 0)
    hits = [mk("a.md", "x"), mk("b.md", "needle here"), mk("c.md", "y")]
    assert first_rank(hits, [{"doc": "b.md", "contains": "needle"}]) == 2
    assert first_rank(hits, [{"doc": "b.md", "contains": "absent"}]) is None


def test_ablation_has_all_six_steps_and_final_config_uses_every_stage():
    assert len(STEPS) == 6 and STEPS[0].chunking == "fixed" and STEPS[1].chunking == "structured"
    last = STEPS[-1]
    assert last.cfg.dense and last.cfg.bm25 and last.cfg.rerank and last.cfg.effective_date and last.rewrite and last.cfg.k_candidates == 20 and last.cfg.k_final == 5


def test_measured_recall_at_5_on_golden_set_meets_target_and_is_reported_not_assumed():
    """Regression guard for the measured number (stand-in reranker + lexical embedder; see NOTES for caveats)."""
    g = load_golden(ROOT / "data/eval/golden.jsonl")
    res = ablation(g, POL, CAT, S, MockBackend())
    final = res[-1]
    assert final["n"] == 40 and final["recall"] >= 0.85
    assert final["mrr"] >= res[0]["mrr"]                     # the full pipeline ranks at least as well as the Ch4 baseline


def test_exact_sku_and_contradiction_categories_in_final_config():
    g = load_golden(ROOT / "data/eval/golden.jsonl")
    r = evaluate(STEPS[-1], g, POL, CAT, S, MockBackend())
    assert r["by_category"]["sku"] == 1.0 and r["by_category"]["contradiction"] == 1.0
    assert all(p["rank"] == 1 for p in r["per"] if p["category"] == "contradiction")     # newer doc is the TOP hit


# ---------------------------------------------------------------- faithfulness
def _hits(text):
    return [Hit(Chunk("x.md#1", "x.md", 1, text), 0)]


def test_faithfulness_proxy():
    ctx = _hits("Opened items may be returned within 7 days of delivery with a 20% restocking fee")
    assert faithfulness_proxy("Opened items may be returned within 7 days of delivery. [x.md#1]", ctx) == 1.0
    assert faithfulness_proxy("Customers receive unlimited lifetime refunds on everything purchased anywhere.", ctx) == 0.0
    assert faithfulness_proxy("Not in the documents.", ctx) is None


def test_llm_judge_parses_json_and_survives_garbage():
    class B:
        def __init__(self, text): self.text = text
        def create(self, **kw):
            o = lambda **k: type("O", (), k)()
            return o(content=[o(type="text", text=self.text)], usage=o(input_tokens=1, output_tokens=1))
    assert judge_faithfulness_llm("a", _hits("a"), S, B('{"supported": true, "unsupported_claims": []}'))["supported"] is True
    assert judge_faithfulness_llm("a", _hits("a"), S, B("sorry, cannot"))["supported"] is None


# ---------------------------------------------------------------- end to end
def test_answer_hybrid_cites_and_mentions_notes(monkeypatch):
    monkeypatch.setenv("DESK_DATA_DIR", str(ROOT / "data"))
    r = answer_hybrid("What is the return window for opened items?", S, load_retriever(), backend=MockBackend(), as_of=date(2026, 12, 5))
    assert r.hits[0].chunk.doc == "returns-update-2026.md" and r.cited and not r.invalid_citations


def test_answer_hybrid_system_prompt_has_date_rule_and_notes():
    mb = MockBackend()
    answer_hybrid("What is the return window for opened items?", S, load_retriever(ROOT / "data"), backend=mb, as_of=date(2026, 12, 5))
    sysmsg = mb.last_request["system"]
    assert "LATER effective" in sysmsg and "effective 2026-06-01" in sysmsg and "<context>" in sysmsg
    inspect.signature(anthropic.Anthropic(api_key="x").messages.create).bind(**mb.last_request)


def test_cli_ask_default_is_hybrid_and_handles_sku(monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_DATA_DIR", str(ROOT / "data"))
    assert cli.main(["ask", "--debug", "What is the price of MS-VLV-0200?"]) == 0
    out = capsys.readouterr().out
    assert "catalog.csv#MS-VLV-0200" in out and "[catalog.csv#MS-VLV-0200]" in out


def test_cli_as_of_changes_which_returns_policy_is_used(monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_DATA_DIR", str(ROOT / "data"))
    cli.main(["ask", "--debug", "--as-of", "2026-01-01", "What is the return window for opened items?"])
    old = capsys.readouterr().out
    cli.main(["ask", "--debug", "--as-of", "2026-12-05", "What is the return window for opened items?"])
    new = capsys.readouterr().out
    assert "returns-update-2026.md" not in old and "returns-update-2026.md#2" in new


def test_cli_eval_rag_prints_ablation(monkeypatch, capsys):
    monkeypatch.setenv("DESK_PROVIDER", "mock")
    assert cli.main(["eval-rag", "--golden", str(ROOT / "data/eval/golden.jsonl"), "--data", str(ROOT / "data")]) == 0
    out = capsys.readouterr().out
    assert "recall@5" in out and "5 + effective-date filtering" in out and "NOT a cross-encoder" in out


def test_chat_passes_user_history_to_retriever(tmp_path, ret):
    seen, it, out = [], iter(["How long is the warranty on pumps?", "what does it exclude?", "/quit"]), []

    def rt(q, hist):
        seen.append((q, list(hist)))
        rq = rewrite_query(hist, q, S, MockBackend())
        tr = ret.search(rq)
        return tr.final, rq, []
    run_chat(S, backend=MockBackend(), read=lambda _p: next(it), write=out.append, base=tmp_path, retriever=rt, debug=True)
    assert seen[0][1] == [] and seen[1][1] == ["How long is the warranty on pumps?"]
    assert "search query: How long is the warranty on pumps? what does it exclude?" in "".join(out)


def test_superseded_note_respects_as_of(monkeypatch, capsys):
    """Regression: as of a date before the newer policy took effect, the answerer must not be told the old one is superseded."""
    monkeypatch.setenv("DESK_PROVIDER", "mock"); monkeypatch.setenv("DESK_DATA_DIR", str(ROOT / "data"))
    cli.main(["ask", "--debug", "--as-of", "2026-05-31", "What is the return window for opened items?"])
    before = capsys.readouterr().out
    cli.main(["ask", "--debug", "--as-of", "2026-06-01", "What is the return window for opened items?"])
    on_day = capsys.readouterr().out
    assert "superseded" not in before and "returns-update-2026.md" not in before
    assert "supersedes returns.md" in on_day and "returns-update-2026.md#2" in on_day
