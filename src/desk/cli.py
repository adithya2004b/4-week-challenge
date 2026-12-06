"""`desk` command line interface."""
from __future__ import annotations

import argparse
import sys

from .config import Settings
from .llm import DeskError, Reply, ask


def format_footer(r: Reply) -> str:
    tag = " | MOCK PROVIDER" if r.mock else ""
    retries = f" | attempts {r.attempts}" if r.attempts > 1 else ""
    return (f"--- tokens in {r.input_tokens} | out {r.output_tokens} | latency {r.latency_s:.2f}s "
            f"| est. cost ${r.cost_usd:.6f} | {r.model}{retries}{tag} ---")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="desk", description="Desk: Meridian Supply Co. operations assistant")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="send one question to the model and print the reply")
    a.add_argument("question")
    a.add_argument("--model", help="override DESK_MODEL")
    a.add_argument("--tools", action="store_true", help="let the model call tools (orders DB, catalog, stock, calculator, policies); one round")
    a.add_argument("--temperature", type=float, help="sampling temperature (0-1)")
    a.add_argument("--no-rag", action="store_true", help="skip retrieval and call the model directly (Challenge 1 behaviour)")
    a.add_argument("--debug", action="store_true", help="print the search query, retrieved chunks and scores")
    a.add_argument("--naive", action="store_true", help="use the Challenge 4 pipeline (fixed chunks, dense top-k, needs `desk ingest`)")
    a.add_argument("--as-of", help="YYYY-MM-DD: ignore policy documents not yet effective on this date (default: today)")
    a.add_argument("-k", type=int, default=4, help="chunks to retrieve (default 4)")
    i = sub.add_parser("ingest", help="chunk, embed and index policies/ into the vector store (idempotent)")
    i.add_argument("--policies", default="data/policies")
    i.add_argument("--chunk-tokens", type=int, default=500)
    i.add_argument("--overlap-tokens", type=int, default=50)
    c = sub.add_parser("chat", help="interactive multi-turn chat with streaming")
    c.add_argument("--model", help="override DESK_MODEL")
    c.add_argument("--window", type=int, default=None, help="max history tokens before old turns are dropped (default 8000 / DESK_WINDOW_TOKENS)")
    c.add_argument("--rag", action="store_true", help="ground answers in the policy index (naive: query = latest message)")
    c.add_argument("--debug", action="store_true", help="with --rag, print retrieved chunks each turn")
    c.add_argument("--pin-first", action="store_true", help="keep the first user message when the window slides")
    r = sub.add_parser("eval-rag", help="golden-set retrieval metrics (recall@5, MRR) and the ablation table")
    r.add_argument("--golden", default="data/eval/golden.jsonl")
    r.add_argument("--data", default="data")
    r = sub.add_parser("run", help="run the agent loop on a multi-step task (tools, stop conditions, readable trace)")
    r.add_argument("task")
    r.add_argument("--model")
    r.add_argument("--max-steps", type=int, default=15)
    r.add_argument("--max-tokens", type=int, default=60000, help="cumulative input+output token budget")
    r.add_argument("--max-cost", type=float, default=0.50, help="USD budget (estimated)")
    r.add_argument("--timeout", type=float, default=120.0, help="wall-clock seconds")
    r.add_argument("--max-repeats", type=int, default=2)
    r.add_argument("--trace-file", help="also write the trace as JSONL")
    e = sub.add_parser("extract", help="extract structured OrderRequests from all emails -> results.jsonl (+ needs_review.jsonl)")
    e.add_argument("--emails", default="data/emails")
    e.add_argument("--out", default="results.jsonl")
    e.add_argument("--review", default="needs_review.jsonl")
    e.add_argument("--model")
    v = sub.add_parser("eval-extract", help="field-level accuracy of results.jsonl against hand labels; also checks SKUs against the catalog")
    v.add_argument("--results", default="results.jsonl")
    v.add_argument("--labels", default="data/labels/extraction_labels.jsonl")
    v.add_argument("--catalog", default="data/catalog.csv")
    return p


def _index_dir():
    import os
    from pathlib import Path
    return Path(os.environ.get("DESK_INDEX_DIR", ".desk/index"))


def _open_store():
    from .store import VectorStore
    store = VectorStore(_index_dir())
    if not store.chunks:
        raise DeskError("No policy index found. Run `desk ingest` first (or use --no-rag).")
    return store


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.cmd == "chat":
        import os
        from .chat import run_chat
        try:
            retriever = None
            if args.rag:
                from .rag import load_retriever
                from .llm import make_backend
                ret, be = load_retriever(), make_backend(settings)
                from .retrieval import rewrite_query

                def retriever(q, hist):
                    rq = rewrite_query(hist, q, settings, be)
                    tr = ret.search(rq)
                    return tr.final, rq, ret.superseded_note(tr.final)
            run_chat(settings, model=args.model, window=args.window or int(os.environ.get("DESK_WINDOW_TOKENS", 8000)), pin_first=args.pin_first,
                     retriever=retriever, debug=args.debug)
        except DeskError as exc:
            print(f"desk: error: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "eval-rag":
        from pathlib import Path
        from .llm import make_backend
        from .rag_eval import ablation, format_ablation, load_golden
        d = Path(args.data)
        try:
            g = load_golden(Path(args.golden))
        except FileNotFoundError as exc:
            print(f"desk: error: {exc.filename} not found", file=sys.stderr)
            return 1
        res = ablation(g, d / "policies", d / "catalog.csv", settings, make_backend(settings))
        print(f"Golden set: {args.golden} ({len(g)} questions)\n")
        print(format_ablation(res))
        print("\nreranker = lexical pairwise stand-in (NOT a cross-encoder); embeddings = hashing (lexical, NOT semantic)"
              + ("; query rewriter = heuristic MOCK" if settings.provider == "mock" else ""))
        return 0
    if args.cmd == "ingest":
        from pathlib import Path
        from .store import VectorStore
        d = Path(args.policies)
        if not d.is_dir():
            print(f"desk: error: policies folder {d} not found", file=sys.stderr)
            return 1
        store = VectorStore(_index_dir())
        print(store.ingest(d, args.chunk_tokens, args.overlap_tokens))
        return 0
    if args.cmd == "extract":
        from pathlib import Path
        from .extract import run_batch
        try:
            res = run_batch(Path(args.emails), Path(args.out), Path(args.review), settings, model=args.model, progress=lambda s: print(s, file=sys.stderr))
        except DeskError as exc:
            print(f"desk: error: {exc}", file=sys.stderr)
            return 1
        ok = sum(r.status == "valid" for r in res)
        rep = sum(r.attempts - 1 for r in res if r.attempts)
        print(f"{len(res)} emails: {ok} valid, {len(res) - ok} needs_review | repair calls: {rep} | tokens in {sum(r.input_tokens for r in res)} "
              f"out {sum(r.output_tokens for r in res)} | est. cost ${sum(r.cost_usd for r in res):.4f}{' | MOCK PROVIDER' if settings.provider == 'mock' else ''}")
        print(f"wrote {args.out} and {args.review}")
        return 0
    if args.cmd == "eval-extract":
        from pathlib import Path
        from .extract_eval import accuracy_report, check_skus
        try:
            print(accuracy_report(Path(args.results), Path(args.labels))[0])
            print()
            print(check_skus(Path(args.results), Path(args.catalog))[0])
        except FileNotFoundError as exc:
            print(f"desk: error: {exc.filename} not found; run `desk extract` first", file=sys.stderr)
            return 1
        if settings.provider == "mock":
            print("\nNOTE: results came from the rule-based MOCK extractor, not a model; accuracy is not LLM evidence.")
        return 0
    if args.cmd == "run":
        from .agent import Limits, format_step, run_agent
        from .tools import default_registry
        steps_out = []
        def show(s):
            print(format_step(s), flush=True)
            steps_out.append(s)
        try:
            ar = run_agent(args.task, settings, default_registry(agent=True), model=args.model, on_step=show,
                           limits=Limits(args.max_steps, args.max_tokens, args.max_cost, args.timeout, args.max_repeats))
        except DeskError as exc:
            print(f"desk: error: {exc}", file=sys.stderr)
            return 1
        if args.trace_file:
            import json as _j
            with open(args.trace_file, "w", encoding="utf-8") as f:
                for s in steps_out:
                    f.write(_j.dumps({"step": s.n, "in": s.input_tokens, "out": s.output_tokens, "cumulative": s.total_tokens, "text": s.text, "elapsed_s": round(s.elapsed_s, 3),
                                      "calls": [{"tool": c.name, "args": c.args, "ok": c.ok, "result_chars": c.result_chars, "error": c.error_type} for c in s.calls]}) + "\n")
        print()
        print(ar.text)
        print()
        print(f"--- status {ar.status} | steps {len(ar.steps)} | tool calls {ar.tool_calls} | tokens in {ar.input_tokens} out {ar.output_tokens} | {ar.elapsed_s:.2f}s | "
              f"est. cost ${ar.cost_usd:.6f} | {ar.model}{' | MOCK PROVIDER' if ar.mock else ''} ---")
        return 0 if ar.status == "finished" else 2
    if args.cmd == "ask" and args.tools:
        from .toolcall import answer_with_tools
        from .tools import default_registry
        try:
            tr = answer_with_tools(args.question, settings, default_registry(), model=args.model)
        except DeskError as exc:
            print(f"desk: error: {exc}", file=sys.stderr)
            return 1
        for c in tr.calls:
            print(f"  tool> {c.name}({', '.join(f'{k}={v!r}' for k, v in c.args.items())}) -> {'ok' if c.ok else 'ERROR'} | {c.result_chars} chars | {c.ms:.1f}ms")
        if tr.calls:
            print()
        print(tr.text)
        if tr.unanswered_tool_requests:
            print(f"\nWARNING: the model asked for {tr.unanswered_tool_requests} more tool call(s) after the single round; they were not run.")
        print()
        print(f"--- tokens in {tr.input_tokens} | out {tr.output_tokens} | latency {tr.latency_s:.2f}s | est. cost ${tr.cost_usd:.6f} | {tr.model}"
              f"{' | MOCK PROVIDER' if tr.mock else ''} | model calls {tr.model_calls} | tool calls {len(tr.calls)} ---")
        return 0
    try:
        if not args.no_rag:
            from .rag import answer, answer_hybrid, format_hits, load_retriever
            if args.naive:
                try:
                    rr = answer(args.question, settings, _open_store(), model=args.model, k=args.k)
                except DeskError as exc:
                    print(f"desk: error: {exc}", file=sys.stderr)
                    return 1
            else:
                from datetime import date
                rr = answer_hybrid(args.question, settings, load_retriever(), model=args.model,
                                   as_of=date.fromisoformat(args.as_of) if args.as_of else date.today())
            if args.debug:
                print(format_hits(rr.hits) + "\n")
            for n in rr.notes:
                print(f"NOTE: {n}")
            print(rr.text)
            if rr.invalid_citations:
                print(f"\nWARNING: citations not among the retrieved chunks: {', '.join(rr.invalid_citations)}")
            print()
            print(f"--- tokens in {rr.input_tokens} | out {rr.output_tokens} | latency {rr.latency_s:.2f}s | est. cost ${rr.cost_usd:.6f} | {rr.model}"
                  f"{' | MOCK PROVIDER' if rr.mock else ''} | cited {len(rr.cited)}{' | refused: not in documents' if rr.refused else ''} ---")
            return 0
        reply = ask(args.question, settings, model=args.model, temperature=args.temperature)
    except DeskError as exc:
        print(f"desk: error: {exc}", file=sys.stderr)
        return 1
    print(reply.text)
    print()
    print(format_footer(reply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
