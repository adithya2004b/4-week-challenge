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
    a.add_argument("--temperature", type=float, help="sampling temperature (0-1)")
    a.add_argument("--no-rag", action="store_true", help="skip retrieval and call the model directly (Challenge 1 behaviour)")
    a.add_argument("--debug", action="store_true", help="print retrieved chunks and similarity scores")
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
                store = _open_store()
                retriever = lambda q: store.search(q, 4)
            run_chat(settings, model=args.model, window=args.window or int(os.environ.get("DESK_WINDOW_TOKENS", 8000)), pin_first=args.pin_first,
                     retriever=retriever, debug=args.debug)
        except DeskError as exc:
            print(f"desk: error: {exc}", file=sys.stderr)
            return 1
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
    try:
        if not args.no_rag:
            from .rag import answer, format_hits
            try:
                store = _open_store()
            except DeskError as exc:
                print(f"desk: error: {exc}", file=sys.stderr)
                return 1
            rr = answer(args.question, settings, store, model=args.model, k=args.k)
            if args.debug:
                print(format_hits(rr.hits) + "\n")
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
