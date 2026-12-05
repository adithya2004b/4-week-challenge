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
    c = sub.add_parser("chat", help="interactive multi-turn chat with streaming")
    c.add_argument("--model", help="override DESK_MODEL")
    c.add_argument("--window", type=int, default=None, help="max history tokens before old turns are dropped (default 8000 / DESK_WINDOW_TOKENS)")
    c.add_argument("--pin-first", action="store_true", help="keep the first user message when the window slides")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.cmd == "chat":
        import os
        from .chat import run_chat
        try:
            run_chat(settings, model=args.model, window=args.window or int(os.environ.get("DESK_WINDOW_TOKENS", 8000)), pin_first=args.pin_first)
        except DeskError as exc:
            print(f"desk: error: {exc}", file=sys.stderr)
            return 1
        return 0
    try:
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
