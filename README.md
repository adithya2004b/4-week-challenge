# Desk — Meridian Supply Co. customer-operations agent

One continuously evolving application built across the 15 challenges of
*Agentic AI Engineering: 15 Progressive Coding Challenges*. Each challenge lands on `main` through its own
branch (`challenge/chNN-...`) and PR, and is marked with an annotated tag (`ch01` ... `ch15`).

## Quick start
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/generate_data.py      # seeded synthetic data -> data/
python scripts/validate_data.py      # 19 dataset checks
pytest                               # test suite
```
Credentials: copy `.env.example` to `.env`. With no `ANTHROPIC_API_KEY`, set `DESK_PROVIDER=mock` for the
offline deterministic provider (clearly labelled in output; see NOTES.md for what that does and does not prove).

## Commands (so far)
```bash
desk ask --no-rag "question"        # Ch1: one call
desk chat [--rag --debug]           # Ch2/Ch4: streaming chat, optionally grounded in policies
desk ingest                         # Ch4: index data/policies (idempotent)
desk ask [--debug] "question"       # Ch4: answer from policies with citations
desk extract && desk eval-extract   # Ch3: emails -> OrderRequest JSON, accuracy vs 15 labels
python scripts/ch04_probe.py        # Ch4: informal retrieval probe
desk eval-rag                       # Ch5: recall@5 / MRR / ablation
desk ask --tools "question"         # Ch6: one round of tool calling
desk mcp-serve [--http --port 8765]    # Ch8: meridian-ops MCP server (stdio, or Streamable HTTP with bearer tokens)
desk mcp-tools --mcp-config mcp_servers.json   # Ch8: list tools + estimated token cost of every connected server
desk run --mcp-config mcp_servers.json "task"  # Ch8: agent whose tools all come from MCP servers
desk run "task" [--max-steps N --max-tokens N --max-cost USD --timeout S --trace-file F]   # Ch7: agent loop (drafts go to outbox/, never sent)
```

## Layout
| Path | Purpose |
|---|---|
| `src/desk/` | the application |
| `data/` | catalog.csv, orders.db, policies/, emails/, PLANTED_MISMATCHES.json (generated, seed 20260604) |
| `scripts/` | data generation and validation |
| `tests/` | automated tests |
| `docs/CHECKLIST.md` | all 15 challenges and acceptance criteria |
| `NOTES.md` `ACTIVITY_LOG.md` `ARCHITECTURE.md` `DECISIONS.md` `AGENTS.md` | project documentation |

## Progress
See `ACTIVITY_LOG.md` for branches, PR URLs, merge SHAs and tags (only verified items are recorded).

## MCP (Challenge 8)
```bash
(cd mcp_third_party && npm ci)                      # pinned third-party servers + MCP Inspector (optional)
desk mcp-serve --http --port 8765                   # creates .desk/mcp_tokens.json (mode 600) on first start
export DESK_MCP_TOKEN=<reader or writer token from that file>
desk run --mcp-config mcp_servers.remote.json "Where is MS-10422?"
mcp_third_party/node_modules/.bin/mcp-inspector --cli --method tools/list -- desk mcp-serve
```
Any MCP client can use the server over stdio, e.g. an IDE assistant or desktop app with the command `desk` and args `["mcp-serve"]` (working directory = repo root). Not tested here.
