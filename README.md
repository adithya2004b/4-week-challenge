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
