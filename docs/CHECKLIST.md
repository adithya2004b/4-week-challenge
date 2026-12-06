# Implementation checklist (source: *Agentic AI Engineering: 15 Progressive Coding Challenges*, 19 pp.)

Legend: `[ ]` open, `[x]` done and verified (evidence in NOTES.md / ACTIVITY_LOG.md). Ch 1-7: raw provider SDK only, no agent frameworks.

## Foundation
- [x] Seed data: catalog.csv (~200), orders.db (~500, 10 planted mismatches), policies/ (13, tables, contradictory pair), emails/ (30), seeded + validated

## Stage 1 — Talking to a model
- [x] **Ch1 One call** (implemented; real-model criteria BLOCKED, no API key: see NOTES.md) — `desk ask` · env key/model · footer (in/out tokens, latency, cost) · retry/backoff max 3 · *Done:* sensible answer; footer every call; forced 429/network failure retries then clear error · *Stretch:* --model/--temperature, 5x runs at T0/T1 · *Break:* "My name is Ravi" then "What is my name?"; long question blank terminal; Meridian opened-item return window invention
- [x] **Ch2 Conversation** (implemented; real-model behaviour BLOCKED, no API key; see NOTES.md) — `desk chat` · streaming · system prompt (role, tone, "say if unknown") · /reset /save /load JSON · tokens per turn + running total · sliding window · *Done:* follow-ups work; visible streaming; saved session reloads · *Stretch:* pin system + first user msg · *Break:* 5 emails → order lines, 3 runs diff; 40 turns then ask turn 2 (parked for Ch9)
- [x] **Ch3 Structured outputs** (implemented; real-model accuracy BLOCKED, no API key; see NOTES.md) — OrderRequest schema · schema mode · validate + <=2 repairs · needs_review · batch 30 → results.jsonl · hand-label 15, field accuracy · *Done:* 100% valid or needs_review; one-command report; multi-intent defined in schema · *Stretch:* small vs large model · *Break:* count nonexistent SKUs; unsourced policy answer
## Stage 2 — Knowledge
- [x] **Ch4 Naive RAG** (implemented with a lexical embedder + mock answerer; real-model/semantic-embedding behaviour BLOCKED; see NOTES.md) — `desk ingest` (500-tok chunks/50 overlap, embed, vector DB, idempotent) · `desk ask` top-4, answer only from context, citations `[returns.md#3]`, "not in the documents" · --debug · *Break:* exact SKU, table answer, contradiction, vague follow-up, retrieval quality as a number
- [x] **Ch5 Advanced RAG** (implemented with lexical stand-ins; recall@5 target PARTIAL, see NOTES.md) — golden set 40 Qs · recall@5, MRR, faithfulness · structure-aware chunks w/ context header · dense top20 + BM25 top20 → RRF top20 → cross-encoder → top5 · query rewriting · effective-date filtering · ablation table · *Done:* recall@5 >= 0.85 **measured**; exact SKU works; newer policy answer says so
## Stage 3 — Hands
- [x] **Ch6 Tool calling** (implemented; model behaviour BLOCKED, mock planner only; see NOTES.md) — get_order, search_catalog, check_stock, calculate (safe eval), search_policies · validated args · structured errors · parallel calls · logged
- [x] **Ch7 Agent loop** (implemented; model planning BLOCKED, mock planner only; see NOTES.md) — loop, max steps / budget / timeout / repeat detector · draft_email → outbox/ (no send) · agentic RAG · trace · Apex task end-to-end · impossible task stops on budget
- [x] **Ch8 MCP** (implemented; real-model use BLOCKED; IDE/desktop client NOT RUN, MCP Inspector PASS; see NOTES.md) — meridian-ops server (tools, resources, prompt) · stdio + Streamable HTTP · auth + read/write scopes · agent as MCP client w/ config · third-party server · zero hard-coded tools
## Stage 4 — Last
- [ ] **Ch9 Context + memory** — budget meter · tool-result hygiene · compaction · tool search · scratchpad · per-customer memory · prompt caching · 60-step task · cost table
- [ ] **Ch10 Harness** — permissions (allow/ask/deny + arg rules, modes) · hooks · sandbox (no net, one dir) · skills · AGENTS.md · JSONL sessions + --resume · self-verification
## Stage 5 — Orchestration
- [ ] **Ch11 Durable workflows** — refund graph · 4 patterns · interrupt/resume · idempotency · retries · transition log · timeline
- [ ] **Ch12 Multi-agent** — orchestrator + pricing/policy/summariser · parallel w/ limits · verifier · A2A · single vs multi benchmark · report planted mismatches found (of 10)
## Stage 6 — Trustworthy
- [ ] **Ch13 Evals + observability** — OTel spans · 50+ tasks · code/LLM/trajectory graders · judge-human agreement · 3-5 trials · CI gate · error analysis
- [ ] **Ch14 Security** — threat model · 30+ attacks · attack-success-rate · defences · before/after table · PII-free traces
## Stage 7 — Shipping
- [ ] **Ch15 Capstone** — API (SSE, jobs, webhooks) · workers/queue · tenants · gateway · routing · release process · observability · load (50 sessions) + chaos tests · runbook
