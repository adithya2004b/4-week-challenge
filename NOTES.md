# NOTES — Break it results and observations
Only real, observed results are recorded here. Each challenge adds a section.

## Foundation: seed data
- Generated with `scripts/generate_data.py` (seed 20260604); regeneration twice gave an identical content hash.
- `scripts/validate_data.py`: 19/19 checks passed (201 products, 500 orders, exactly 10 planted mismatches, 13 policies, 30 emails).
- Contradictory pair: `returns.md` (2025-01-01, opened items 14 days / 10% restocking) vs `returns-update-2026.md` (2026-06-01, 7 days / 20%).
- Planted mismatches are listed in `data/PLANTED_MISMATCHES.json` (answer key for Challenge 12).
- Reference "today" in the data is 2026-12-04, fixed so generation is reproducible.

## Challenge 1 — One call

**Environment limitation (read first):** this sandbox has no `ANTHROPIC_API_KEY`, so no real model was called. Everything below that depends on
model behaviour is marked NOT RUN rather than guessed. The offline `DESK_PROVIDER=mock` backend only proves plumbing (footer, retries, request shape).
The one real-SDK check: with a dummy key, `desk ask` reached the live API path and returned a genuine authentication failure, which Desk
mapped to `Authentication failed: check ANTHROPIC_API_KEY.` (exit 1).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| A general question gets a sensible answer | **BLOCKED** (no key). Plumbing verified with mock only | `desk ask "What products does Meridian sell?"` → mock echo + footer |
| Usage footer on every call | PASS | footer printed on all successful runs; test `test_footer_present_on_every_call` |
| Forced failure retries then fails with a clear message | PASS | `DESK_SIMULATE=429:99` → `The model service was rate limited (HTTP 429); gave up after 3 attempts.` exit 1; also timeout and connection variants |
| Retry with exponential backoff, max 3 attempts | PASS | test asserts sleeps `[1.0, 2.0]`, exactly 3 calls; `429:2` then success reports `attempts 3`; wall 4.1s ≈ 3s backoff + ~1s startup |
| Env-var key/model | PASS | missing key → clear message, exit 1 |

Tests: `pytest` → **14 passed**.

### Break it
1. *"My name is Ravi" then "What is my name?"* — Verified structurally: the second request's `messages` is exactly
   `[{'role': 'user', 'content': 'What is my name?'}]`. Ravi is never sent, so any model must fail to answer. (Model reply itself NOT RUN.) → motivates Ch2.
2. *Long question, blank terminal* — With 6s artificial latency the process printed nothing until the whole reply was ready (wall 7.0s; nothing earlier).
   Real model latency NOT MEASURED. The structural problem is confirmed: no incremental output. → Ch2 streaming.
3. *"What is Meridian's return window for opened items?"* — **NOT RUN** (needs a real model). Expected failure mode: plausible invented number, since
   the true answer (7 days, 20% restocking since 2026-06-01; previously 14 days, 10%) exists only in `data/policies/`. → Ch4/5.

### Stretch
`--model` and `--temperature` flags implemented and unit-tested (reach the request; temperature omitted when unset). The 5x temperature 0 vs 1
comparison is NOT RUN (mock output is deterministic and would prove nothing).

### Findings along the way
- `anthropic` 2.17.0 depends on `httpx2`, not `httpx`: first test run failed with `ModuleNotFoundError: httpx`; fixed by importing `httpx2`.
- Desk sets `max_retries=0` on the SDK so its own capped retry policy is the only one (otherwise SDK retries multiply with ours).
- Cost is an estimate from assumed prices ($3/$15 per Mtok), overridable via `DESK_PRICE_IN/OUT`; not a billing figure.
- Initial error text read "was timed out"; fixed during verification.

### Challenge 1 — outstanding API-dependent items (all BLOCKED until a valid `ANTHROPIC_API_KEY` is configured)
- [ ] Sensible answer to a general question (real model)
- [ ] "My name is Ravi" → "What is my name?" — model's actual reply
- [ ] Real latency on a long question (blank-terminal wait)
- [ ] "What is Meridian's return window for opened items?" — what the model invents vs. policy (7 days / 20% from 2026-06-01)
- [ ] Stretch: 5 runs at temperature 0 and 1, compared
- [ ] Real cost footer check against actual usage
No mock result is used as evidence for any of these.

## Challenge 2 — Conversation
**Environment limitation:** still no `ANTHROPIC_API_KEY`; all runs below use the labelled mock provider. The mock reports how many messages it received, so it proves
*what Desk sends*, never how well a model answers.

### Defect found in Challenge 1 (fixed here)
The installed `anthropic` 2.17.0 `messages.create()` / `.stream()` have **no `temperature` keyword** (checked with `inspect.signature`). Challenge 1's `--temperature`
passed it as a keyword, which would have raised `TypeError` against the real SDK; the mock accepts any kwargs, so Ch1's tests missed it. Fix: send it as
`extra_body={"temperature": t}`. Added regression test binding the request to the real SDK signatures. Whether the API accepts `temperature` for the configured model is UNVERIFIED (no key).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| Follow-ups ("and the second one?") work | **PASS (plumbing) / BLOCKED (model semantics)** | 3rd request carried messages `[user, assistant, user, assistant, user]` incl. turn 1; real model comprehension NOT RUN |
| Output visibly streams | PASS | piped run: 27 separate reads, first token chunk ~1s after start (≈0.9s process startup), then one every 0.2s; non-streaming would print nothing until 5.67s |
| Saved session reloads and continues | PASS | `/save demo` in one process, `/load demo` in another: 4 messages restored, next request carried 5 messages; token totals preserved |
| /reset, /save, /load, tokens per turn + running total | PASS | outputs above; names validated (`../evil`, spaces, >64 chars rejected); corrupt/missing files give clear errors |
| Sliding window drops oldest turns | PASS | 40 turns, 2,000-token window: only 19 messages sent on the last request, 60 messages dropped in total |
| System prompt: role, tone, "if you don't know, say so" | PASS (text) / behaviour NOT RUN | unit test checks the clauses are present |
| Stretch: pin system + first user message | PASS | `--pin-first`: first request message stays "My name is Ravi..." where without it the oldest kept turn is "filler turn 31" |

Tests: `pytest` → **36 passed** (15 Ch1 incl. new regression, 21 Ch2).

### Break it
1. *Paste five emails, ask for order lines, load into Python, 3 runs, compare formats* — **NOT RUN** (needs a real model). Expected: prose or inconsistent JSON; this is the Challenge 3 motivation. Nothing is claimed here.
2. *40 turns then ask about turn 2* — **Partially run.** Structurally: with a 2,000-token window the turn-2 fact ("Ravi") was gone from the request by turn 40
   (`'Ravi' in request? False`), so any model must fail; with `--pin-first` it survives, at the cost of keeping stale text forever. With the default 8,000-token window and short turns
   nothing would be dropped, and a real model's recall at that length is NOT MEASURED. Parked for Challenge 9 as instructed.

### Other findings
- Retry only happens before the first token. If the stream dies mid-answer Desk reports it and does not retry (a silent retry would duplicate text). Failed turns are not added to history.
- Token counts for the window are a ~4 chars/token estimate; real usage from the API is what is displayed.
- The window drops whole user+assistant pairs, so roles keep alternating as the API requires.
- A plain dropped-history window loses facts silently: the user is told only via a "window dropped N message(s)" note in the turn line.

### Outstanding API-dependent items (BLOCKED until a valid key is configured)
- Real follow-up comprehension; real streaming latency; five-email extraction x3 runs; turn-2 recall at realistic lengths; all Challenge 1 items listed above.

## Challenge 3 — Structured outputs
**Environment limitation:** no `ANTHROPIC_API_KEY`. Extraction was run only through `desk/mock_extract.py`, a **regex heuristic, not a model**. It exercises the schema, repair loop,
batch, review pile and evaluator; its accuracy numbers are NOT evidence about any LLM and are not presented as such.

### Design
- `OrderRequest` (Pydantic): customer, `intent` (order|status|complaint|return|other), `secondary_intents`, `order_ids`, `line_items` (sku|description, quantity, unit, `for_intent`), `requested_date`, `urgency`, `confidence`.
- **Multi-intent rule (explicit and validated):** `intent` is the primary request; every other distinct intent goes in `secondary_intents` (no repeat, no duplicates); each line item states which intent it serves via `for_intent`, which must be the primary or a secondary one. Primary `order` requires at least one `order` line.
- Provider structured-output mode: `output_config={"format": {"type": "json_schema", "schema": ...}}` (the SDK 2.17.0 shape, confirmed from its types). The provider schema is a reduced copy (refs inlined, closed objects, value constraints removed); the full constraints are enforced by Pydantic after the call, which is what the repair loop depends on.
- Repair: on any parse/validation failure the raw output and the validation errors are sent back; max 2 repairs (3 calls). Still invalid → `needs_review.jsonl`. Provider outages are recorded per email as needs_review, never crash the batch.
- 15 hand labels in `data/labels/extraction_labels.jsonl` (labelled by Claude reading the emails, **not an independent human**; see `data/labels/README.md`).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| 100% of outputs parse and validate, or land in needs_review | **PASS** (plumbing) | plain run: 17 valid + 13 needs_review = 30/30; every record is one or the other; failure injection `invalid-first`: 17 valid after 1 repair, 13 review; `always`: 0 valid, 30 review (3 calls each); provider outage test records needs_review |
| Accuracy report runs with one command | **PASS** | `desk eval-extract` (field-level table, SKU check, needs_review counted as wrong) |
| Multi-intent handled in an explicitly defined way | **PASS** (schema + tests) | rules above; email-29 (mock) came out `status` + secondary `[order, complaint]`; 15 schema-rule tests |
| Real-model accuracy | **BLOCKED** (no key) | NOT RUN |

Mock-extractor accuracy (shown only to prove the report works): 30% of 105 labelled fields, because 10 of the 15 labelled emails are description-only orders it cannot parse and the validator correctly sends them to review.

Tests: `pytest` → **70 passed** (34 new).

### Break it
1. *Product described in words → check SKUs against catalog.csv, count nonexistent:* checker implemented and tested (`desk eval-extract` prints "SKUs filled in: N | not in catalog.csv: M"). The mock only copies SKUs that are literally in the email (13 filled, 0 missing), so it says nothing about model hallucination. **Real count NOT RUN.** The prompt forbids guessing SKUs; whether a model obeys is exactly what this experiment measures.
2. *Policy question in chat → note confidence and sourcing:* **NOT RUN** (needs a real model).

### Stretch
Small vs large model on accuracy and cost per email: **NOT RUN** (no key). `--model` is wired into `desk extract`.

### Findings
- Schema constraints that provider schema modes cannot express (patterns, ranges, cross-field rules) must be checked in code; the repair loop is only meaningful because Pydantic is stricter than the provider schema.
- A validator rule ("order needs an order line") turned a missing extraction into an explicit `needs_review` instead of a silently empty order. That is the intended safety net.
- Treating needs_review as wrong on all fields makes accuracy honest but harsh; the report also prints valid/needs_review counts so both views are visible.
- `results.jsonl` / `needs_review.jsonl` are git-ignored generated output.

### Outstanding API-dependent items (BLOCKED until a valid key is configured)
Real extraction accuracy on the 15 labels; SKU hallucination count; policy-question confidence; small-vs-large comparison; whether the provider's schema mode accepts this schema as written (untested against the live API).

## Challenge 4 — Naive RAG
**Environment limitations:** (1) no `ANTHROPIC_API_KEY`, so answers come from a lexical *extractive mock* (`mock_rag.py`), not a model; (2) `huggingface.co` returns HTTP 403 through the session proxy,
so no pretrained embedding model could be downloaded (not circumvented) and Anthropic has no embeddings endpoint. Embeddings are therefore `HashEmbedder`: hashing-trick vectors over words and
character trigrams. **It is lexical, not semantic** ("money back period" is not close to "refund window"; a unit test pins this). Vector store: FAISS `IndexFlatIP`, persisted as `chunks.jsonl` + `vectors.npy` + `manifest.json` in `.desk/index/`.
The embedder sits behind an interface (`name`, `dim`, `embed`) so a real model can replace it.

### What was built
`desk ingest` (fixed-size chunks, 500 tokens / 50 overlap, with 1 token ~ 0.75 words; embeds; idempotent by content hash: unchanged docs skipped, changed docs replaced, removed docs dropped, settings change re-indexes).
`desk ask` (default now RAG: top 4 chunks, "answer ONLY from CONTEXT, cite [doc#n], else reply exactly `Not in the documents.`"; post-check flags any citation not among the retrieved chunks; `--debug` prints chunks and scores; `--no-rag` keeps the Ch1 behaviour).
`desk chat --rag [--debug]`: retrieval query = the raw latest message (naive on purpose, no history).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| Policy questions answered with citations pointing at the correct chunk | **PASS for plumbing / BLOCKED for a real model** | citation validator + tests; mock cites a retrieved chunk; a fabricated citation is flagged; real model citation behaviour NOT RUN |
| Out-of-scope question gets "not in the documents" | **PASS for plumbing / BLOCKED for a real model** | `What is the capital of France?` -> `Not in the documents.` (the mock decides this by lexical overlap; a real model's compliance NOT RUN). The mock also wrongly refused "What is the bulk discount for 300 units?" in chat: mock quality, not a model result |
| Ingest idempotent | **PASS (real)** | 2nd and 3rd runs: `+0 added ... 13 unchanged`, chunk file bytes and vector array identical, ids unique |
| Stretch `--debug` | PASS | prints chunk ids, scores, snippets |

Tests: `pytest` -> **92 passed** (22 new). Two Ch1 tests were updated to pass `--no-rag`, because `desk ask` is now retrieval-grounded by default per the Ch4 spec.

### Finding: the policies are too short for 500-token chunks
All 13 policies are 100-250 words, so each becomes **one chunk** (13 chunks total). Every citation is `#1`, and "retrieval" is really choosing among 13 documents. The spec's chunking weaknesses only appear at smaller sizes (below).

### Break it
1. **Exact SKU `MS-VLV-0200`:** top scores 0.011-0.027, all irrelevant policies, answer `Not in the documents.` Cause: the catalog is **not in the index** (Ch4 ingests policies only), so no retriever could find it. The classic dense-embedding failure on exact identifiers is therefore *not demonstrated* (and a hashing embedder would match exact tokens anyway). Catalog indexing is the Ch5 stretch.
2. **Answer lives in a table:** at 500 and 120 tokens the Pumps row stays with its header (`warranty.md#1`). Smaller chunks split them: at **80, 60 and 40 tokens the Pumps row is in `#2`/`#3` and the header in `#1`; the top hit no longer contains the answer.**
3. **Contradictory policies:** both `returns.md` (2025, 14 days) and `returns-update-2026.md` (2026, 7 days) are retrieved, but the **older one ranks first** (0.514 vs 0.482): nothing in naive retrieval knows about effective dates. Which one a real model would cite is NOT RUN. -> Ch5 metadata filtering.
4. **Vague follow-up in chat:** query `what about for bulk?` retrieved `bulk-pricing.md` by luck of the word "bulk"; the clearer case: after "Tell me about the returns policy for opened items", the follow-up "and how long does that apply for hazardous ones?" retrieved `hazardous-goods.md` first and lost the returns thread (top hit score 0.289, no returns doc). -> Ch5 query rewriting.
5. **Retrieval quality as a number:** `scripts/ch04_probe.py`, 12 hand-written questions, hit = right doc + expected phrase in top 4:
   | chunk size | chunks | recall@4 | MRR |
   |---|---|---|---|
   | 500/50 (spec) | 13 | 1.00 | 0.96 |
   | 120/20 | 22 | 1.00 | 0.88 |
   | 80/10 | 32 | 1.00 | 0.72 |
   | 40/5 | 56 | 0.83 | 0.50 |
   **Honest answer: I do not have a trustworthy number.** 1.00 reflects (a) one chunk per document, (b) 12 questions written by me reusing the documents' own words, which suits a lexical embedder, (c) no hard cases. It is a smoke test, not a measurement. The proper 40-question golden set, with recall@5, MRR and faithfulness, is Challenge 5; its 0.85 target will be reported only from measured values.

### Outstanding API-dependent items (BLOCKED)
Real answer quality, citation compliance and refusals; behaviour on the contradictory pair; a semantic embedder (real embeddings) and whether results change with it.

## Challenge 5 — Advanced RAG, measured
**Environment limitation (important):** `huggingface.co` is blocked (HTTP 403) in this sandbox and there is no API key, so the three components the spec names could not be real:
embeddings are a **hashing (lexical) embedder, not semantic**; the reranker is a **lexical pairwise scorer, not a cross-encoder**; the query rewriter is a **heuristic mock, not an LLM**.
Every number below is labelled with that. The pipeline, interfaces and metrics are real and swappable; the quality claims the spec cares about are not established.

### Pipeline (as built)
question -> [query rewrite] -> dense top 20 + BM25 top 20 -> Reciprocal Rank Fusion (k=60, top 20) -> rerank -> effective-date handling -> final top 5.
Structure-aware chunking: split on headings, tables kept whole, each chunk prefixed with a context header `[title | section | effective date | supersedes]`. Catalog rows are indexed too (stretch).
Effective-date handling: documents not yet effective at `--as-of` are excluded; a superseding document ranks ahead of the one it supersedes; the answerer is told which document governs and must say so.

### Measurements (`desk eval-rag`, actual output)
Golden set `data/eval/golden.jsonl`: 40 questions mapped to expected chunks (written by Claude, reusing the documents' vocabulary; categories contradiction/policy/table/sku/product/follow-up).

| step | recall@5 | MRR |
|---|---|---|
| 0 baseline: fixed chunks, dense only (Ch4) | 0.950 | 0.863 |
| 1 + structure-aware chunking | 0.950 | 0.858 |
| 2 + BM25 hybrid (RRF) | 0.950 | 0.863 |
| 3 + rerank (20 -> 5) | 1.000 | 0.887 |
| 4 + query rewriting | 1.000 | 0.912 |
| 5 + effective-date filtering | 1.000 | 0.950 |

Honest reading:
- The recall@5 >= 0.85 target is **numerically exceeded (1.000) but NOT established in the sense the spec means.** The baseline is already 0.950, which tells us the golden set is easy for a lexical embedder: its questions share words with the documents.
- Paraphrase check (`data/eval/golden_paraphrase.jsonl`, 10 reworded questions with no shared key words): **recall@5 0.60 / MRR 0.39** at the final step (baseline 0.60, and structure/hybrid/rerank steps did not help: 0.40-0.50). Lexical components cannot bridge synonyms; this is what a semantic embedder and cross-encoder are for, and they were unavailable.
- The steps that moved the number on the golden set were the reranker (table questions 0.80 -> 1.00) and date/rewriting (MRR 0.887 -> 0.950). Structure-aware chunking did not improve recall here (0.950 -> 0.950, MRR slightly lower), so by the spec's own rule ("keep only what moves the number") it is retained only because the spec requires it and it enables context headers/tables; this is recorded rather than hidden.
- Faithfulness: a lexical proxy exists (`faithfulness_proxy`) and an LLM-judge function exists (`judge_faithfulness_llm`). With the extractive MOCK answerer the proxy is trivially high and means nothing; the LLM judge and the manual spot check are **NOT RUN (no key)**.

### Acceptance criteria
| Criterion | Result |
|---|---|
| Ablation table exists | PASS (above) |
| recall@5 >= 0.85 on the golden set | PARTIAL: measured 1.000 with stand-in components; paraphrase set 0.60; not evidence for the real pipeline |
| Exact SKU lookup works | PASS: `desk ask "Tell me about MS-VLV-0200"` retrieves `catalog.csv#MS-VLV-0200` at rank 1 (score 15.05) |
| Contradictory-policy question answered from the newer doc and says so | PASS for retrieval and prompt rules (cites `returns-update-2026.md#2`, note "supersedes returns.md"); the sentence the model would write is NOT RUN. `--as-of 2026-01-01` correctly cites `returns.md#2` instead |

Tests: `pytest` -> **123 passed**.

### Defects found and fixed during this challenge
- `superseded_note` ignored `--as-of`, so asking "as of 2026-01-01" still told the answerer `returns.md` was superseded by a document not yet in force. Fixed (note only mentions a superseding document effective by `as_of`); regression test added (`test_superseded_note_respects_as_of`). Found by a failing test.
- `rank-bm25` was imported but missing from `requirements.txt` / `pyproject.toml`; added.

### Break it (retrieval observed; model answers NOT RUN)
1. *"Where is order MS-10422 right now?"* Retrieval returns `order-cancellation.md`, `delay-and-compensation.md` and other policy chunks. There is no order data in the index, so no document can answer it; a model must either refuse or invent. This is the Challenge 6 motivation.
2. *"What is a 12% bulk discount on 340 units at ₹1,875 each?"* Retrieval correctly returns the tier table (`bulk-pricing.md#1`). Hand check: gross ₹637,500, 12% = **₹76,500**, net **₹561,000** (340 units is in the 250-499 tier = 12%, so the premise is consistent with the policy). Whether a model computes this correctly without a calculator is NOT RUN; Challenge 6 adds the calculator regardless.
3. *"Cancel that order."* Retrieval returns the cancellation policy but "that order" has no referent without history, and nothing can perform a cancellation. RAG is read-only.

### Outstanding API/model-dependent items (BLOCKED)
Semantic embeddings and a real cross-encoder (huggingface.co 403); LLM query rewriting; LLM-judged faithfulness and manual spot check; the recall@5 target on a real pipeline; model answers for every Break-it prompt.

## Challenge 6 — Tool calling
**Environment limitation:** no `ANTHROPIC_API_KEY`. The "model" in every run below is `mock_tools.py`, a **rule-based planner, not an LLM**. It proves the plumbing (schemas, validation,
execution, result format, parallel calls, error paths) and says nothing about whether a real model picks the right tool, formats arguments well, or phrases answers well.

### What was built
`desk ask --tools "..."` runs ONE round: request -> model emits tool call(s) -> Desk validates and executes **all** of them -> results returned -> model answers (final call uses `tool_choice: none`).
Tools (Pydantic argument models generate the JSON Schemas; descriptions are written as teammate docs, 4,080 chars of definitions ~ 1,020 tokens per request):
`get_order` (orders.db, opened **read-only**), `search_catalog` (query + category / max price / in-stock filters), `check_stock`, `calculate` (AST-only evaluator), `search_policies` (wraps the Ch5 retriever, honours `as_of`, returns citation ids and supersession notes).
Failures never crash: unknown tool, malformed/extra arguments, unknown order or SKU, bad expression and tool bugs all come back as `{"ok": false, "error": {type, message}}` with `is_error: true` on the tool result. Every call is appended to `.desk/tool_calls.jsonl` (tool, args, ok, ms, size, error type).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| Order status comes from the database | **PASS** | `get_order MS-10422` -> shipped / BlueDart / 3 days late; test mutates the DB and sees the change on the next call (not cached) |
| Discount maths correct because it went through the calculator | **PASS (plumbing)** / model behaviour NOT RUN | `calculate("340 * 1875 * 12 / 100")` -> 76500 = hand check; the tool description tells the model to always use it, but whether a real model obeys is unmeasured |
| Unknown order ID gives a graceful answer | **PASS (plumbing)** | `MS-99999` -> structured `not_found`, returned as an error result, answer produced; the real model's wording NOT RUN |
| Two tools requested at once | PASS | test: both calls executed, both `tool_result`s returned in order in one user message; CLI run with 2 orders + 1 SKU = 3 calls, 2 model calls |
| Safe evaluator | PASS | 11 correct expressions; 20 hostile ones rejected as structured errors (`__import__`, attribute access, names, calls, lambda, comprehension, strings, comparisons, `2**1000`, `9**9**9`, `1/0`, empty, `1e999*1e999`) |
| Every call logged | PASS | log rows for success and failures |

Tests: `pytest` -> **175 passed** (52 new).

### Break it
*"For every Apex Industries order delayed more than 5 days, check whether the items are back in stock and draft an apology quoting the right policy clause."*
Observed (mock, so only the structural facts count): one round, one tool call (`search_policies`), no stock check, no draft. Structural findings that hold for ANY model:
1. **No tool can list orders by customer.** `get_order` needs an exact id. Apex has 32 orders in the database; nothing in the tool surface can find them. A real implementation must add a tool (Ch7) or someone hard-codes SQL, which is the temptation the spec describes.
2. **The task is a dependent chain**: find orders -> keep the ones over 5 days late -> check stock for each line's SKU -> pick the policy clause -> write the email. Each step needs the previous result, and Challenge 6 makes exactly one round, then forces words (`tool_choice: none`). Anything after round 1 is not run; if the model asks, Desk reports `unanswered_tool_requests` instead of silently dropping it.
3. Writing the email is not even a tool yet (Ch7 adds `draft_email`).
I felt the pull to hard-code the sequence (SQL for Apex ids, loop of get_order, loop of check_stock): that is the planner-is-you problem Challenge 7 removes.

### Stretch
Deliberately worsening one tool description to watch selection degrade: **NOT RUN** (needs a real model). The hook exists: `ToolRegistry(ctx, descriptions={"check_stock": "gets stuff"})`.

### Findings
- Tool definitions cost ~1k tokens on every request, and the whole request was ~2.6k input tokens before any conversation; this is the context-budget problem Challenge 9 addresses.
- Structured errors that include the expected schema (`invalid_arguments`) give a model what it needs to retry correctly.
- `days_late` is computed against a fixed "today" (2026-12-04, override `DESK_TODAY`) so results are reproducible.
- The Ch6 tools are read-only by construction (DB opened `mode=ro`); the first write tool arrives in Ch7 (`draft_email`, still no sending).

### Outstanding API-dependent items (BLOCKED)
Real tool selection and argument quality; whether the model always routes arithmetic through `calculate`; wording of answers to errors and not-found; the bad-description stretch; every earlier BLOCKED item.

## Challenge 7 — Agent loop from scratch
**Environment limitation:** no `ANTHROPIC_API_KEY`. The "model" in every run is `mock_agent.py`, a **history-driven rule-based planner, not an LLM**. It proves the loop, the stop conditions, the tools and the trace. It says nothing about whether a real model plans well, stops by itself, or avoids loops. Mock output is labelled "MOCK PROVIDER" and is not evidence for model-dependent criteria.

### What was built
`desk run "<task>"` (`src/desk/agent.py`, 200 lines, raw SDK, no framework): while the model asks for tools, execute **all** requested calls, append `assistant` + `tool_result` messages, call again. The model decides when to stop (no `tool_choice` forcing).
New tools: `find_orders` (customer / status / min_days_late / limit, read-only, reports `count`, `returned`, `truncated`), `draft_email` (validates one address and a one-line subject, writes `outbox/draft-NNNN.txt` starting `DRAFT - NOT SENT`, returns `sent: false`; no SMTP code exists anywhere, asserted by a test). `get_order` now also returns `contact_email`.
Stop conditions, checked **before** each model call: `max_steps` 15, `max_tokens` 60,000, `max_cost_usd` 0.50, `timeout_s` 120 (injectable clock), and a **repeat detector** (same tool + same arguments, argument order ignored, more than 2 times: the third request is refused and the run stops with `repeated_call`). On any stop Desk prints a partial report **derived from the trace** (what was done, drafts saved, "NOT complete"), never from the model. A provider outage ends the run with status `error`. Exit code 0 only if `finished`, else 2. `--trace-file` writes one JSON row per step.
Agentic RAG here is just the existing `search_policies` tool that the model chooses to call (or not).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| Apex task completes end to end | **PASS (loop + tools) / model planning NOT RUN** | mock: 6 steps, 26 tool calls, 6 drafts; the 6 order ids equal `find_orders(Apex, min_days_late=6)`; stock figures in every draft equal `check_stock`; each draft quotes `[delay-and-compensation.md#2]`. Example checked by hand against the DB: MS-10037 promised 2026-08-09, delivered 2026-08-15 (6 days late) |
| Nothing is sent | PASS | drafts only in `outbox/`; test greps `tools.py` for smtplib/sendmail/requests |
| Policy search happens only when the model wants it | PASS (plumbing) | "Where is MS-10422?" run: `get_order` only, no `search_policies` |
| Each step is visible | PASS | trace per step: tokens (step and cumulative), seconds, each call with args and result size |
| Impossible task stops on a budget with a useful report | PASS | "every SKU in the catalog": stops `max_steps` at 12 and `token_budget` at 9,000 (used 9,026, overshoot is at most one step) and prints what was checked plus "NOT complete" |
| Repeated identical call is caught | PASS | `repeated_call` after the 3rd identical `get_order` |
| Provider outage / timeout end cleanly | PASS | tests: `error` and `timeout` (fake clock) |

Tests: `pytest` -> **199 passed** (24 new).

### Break it
- Apex run, mock planner: input tokens per step grew 1,835 -> 4,551 -> 4,973 -> 6,230 (23,271 total in, ~$0.08) because every earlier tool result is resent each step. 26 calls produced 6 emails, and most of the context is raw `check_stock` and `get_order` output. This is the Challenge 9 problem, observed rather than assumed.
- Teammate wants the same tools in their IDE: the tools exist only inside Desk's Python process (registry + our own message loop), so they cannot be reached from an IDE without re-implementing the tool schemas there. That is the motivation for MCP (Ch8).
- Glue code size: `agent.py` 200 lines + 353 lines of tools/registry (incl. 8 tool definitions) are custom. Every new client (IDE, another agent) needs its own copy of schema plumbing, validation and the call log.
- Integration arithmetic: 5 agents x 10 systems = 50 bespoke connectors, versus 5 + 10 = 15 when both sides speak one protocol. Stated as reasoning, not measured.
- A real-model loop failure (looping, stopping early, hallucinating a stock figure) was **NOT OBSERVED** because no model was available; the guards exist because those failures are expected, not because they were seen.

### Stretch
Todo-list planning tool: **NOT RUN**.

### Findings
- A bug found while testing: the repeat detector stopped correctly but the trace showed the refused call as a plain final answer. Fixed (`Step.refused`, shown as "STOPPED: refused repeated call ...") with a regression test.
- Stop checks run before the call, so a budget can be exceeded by at most one step; the report says so.
- Letting the model produce the "partial report" would be unsafe (it may claim success); Desk builds it from the trace.

### Outstanding API-dependent items (BLOCKED)
Real planning quality, natural stopping, loop behaviour of a real model, email wording and clause choice, todo-tool stretch, and every earlier BLOCKED item.

## Challenge 8 — MCP
**Environment limitation:** no `ANTHROPIC_API_KEY`, so every agent run is the rule-based mock planner (not evidence of model behaviour). Token figures are `chars/4` **estimates**, not provider counts. No IDE assistant or desktop app exists in this sandbox, so the "off-the-shelf client" check was done with the official **MCP Inspector 2.18.0** only.

### What was built
- **`meridian-ops` MCP server** (`src/desk/mcp_server.py`, `desk mcp-serve`): the 7 Desk tools generated from the same Pydantic models as before (full JSON Schema incl. patterns and descriptions advertised), `readOnlyHint`/`destructiveHint` annotations, structured output (`outputSchema` + `structuredContent`), 13 policy documents as resources `policy://<file>.md`, and the prompt `delay-apology(order_id)`. Server `instructions` carry domain guidance.
- **Transports:** stdio, and Streamable HTTP (`--http`, run **stateless**). The installed SDK (`mcp` 2.3.0) negotiates protocol **2026-07-28** (asserted in tests for both transports).
- **Auth on HTTP:** bearer tokens from a file created on first start (mode 600, never overwritten, never printed). `ops:read` for read tools, `ops:write` for `draft_email`. Missing/invalid token -> HTTP 401. The scope is checked again **inside the tool**, so a valid read-scoped token still cannot call a write tool, and an enforcing server fails closed if no token is present.
- **Agent as MCP client** (`src/desk/mcp_client.py`, `desk run --mcp-config mcp_servers.json`): `McpHub` connects to every server in the config (stdio command or HTTP url + headers with `${ENV}` expansion), discovers tools, and plugs into the unchanged agent loop. A dead server is reported and skipped. Name collisions are prefixed `server__tool`. `agent.py` now mentions **no** business tool (a test greps it for all 7 names); any tool result with an `artifact` field is tracked generically.
- **Third-party servers:** official filesystem server (v2.4.2) connected next to `meridian-ops`; memory, everything and sequential-thinking used for the Break-it. Versions are pinned in `mcp_third_party/package.json` plus lockfile (supply-chain hygiene; descriptions from third-party servers are still treated as untrusted text, see Ch14).
- Stretch done: tool annotations, structured output, two server instances behind a round-robin balancer (`scripts/rr_proxy.py`).

### Acceptance criteria
| Criterion | Result | Evidence |
|---|---|---|
| Agent contains zero hard-coded business tools | **PASS** | `test_agent_module_contains_no_business_tools`; the Apex task runs with the tool list coming only from the config file |
| Same server works from my agent and an off-the-shelf client | **PASS (Inspector) / IDE or desktop app NOT RUN** | agent over stdio and HTTP; MCP Inspector `tools/list`, `tools/call`, `resources/list` (13) against both transports |
| Unauthenticated HTTP request rejected | **PASS** | raw POST without token and with a wrong token -> 401 + `WWW-Authenticate`; Inspector without a token cannot connect |
| Read-scoped token cannot call a write tool | **PASS** | reader token: `get_order` ok, `draft_email` -> `isError` "insufficient_scope: needs ops:write"; no draft file was written. Writer token succeeds |
| Apex task still completes through MCP | **PASS (loop + tools) / model planning NOT RUN** | mock planner: 6 steps, 26 calls, 6 drafts via the MCP server |
| Stretch: annotations, structured outputs | PASS | tests |
| Stretch: two instances behind a round-robin LB | PASS | 6 client connections alternated across both backends, all correct |

Tests: `pytest` -> **221 passed** (22 new; ~21 s because they start real subprocesses).

### Break it (measured)
1. **Five servers (meridian-ops, filesystem, memory, everything, sequential-thinking): 56 tools, 45,130 chars ~ 11,282 tokens of tool definitions on every request before the user typed anything.** Per server: ops 7 tools ~1.5k, filesystem 16 ~3.6k, memory 9 ~2.1k, everything 23 ~3.4k, sequential-thinking 1 ~0.6k. The one third-party filesystem server costs 2.4x all of Desk's own tools. A trivial `Where is MS-10422?` went from ~1.8k input tokens (Ch7, in-process) to 5.5k with two servers.
2. **30-step task over five servers (mock endless-lookup scenario):** input per step 12,633 -> 13,058 (step 2) -> 13,848 (10) -> 15,164 (20) -> 16,498 (30); 439,676 input tokens in total, est. $1.34 at the assumed prices. Roughly 11.3k of every step is tool definitions (constant), and the climbing part is raw tool results that are resent. **"Ask at the end what the original instruction was": NOT RUN (needs a real model).** The risk is structural: the instruction sits 30 steps back under ~5k tokens of JSON.
3. **Restart and ask what the customer said yesterday:** nothing to recall by construction. `desk run` keeps its history in a Python list and saves no session; the only artefact on disk is the tool-call log. (Challenge 9 adds memory.)

### Findings / bugs
- `mcp` 2.x renamed `FastMCP` to `MCPServer`, depends on `httpx2`, and has a stateless modern protocol with `server/discover`; the 1.x tutorials do not apply.
- Local `from pathlib import Path` / `import os` inside `cli.main` shadowed the module imports and crashed the new commands (UnboundLocalError). Found by running them, fixed.
- The SDK derives schemas from function signatures and drops Pydantic field descriptions; Desk overrides the advertised schema with the registry's, so the model sees the same documentation as in Ch6/7.
- A tool failure over MCP arrives as `isError` text; the hub parses the structured error back out so the agent keeps seeing `{type, message}`.
- The agent's own token total includes tool definitions, so adding a server silently makes every step more expensive. Nothing in Ch8 limits that (Ch9: load tools on demand).

### Not done / limits
Real OAuth (authorization server, dynamic client registration) is not implemented: tokens are static and `validate_token_resource` is off (they carry no audience). IDE assistant / desktop app test NOT RUN. Real-model behaviour with MCP tools NOT RUN. Windows/containers not tried.

### Outstanding API-dependent items (BLOCKED)
Everything that needs a model: tool selection among 56 tools, the "what was the original instruction" check, plus all earlier BLOCKED items.
