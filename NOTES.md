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
