# ACTIVITY LOG
Chronological, factual record. Branches, PRs, merge SHAs and tags are added only after being verified on GitHub.

| Date | Event |
|---|---|
| 2026-12-04 | Repo `adithya2004b/4-week-challenge` found empty (no branches/tags). `GH_TOKEN` was invalid and GitHub access was not enabled; push access was granted via the session's add-repo tool. |
| 2026-12-04 | Bootstrap commit `fccdd94` (README + .gitignore) pushed directly to `main`: unavoidable, a PR cannot target a branch that does not exist. Every later change goes through a PR. |
| 2026-12-04 | Foundation + datasets built on `chore/foundation-datasets`. |
| 2026-12-04 | Foundation merged: PR #1 https://github.com/adithya2004b/4-week-challenge/pull/1, merge commit `b3a03c1` (verified on `main`). |
| 2026-12-05 | Branch `challenge/ch01-one-call` created from `main@b3a03c1`; implemented `desk ask`, retry/backoff, mock provider, 14 tests passing. No API key in sandbox: real-model criteria recorded as BLOCKED/NOT RUN in NOTES.md. |
| 2026-12-05 | **Challenge 1 merged**: PR #2 https://github.com/adithya2004b/4-week-challenge/pull/2, branch `challenge/ch01-one-call`, merge commit `3fa2607826a21b4d0e5edc65c74e2c82533d252d` (verified `merged: true` on GitHub). `main` re-tested after merge: 14 passed. |
| 2026-12-05 | **Tag blocker (ch01) — UNRESOLVED.** Local annotated tag `ch01` (object `fad404b`, target `3fa2607`, message "Challenge 1: One call") exists, but is NOT on GitHub. `git push origin ch01` → `HTTP 403 ... unexpected disconnect` (tried with and without `push.negotiate`). Fallback requested by the user, `POST /repos/.../git/tags` via `gh api`, → `HTTP 403: Write access to this GitHub API path is not permitted through this proxy`. No other route attempted (a lightweight tag would not be annotated). `ls-remote --tags` and `GET git/ref/tags/ch01` (404) confirm no remote tag. |
| 2026-12-05 | Challenge 2 deliberately NOT started: workflow requires the previous challenge to be merged **and tagged** first. Waiting on a way to publish `ch01`. |
| 2026-12-05 | User decision: continue challenges without tags (tag pushes remain blocked by the proxy). Annotated tags are created locally only and are NOT on GitHub; GitHub tag state stays "missing" for ch01 onward until the user publishes them. |
| 2026-12-05 | Branch `challenge/ch02-conversation` from `main@5ba75c5`. Added `desk chat`, streaming, /reset /save /load, sliding window (+ `--pin-first`), 21 new tests; fixed a Ch1 `--temperature` defect (see NOTES). 36 tests pass. PR: #4 https://github.com/adithya2004b/4-week-challenge/pull/4 (merge SHA recorded on the next branch). |
| 2026-12-05 | **Challenge 2 merged**: PR #4 https://github.com/adithya2004b/4-week-challenge/pull/4, merge commit `d44fe617713503d22753832e3c0cf72ceaff5b13` (verified `merged: true`); 36 tests passed on merged `main`. Local annotated tag `ch02` created at that commit; NOT on GitHub (tag pushes blocked). |
| 2026-12-05 | Branch `challenge/ch03-structured-outputs` from `main@d44fe61`. Added OrderRequest schema, structured-output call + repair loop (max 2), needs_review pile, `desk extract`, `desk eval-extract`, 15 labels (labelled by Claude), mock extractor. Refactored retry into `create_with_retry`. 70 tests pass. Real-model results BLOCKED. PR number recorded on next branch. |
