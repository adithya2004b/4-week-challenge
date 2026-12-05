# AGENTS.md — project instructions for coding agents
- Python, `src/desk`. Run `pytest` before every commit. Ch 1-7: raw provider SDK only, no agent frameworks.
- Never send real emails, issue real refunds or deploy; drafts go to `outbox/`, refunds are mocks.
- Never commit secrets (`.env` is git-ignored). Never fabricate results; record only what was run.
- One challenge per branch `challenge/chNN-name`, one PR to `main`, annotated tag `chNN` after merge. No force-push.
- Data is generated: edit `scripts/generate_data.py`, not `data/` by hand.
