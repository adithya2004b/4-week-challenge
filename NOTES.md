# NOTES — Break it results and observations
Only real, observed results are recorded here. Each challenge adds a section.

## Foundation: seed data
- Generated with `scripts/generate_data.py` (seed 20260604); regeneration twice gave an identical content hash.
- `scripts/validate_data.py`: 19/19 checks passed (201 products, 500 orders, exactly 10 planted mismatches, 13 policies, 30 emails).
- Contradictory pair: `returns.md` (2025-01-01, opened items 14 days / 10% restocking) vs `returns-update-2026.md` (2026-06-01, 7 days / 20%).
- Planted mismatches are listed in `data/PLANTED_MISMATCHES.json` (answer key for Challenge 12).
- Reference "today" in the data is 2026-12-04, fixed so generation is reproducible.
