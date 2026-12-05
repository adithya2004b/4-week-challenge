# ARCHITECTURE
Updated every challenge. Current state: seed data only.

```mermaid
flowchart LR
  gen[scripts/generate_data.py<br/>seed 20260604] --> cat[(catalog.csv)]
  gen --> db[(orders.db)]
  gen --> pol[policies/*.md]
  gen --> em[emails/*.txt]
  gen --> key[PLANTED_MISMATCHES.json]
  val[scripts/validate_data.py] -. checks .-> cat & db & pol & em & key
```
