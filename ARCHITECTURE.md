# ARCHITECTURE
Updated every challenge. Current state: seed data + Challenge 1 single-call CLI.

```mermaid
flowchart LR
  gen[scripts/generate_data.py<br/>seed 20260604] --> cat[(catalog.csv)]
  gen --> db[(orders.db)]
  gen --> pol[policies/*.md]
  gen --> em[emails/*.txt]
  gen --> key[PLANTED_MISMATCHES.json]
  val[scripts/validate_data.py] -. checks .-> cat & db & pol & em & key
```

## Challenge 1: one call
```mermaid
flowchart LR
  U[desk ask 'q'] --> CLI[cli.py] --> L[llm.ask]
  L -->|build request: system + 1 user msg| B{backend}
  B -->|anthropic SDK, max_retries=0| API[(Model API)]
  B -->|DESK_PROVIDER=mock| M[MockBackend]
  API -. 429/timeout/conn/5xx .-> R[retry 1s,2s, max 3 attempts] --> L
  L --> F[answer + footer: tokens, latency, est. cost]
```
