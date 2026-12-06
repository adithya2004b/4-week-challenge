# ARCHITECTURE
Updated every challenge. Current state: seed data + Challenge 1 single-call CLI + Challenge 2 chat + Challenge 3 structured extraction + Challenge 4 naive RAG.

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

## Challenge 2: conversation
```mermaid
flowchart TD
  U[desk chat] --> L[chat.run_chat loop]
  L -->|/reset /save /load| S[(.desk/sessions/NAME.json)]
  L -->|user msg appended| H[message list]
  H --> W[trim_window: drop oldest user+assistant pairs, optional pin first]
  W -->|system + ALL remaining messages| T[TurnStream: retry before 1st token]
  T -->|stream| API[(Model API / Mock)]
  T -->|text chunks| O[terminal]
  T -->|usage| M[per-turn + running totals]
  T -->|assistant text| H
```

## Challenge 3: structured outputs
```mermaid
flowchart TD
  E[emails/*.txt] --> X[extract_email]
  X -->|system rules + email, output_config json_schema| API[(Model / mock extractor)]
  API --> V{parse JSON + Pydantic OrderRequest}
  V -->|valid| R[results.jsonl status=valid]
  V -->|invalid, repairs < 2| F[append raw output + validation errors] --> X
  V -->|invalid after 2 repairs| N[needs_review.jsonl]
  R --> A[desk eval-extract vs 15 labels: field accuracy]
  R --> K[SKU check vs catalog.csv]
```

## Challenge 4: naive RAG
```mermaid
flowchart LR
  P[data/policies/*.md] -->|desk ingest: fixed 500-token chunks, 50 overlap| C[chunks doc#n]
  C -->|Embedder: hash-lexical, swappable| V[(FAISS IndexFlatIP + chunks.jsonl + manifest sha256)]
  Q[question] -->|same embedder| S[top-4 search]
  V --> S -->|labelled context| M[model: answer ONLY from context, cite doc#n, else 'Not in the documents.']
  M --> K{citations among retrieved chunks?}
  K -->|no| W[warning shown]
  K -->|yes| A[answer + footer]
```

## Challenge 5: advanced RAG
```mermaid
flowchart TD
  Q[question + chat history] --> RW[query rewrite -> standalone query]
  RW --> D[dense top 20 - FAISS, hashing embedder]
  RW --> B[BM25 top 20]
  D --> F[Reciprocal Rank Fusion k=60 -> top 20]
  B --> F
  F --> RR[rerank 20 -> 5 - lexical stand-in for a cross-encoder]
  RR --> DT[effective-date handling: --as-of filter, newer doc first]
  DT --> A[answer with citations; NOTE says which document governs]
  I[desk ingest: structure-aware chunks with context header, tables whole, catalog rows] --> D
  I --> B
  G[golden.jsonl 40 Qs] --> E[desk eval-rag: recall@5, MRR, ablation table]
```

## Challenge 6: tool calling (one round)
```mermaid
sequenceDiagram
  participant U as desk ask --tools
  participant M as Model
  participant R as ToolRegistry
  participant D as orders.db (read-only) / catalog.csv / Ch5 retriever
  U->>M: question + tool schemas
  M-->>U: tool_use x N (maybe parallel)
  loop every requested call
    U->>R: execute(name, args)
    R->>R: validate args (Pydantic), log
    R->>D: read
    R-->>U: ok data or structured error
  end
  U->>M: tool_result x N (same order, is_error on failures), tool_choice=none
  M-->>U: final answer
  Note over U,M: exactly one round: dependent multi-step tasks cannot complete
```

## Challenge 7: agent loop
```mermaid
flowchart TD
  T[desk run task] --> L{limits ok?\nsteps / tokens / cost / time}
  L -- no --> R[partial report built from the trace]
  L -- yes --> M[model call with tools]
  M -- end_turn --> F[final answer]
  M -- tool_use xN --> RP{same call > 2 times?}
  RP -- yes --> R
  RP -- no --> X[ToolRegistry.execute each call]
  X --> H[append assistant + tool_result to history]
  H --> L
  X --> O[(outbox/draft-NNNN.txt\nnever sent)]
  X --> DB[(orders.db read-only)]
```

## Challenge 8: MCP
```mermaid
flowchart LR
  subgraph Clients
    A[desk run: agent loop] --> H[McpHub client]
    I[MCP Inspector]
    X[IDE / desktop app - not tested here]
  end
  H -- stdio --> S[meridian-ops server]
  H -- stdio --> FS[filesystem server - third party]
  H -- Streamable HTTP + bearer --> LB[round-robin LB]
  I -- stdio or HTTP --> S
  LB --> S1[meridian-ops #1] & S2[meridian-ops #2]
  S --> T[ToolRegistry: orders.db ro, catalog, Ch5 retriever, outbox]
  S1 --> T
  S2 --> T
  subgraph HTTP edge
    AU{token valid?} -- no --> R401[401]
    AU -- yes --> SC{scope ops:read / ops:write per tool}
  end
```
Config file `mcp_servers.json` is the only place the agent learns which tools exist.
