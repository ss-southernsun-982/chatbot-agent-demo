# Architecture

## System Overview

Two independent services connected exclusively through a shared filesystem directory.

```
┌──────────────────────────┐     PARSED_OUTPUT_DIR     ┌──────────────────────────┐
│  preprocessing-service    │ ────────────────────────▶ │       main-service        │
│                           │   {YYYYMMDD}_{stem}_{h4}  │                           │
│  • Docling parsing        │        .md files          │  • FastAPI                │
│  • Unlimited-OCR          │                           │  • LangGraph agents       │
│  • Idempotent manifest    │                           │  • ColBERT retrieval      │
│  • Atomic writes          │                           │  • Neo4j graph            │
│  • On-demand, GPU bursts  │                           │  • Streamlit UI           │
└──────────────────────────┘                           └──────────────────────────┘
                                                                   │
                                                        ┌─────────┴──────────┐
                                                        │  Infrastructure     │
                                                        │  (docker-compose)   │
                                                        │                     │
                                                        │  Neo4j 5 Community  │
                                                        │  Langfuse v3        │
                                                        │  PostgreSQL 16      │
                                                        │  ClickHouse         │
                                                        │  Redis 7            │
                                                        │  MinIO              │
                                                        └────────────────────┘
```

## Runtime Model

### Preprocessing Service
- **Start/stop independently** — GPU-heavy, bursty workload
- **Entry point**: `python -m src.run_pipeline`
- **OCR server**: Unlimited-OCR running as sglang/vLLM (separate process)

### Main Service
- **Always running** — serves user queries
- **Backend**: `uvicorn src.api.main:app --reload --port 8000`
- **UI**: `streamlit run src.ui.streamlit_app.py` (HTTP client only)

### No Direct Communication
The services share zero imports, zero network calls. The only bridge is `PARSED_OUTPUT_DIR` — a directory of Markdown files following the naming convention `{YYYYMMDD}_{stem}_{sha1[:4]}.md`.

## Document Lifecycle

```
1. Raw document placed in preprocessing-service/data/raw_documents/
          │
          ▼
2. run_pipeline.py detects new file (checks .processed_manifest.json)
          │
          ▼
3. Docling parses (auto-decides if OCR needed)
          │
          ▼
4. Unlimited-OCR processes pages requiring OCR
          │
          ▼
5. Output written as .md.tmp, then atomically renamed
   → {YYYYMMDD}_{stem}_{sha1[:4]}.md
          │
          ▼
6. main-service ingestion_watcher detects new file
          │
          ▼
7. ColBERT indexing → cache/{doc_id}.npy
          │
          ▼
8. Neo4j ingestion with is_latest=true
   (old version → is_latest=false)
```

## Retrieval Pipeline

```
User Query
     │
     ▼
┌─────────────┐
│   Router     │  LangGraph conditional edges
│              │  Routes: retrieval_qa | tool_use | small_talk | out_of_scope | needs_clarification
└──────┬──────┘
       │ (retrieval_qa)
       ▼
┌─────────────────┐
│ ColBERT MaxSim  │  Multi-vector ranking
│                 │  1. L2 normalize
│                 │  2. Dot product
│                 │  3. Max over doc tokens
│                 │  4. SUM over query tokens
└────────┬────────┘
         │ top-K doc IDs
         ▼
┌──────────────────┐
│ Neo4j Traversal  │  WHERE d.is_latest = true
│                  │  + community summaries
│                  │  + long-term memory
└────────┬─────────┘
         │ merged context
         ▼
┌─────────────┐
│     LLM     │  Ollama or DeepSeek
│             │  (configurable via LLM_PROVIDER)
└─────────────┘
```

## ColBERT Caching

Document embeddings are cached per document:

```
data/colbert_cache/{YYYYMMDD}_{stem}_{hash4}.npy
```

If cache is missing:
1. Warn in logs
2. Fall back to Neo4j vector search
3. Never crash

## Memory Architecture

| Type | Store | Purpose |
|------|-------|---------|
| Short-term | SQLite (SqliteSaver) | LangGraph checkpointing, session state |
| Long-term | Neo4j `:Memory` nodes | Summaries, persistent context |

Memory embeddings use the `memory_embedding_index` in Neo4j.

## Guardrails

NeMo Guardrails with Colang 2.x enforces:
- **PII blocking** — redacts personal information
- **Out-of-scope filtering** — blocks queries outside the agent's domain

## Observability

- **Langfuse v3** — LLM tracing, cost tracking
- **Structured JSON logging** — all components log structured JSON
- **Trace correlation** — `trace_id` links Langfuse traces to application logs

## Dual Embedding Strategy

| Model | Dimension | Storage | Purpose |
|-------|-----------|---------|---------|
| jina-colbert-v2 | Multi-vector | Filesystem cache (.npy) | Primary retrieval (MaxSim) |
| jina-embeddings-v3 | 1024 | Neo4j native | Graph embedding, community summaries, memory |

## GDS Enterprise Notice

> **⚠️ GDS Enterprise license required for production.**
>
> The hierarchical tree pruning (Leiden community detection) uses Neo4j Graph Data Science. The Community edition includes basic algorithms, but production workloads with large graphs require an Enterprise license for:
> - Leiden algorithm
> - Advanced graph projections
> - Memory-optimized operations
