# Main Service

FastAPI backend + LangGraph agents + Streamlit UI. Runs continuously.

## Overview

The main service provides:
- **FastAPI backend** — single source of truth, serves the API
- **LangGraph agents** — retrieval QA, tool use, router, memory management
- **Streamlit UI** — thin HTTP client (never imports backend modules directly)

## Setup

```bash
cp .env.example .env
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Usage

### Start the FastAPI backend

```bash
uvicorn src.api.main:app --reload --port 8000
```

### Start the Streamlit UI (separate terminal)

```bash
streamlit run src.ui.streamlit_app.py
```

## Architecture

```
Query
  │
  ▼
Router (LangGraph conditional edges)
  │
  ├── retrieval_qa ──▶ ColBERT MaxSim → Neo4j graph traversal → LLM
  ├── tool_use ──────▶ Read tools (immediate) / Write tools (interrupt_before)
  ├── small_talk ────▶ Direct LLM response
  ├── out_of_scope ──▶ Rejection
  └── needs_clarification → Clarification prompt
```

### Hybrid Retrieval

1. **ColBERT MaxSim** — multi-vector ranking over parsed documents
2. **Neo4j graph traversal** — structured context with `is_latest` filtering
3. **Community summaries** — hierarchical tree pruning (GDS Leiden)
4. **Memory** — short-term (SQLite) + long-term (Neo4j `:Memory` nodes)

### ColBERT MaxSim Algorithm

```
1. L2 normalize query and document token embeddings
2. Dot product → similarity matrix
3. Max over document token axis
4. SUM over query tokens  (never mean)
```

## Project Structure

```
main-service/
├── pyproject.toml
├── README.md
├── .env.example
├── data/
│   └── colbert_cache/       # Cached document embeddings
├── src/
│   ├── core/
│   │   ├── config.py        # Pydantic settings
│   │   └── state.py         # AgentState TypedDict
│   ├── graph/
│   │   ├── neo4j_driver.py  # Neo4j connection
│   │   └── schema.py        # Cypher schema & constraints
│   ├── retrieval/
│   │   ├── colbert_encoder.py    # ColBERT encode (local/API)
│   │   ├── colbert_retrieval.py  # MaxSim search
│   │   └── graph_retrieval.py    # Neo4j context retrieval
│   ├── memory/
│   │   ├── short_term.py    # SQLite checkpointer
│   │   └── long_term.py     # Neo4j memory nodes
│   ├── tools/
│   │   ├── read_tools.py    # Web search, list events
│   │   └── write_tools.py   # Send email, create event
│   ├── agents/
│   │   ├── router.py        # LangGraph router
│   │   ├── retrieval_qa.py  # Retrieval agent
│   │   ├── tool_agent.py    # Tool-use agent
│   │   └── memory_manager.py
│   ├── guardrails/
│   │   ├── config.yml       # NeMo Guardrails Colang config
│   │   └── rails.py         # Guardrails integration
│   ├── api/
│   │   ├── main.py          # FastAPI app
│   │   ├── chat.py          # Chat endpoint
│   │   ├── documents.py     # Document endpoints
│   │   └── ingestion.py     # Ingestion watcher
│   └── ui/
│       └── streamlit_app.py # Streamlit UI (HTTP only)
└── tests/
    ├── test_naming.py
    ├── test_colbert_retrieval.py
    ├── test_graph_retrieval.py
    └── test_tool_agent.py
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/chat` | Send a chat message |
| GET | `/chat/{session_id}/history` | Get chat history |
| POST | `/documents/ingest` | Trigger document ingestion |
| GET | `/documents` | List indexed documents |
| POST | `/confirm` | Confirm a pending write tool |

Full API docs at http://localhost:8000/docs when running.
