# AI Agent Project

Production-ready internal AI Agent system — monorepo with two independent services.

## Architecture

```
┌─────────────────────────┐         filesystem          ┌─────────────────────────┐
│  preprocessing-service   │ ──────────────────────────▶ │      main-service        │
│                          │   PARSED_OUTPUT_DIR         │                          │
│  Docling + Unlimited-OCR│                             │  FastAPI + LangGraph     │
│  (GPU bursts, on-demand)│                             │  + Streamlit (always on) │
└─────────────────────────┘                             └──────────────────────────┘
                                                                    │
                                                         ┌─────────┴─────────┐
                                                         │   Infrastructure   │
                                                         │  (docker-compose)  │
                                                         │                    │
                                                         │  Neo4j             │
                                                         │  Langfuse v3       │
                                                         │  PostgreSQL        │
                                                         │  ClickHouse        │
                                                         │  Redis             │
                                                         │  MinIO             │
                                                         └───────────────────┘
```

The two services **never call each other directly**. They hand off exclusively through the filesystem (`PARSED_OUTPUT_DIR`).

## Quick Start

### 1. Infrastructure

```bash
cp .env.example .env        # edit passwords
docker compose up -d
```

### 2. Preprocessing Service

```bash
cd preprocessing-service
cp .env.example .env
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
python -m src.run_pipeline
```

### 3. Main Service

```bash
cd main-service
cp .env.example .env
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
uvicorn src.api.main:app --reload --port 8000
```

In a separate terminal:

```bash
cd main-service
source .venv/bin/activate
streamlit run src.ui.streamlit_app.py
```

## Documentation

- [Architecture](docs/architecture.md)
- [API Docs](docs/api-docs.md) (also at http://localhost:8000/docs when running)
- [Preprocessing Service](preprocessing-service/README.md)
- [Main Service](main-service/README.md)

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Document parsing | Docling + Unlimited-OCR |
| Primary retrieval | ColBERT v2 (multi-vector, MaxSim) |
| Graph embedding | jina-embeddings-v3 (1024-dim) |
| Graph store | Neo4j 5 + GDS |
| LLM | Ollama / DeepSeek (configurable) |
| Agent framework | LangGraph |
| Guardrails | NeMo Guardrails (Colang 2.x) |
| Observability | Langfuse v3 |
| API | FastAPI |
| UI | Streamlit |

## Constraints

- Python 3.12 only
- Ruff-clean codebase
- Type hints everywhere
- `streamlit_app.py` communicates **only** via FastAPI HTTP calls
- Services never import each other
- Filename convention (`{YYYYMMDD}_{stem}_{sha1[:4]}.md`) is the single source of truth
- ColBERT MaxSim: normalize → dot → max → **SUM** (never mean)
- Write tools require `interrupt_before` confirmation

## License

Internal use only.
