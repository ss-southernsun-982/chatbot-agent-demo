# Role: Senior AI Architect & Full-Stack Python Engineer

You are tasked with building a production-ready internal AI Agent system as a monorepo with two independent services:

- `preprocessing-service/` — Docling + Unlimited-OCR document parsing pipeline, run on demand.
- `main-service/` — FastAPI backend + LangGraph agents (retrieval, tools, memory) + Streamlit UI, always running.

Write clean, strictly typed, linted Python code, Docker configs for infrastructure only, and complete READMEs for both services.

---

# ARCHITECTURE BLUEPRINT (STRICTLY FOLLOW)

## 0. Runtime Model

The two services **never call each other directly**.

They hand off exclusively through the filesystem (`PARSED_OUTPUT_DIR`, same physical path in both `.env` files).

This is intentional:

- preprocessing is GPU-heavy only in bursts and should be startable/stoppable independently
- the main service is always on

Each service has:

- its own `.venv`
- its own `pyproject.toml`

Do **not** merge dependencies.

Both target:

```text
Python 3.12
requires-python = ">=3.12,<3.13"
```

Docker is used **ONLY** for infrastructure the main service depends on:

- Neo4j
- Langfuse (+ dependencies)

Neither service's application code is containerized.

### main-service

Runs as two local processes:

```bash
uvicorn src.api.main:app --reload --port 8000
```

(FastAPI backend — single source of truth)

```bash
streamlit run src.ui.streamlit_app.py
```

(Streamlit is only an HTTP client.)

It must **NOT** import:

- agent modules
- retrieval modules
- business logic

### preprocessing-service

Runs as:

```bash
python -m src.run_pipeline
```

plus a separately started Unlimited-OCR inference server (sglang/vLLM), which may be shut down independently.

### Root docker-compose.yml

Must bring up:

- neo4j
- langfuse-web
- langfuse-worker
- postgres
- clickhouse
- redis
- minio

---

# 1. preprocessing-service — Document Parsing Pipeline

## 1a. Tech Choice & Plugin Interface

Docling handles:

- PDF
- DOCX
- PPTX

Docling decides automatically whether OCR is needed.

Do **NOT** hand-roll page triage.

Baidu Unlimited-OCR is plugged in as Docling's OCR backend.

Integration point:

Write a custom Docling OCR adapter.

Subclass:

- `OcrOptions`
- `OCRModel`

(or equivalent depending on Docling version)

The model class must:

- accept page images
- POST them to `UNLIMITED_OCR_SERVER_URL`
- return Docling `TextCell` objects

Follow the shape of community plugins like:

- `docling-glm-ocr`

### Idempotency

`run_pipeline.py` tracks processed files in:

```text
.processed_manifest.json
```

Key:

```
SHA-256(content)
```

NOT filename.

If content changes:

- reparse

Otherwise:

- skip

### Atomic Writes

Write:

```
*.md.tmp
```

first, then:

```python
os.rename(...)
```

Never expose half-written markdown.

### License Check

Verify production compatibility for:

- Unlimited-OCR (MIT)
- jina-colbert-v2
- jina-embeddings-v3

---

## 1b. Project Structure

```text
preprocessing-service/
├── pyproject.toml
├── README.md
├── .env.example
├── data/
│   ├── raw_documents/
│   └── parsed_output/
└── src/
    ├── config.py
    ├── ocr_plugin/
    │   └── unlimited_ocr_options.py
    ├── docling_pipeline.py
    ├── naming.py
    └── run_pipeline.py
```

---

## 1c. Output Filename Convention (CRITICAL)

Every parsed file:

```
{YYYYMMDD}_{stem}_{sha1[:4]}.md
```

Hash prevents collisions.

Split on the **first underscore** to extract the date.

```python
def format_output_filename(
    original_filename: str,
    processed_at: date,
    content_hash: str,
) -> str:
    """Return '{YYYYMMDD}_{stem}_{hash4}.md'."""


def parse_output_filename(
    filename: str,
) -> tuple[date, str, str]:
    """
    Inverse operation.

    Returns:
        (processed_date, stem, hash4)

    Raises:
        ValueError
    """
```

Reprocessing creates a **new file**.

Old outputs are never deleted.

---

# 2. main-service — Tech Stack

Language:

- Python 3.12

Lint:

- Ruff (strict)
- target-version = py312

Frameworks:

- LangChain
- LangGraph
- FastAPI
- Streamlit

Database:

- Neo4j

Stores:

- graph
- document vector index
- memory vector index

LLM:

- Ollama
- DeepSeek (via langchain-openai)

Switch:

```
LLM_PROVIDER
```

## Dual Embedding Strategy

### Primary Retrieval

```
jina-colbert-v2
```

Multi-vector

Never stored in Neo4j.

### Graph Embedding

```
jina-embeddings-v3
```

Dimension:

```
1024
```

Stored natively inside Neo4j.

### Guardrails

NeMo Guardrails

Colang 2.x

Must:

- block PII
- enforce out_of_scope

### Observability

Langfuse v3

Structured JSON logging

Correlate with:

```
trace_id
```

---

## 2a. ColBERT Backend

```
COLBERT_BACKEND=local|api
```

### local

PyLate

Requirements:

- einops

Skip flash_attn gracefully on CPU.

### api

POST

```
https://api.jina.ai/v1/multi-vector
```

Mask padding tokens before MaxSim.

Both implementations expose:

```python
encode_query()

encode_documents()
```

---

# 3. Strict Constraints (DO NOT VIOLATE)

- Ruff clean
- Type hints everywhere

## Hybrid Retrieval

ColBERT returns ranked top-K document IDs using MaxSim.

MaxSim:

1. L2 normalize
2. dot product
3. max over document token axis
4. SUM over query tokens

Never mean.

### Memory Performance

Do **NOT** build one massive similarity matrix.

Instead:

- iterate per document
- compute MaxSim
- maintain running top-K

Cache:

```
data/colbert_cache/{doc_id}.npy
```

where

```
doc_id = {YYYYMMDD}_{stem}_{hash4}
```

If cache missing:

- warn
- fall back to Neo4j vector search
- never crash

Single-vector index is used for:

- fallback retrieval
- community summaries
- long-term memory

Retrieval flow:

```
Query
    ↓
ColBERT MaxSim
    ↓
Neo4j graph traversal (is_latest)
    ↓
Merged context
    ↓
LLM
```

Forbidden:

- Text-to-Cypher
- Chroma
- Pinecone

Write tools require confirmation.

```
interrupt_before
```

Freshness:

```
WHERE d.is_latest = true
```

Filename convention is the source of truth.

No cross-service imports.

`streamlit_app.py` must **NOT** import backend modules.

---

# 4. Core Mechanisms

## A. Hybrid Retrieval

### `src/retrieval/colbert_retrieval.py`

```python
class ColbertRetriever:

    def __init__(
        self,
        cache_dir: Path,
        encoder: ColbertEncoder,
    ) -> None:
        ...

    def index_document(
        self,
        doc_id: str,
        text: str,
    ) -> None:
        ...

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, float]]:
        """
        Iterate per document.

        Returns:
            [{"doc_id": "...", "score": 0.85}]
        """
```

### `graph_retrieval.py`

```python
class GraphContextRetriever:

    def __init__(
        self,
        neo4j_driver: Driver,
    ) -> None:
        ...

    def retrieve_context(
        self,
        doc_ids: list[str],
    ) -> str:
        """
        Format:

        [Thời gian cập nhật: {ingested_at}]
        Nội dung: {text}
        """
```

---

## B. Hierarchical Tree Pruning

During ingestion:

- GDS Leiden
- LLM summarization
- dense embedding

During query:

If

```
similarity < COMMUNITY_SIMILARITY_THRESHOLD
```

stop traversal.

Add README note:

> GDS Enterprise license required for production.

---

## C. Router & Multi-Agent

Router:

```
src/agents/router.py
```

Uses:

```
add_conditional_edges
```

Routes:

- retrieval_qa
- tool_use
- small_talk
- out_of_scope
- needs_clarification

Top-level graph:

```
router
→ agents
→ memory_manager
→ response
```

Map:

```
session_id == thread_id
```

---

## D. Tools

Do **NOT** use one ToolNode.

Split into:

Read-only:

- web_search
- list_events

Write:

- send_email
- create_event

Compile:

```python
interrupt_before=["write_tool_node"]
```

Read tools execute immediately.

Interrupt returns:

```python
class PendingConfirmation(BaseModel):
    tool_name: str
    tool_args: dict[str, Any]
    message: str
    thread_id: str
```

---

## E. Memory

Short-term:

```
SqliteSaver
```

Long-term:

```
Neo4j
```

Summaries stored as:

```
:Memory
```

Embedding index:

```
memory_embedding_index
```

---

## F. Ingestion Watcher

```
asyncio.create_task()
```

or worker queue.

Skip files whose

```
mtime < 5 seconds
```

Versioning:

If newer version exists:

- old → `is_latest=false`
- new → `is_latest=true`

Structured JSON logging required.

---

# 5. Project Structure

```text
ai-agent-project/
├── docker-compose.yml
├── preprocessing-service/
│   ├── pyproject.toml
│   ├── README.md
│   ├── .env.example
│   ├── data/
│   └── src/
│       ├── config.py
│       ├── ocr_plugin/
│       │   └── unlimited_ocr_options.py
│       ├── docling_pipeline.py
│       ├── naming.py
│       └── run_pipeline.py
└── main-service/
    ├── pyproject.toml
    ├── README.md
    ├── .env.example
    ├── data/
    │   └── colbert_cache/
    ├── src/
    │   ├── core/
    │   ├── graph/
    │   ├── retrieval/
    │   ├── memory/
    │   ├── tools/
    │   ├── agents/
    │   ├── guardrails/
    │   ├── api/
    │   └── ui/
    │       └── streamlit_app.py
    └── tests/
```

---

# 6. `main-service/src/core/state.py`

```python
class AgentState(TypedDict):
    session_id: str
    query: str
    chat_history: list[dict[str, str]]
    long_term_memory_context: str
    route: Literal[
        "retrieval_qa",
        "tool_use",
        "small_talk",
        "out_of_scope",
        "needs_clarification",
    ]
    colbert_doc_ids: list[str]
    colbert_scores: dict[str, float]
    graph_context: str
    community_context: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    pending_confirmation: dict[str, Any] | None
    final_context: str
    answer: str
```

---

# EXECUTION TASKS

## Task 1 — DevOps

Generate:

- docker-compose.yml
- both pyproject.toml
- top-level README.md
- service READMEs
- docs/architecture.md
- docs/api-docs.md
- .gitignore

---

## Task 2 — Preprocessing

Implement:

- naming.py
- unlimited_ocr_options.py
- docling_pipeline.py
- run_pipeline.py

---

## Task 3 — Main Service

Implement:

- config.py
- schema.py
- ingestion.py
- ingestion_watcher.py
- tool_agent.py
- chat.py
- documents.py
- streamlit_app.py

---

## Task 4 — Observability

Implement:

- Langfuse tracing
- NeMo Guardrails
- JSON logging

---

## Task 5 — Testing

Write pytest tests for:

- `test_naming.py`
- `test_colbert_retrieval.py`
- `test_graph_retrieval.py`
- `test_tool_agent.py`

---

# FINAL INSTRUCTIONS

- Complete executable code.
- No `pass` or placeholder implementations.
- `ruff check .`
- `ruff format .`
- Validate Neo4j vector dimensions at startup.
- Fall back to Neo4j if ColBERT cache is unavailable.
- MaxSim = normalize → dot → max → **SUM**.
- Write tools always require confirmation.
- Streamlit communicates **only** via FastAPI.
- Services never call each other.
- Filename convention is the single source of truth for freshness.
