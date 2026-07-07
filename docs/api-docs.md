# API Documentation

Base URL: `http://localhost:8000`

Interactive docs available at: `http://localhost:8000/docs` (Swagger UI)

## Endpoints

### POST /chat

Send a chat message to the agent.

**Request:**
```json
{
  "session_id": "user-123",
  "message": "What are the latest Q3 revenue figures?"
}
```

**Response:**
```json
{
  "session_id": "user-123",
  "answer": "Based on the latest parsed documents...",
  "sources": [
    {
      "doc_id": "20260707_financial_report_a3f2",
      "score": 0.85,
      "excerpt": "..."
    }
  ],
  "route": "retrieval_qa",
  "trace_id": "abc-123"
}
```

**Errors:**
- `422` — Validation error
- `500` — Internal server error

---

### GET /chat/{session_id}/history

Get chat history for a session.

**Response:**
```json
{
  "session_id": "user-123",
  "history": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

---

### POST /documents/ingest

Trigger document ingestion from the parsed output directory.

**Response:**
```json
{
  "status": "accepted",
  "message": "Ingestion started",
  "files_queued": 5
}
```

---

### GET /documents

List indexed documents.

**Query Parameters:**
- `limit` (int, default 50) — Max results
- `offset` (int, default 0) — Pagination offset

**Response:**
```json
{
  "documents": [
    {
      "doc_id": "20260707_financial_report_a3f2",
      "filename": "financial_report.pdf",
      "ingested_at": "2026-07-07T10:30:00Z",
      "is_latest": true
    }
  ],
  "total": 42
}
```

---

### POST /confirm

Confirm a pending write tool execution (after `interrupt_before`).

**Request:**
```json
{
  "thread_id": "session-abc",
  "tool_name": "send_email",
  "tool_args": {
    "to": "user@example.com",
    "subject": "Report",
    "body": "..."
  },
  "confirmed": true
}
```

**Response:**
```json
{
  "status": "executed",
  "result": "Email sent successfully"
}
```

---

## Data Models

### AgentState

Core state object flowing through the LangGraph pipeline:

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

### PendingConfirmation

Returned when a write tool requires user confirmation:

```python
class PendingConfirmation(BaseModel):
    tool_name: str
    tool_args: dict[str, Any]
    message: str
    thread_id: str
```

## Error Responses

All errors follow:

```json
{
  "detail": "Human-readable error message"
}
```

## Authentication

Currently no authentication. Add API key middleware for production deployment.
