"""LangGraph agent state definition."""

from typing import Any, Literal, TypedDict


class AgentState(TypedDict):
    """Shared state across all nodes in the agent graph."""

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
