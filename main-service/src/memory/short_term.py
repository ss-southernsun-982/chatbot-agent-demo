"""Short-term memory via LangGraph in-memory checkpointer."""

from langgraph.checkpoint.memory import MemorySaver


def get_checkpointer() -> MemorySaver:
    """Return an in-memory checkpointer for short-term conversation memory.

    Note: For production, replace with a persistent backend (e.g., PostgreSQL).
    """
    return MemorySaver()
