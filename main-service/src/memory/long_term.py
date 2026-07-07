"""Long-term memory stored in Neo4j with vector embeddings."""

import uuid
from datetime import UTC, datetime
from typing import Any

from neo4j import Driver

from src.core.logging import get_logger

logger = get_logger(__name__)

SUMMARY_THRESHOLD_TURNS = 10


def store_memory(
    driver: Driver,
    content: str,
    embedding: list[float],
    session_id: str,
) -> str:
    """Store a memory entry in Neo4j.

    Args:
        driver: Neo4j driver instance.
        content: The memory content (e.g., conversation summary).
        embedding: 1024-dim dense embedding vector.
        session_id: The session this memory belongs to.

    Returns:
        The memory_id of the stored memory.
    """
    memory_id = str(uuid.uuid4())
    created_at = datetime.now(UTC).isoformat()

    query = (
        "CREATE (m:Memory {"
        "  memory_id: $memory_id,"
        "  content: $content,"
        "  embedding: $embedding,"
        "  session_id: $session_id,"
        "  created_at: $created_at"
        "}) "
        "RETURN m.memory_id AS memory_id"
    )

    with driver.session() as session:
        result = session.run(
            query,
            memory_id=memory_id,
            content=content,
            embedding=embedding,
            session_id=session_id,
            created_at=created_at,
        )
        record = result.single()
        if record:
            logger.info("Stored memory %s for session %s", memory_id, session_id)

    return memory_id


def summarize_conversation(
    chat_history: list[dict[str, str]],
    llm_fn: Any | None = None,
) -> str:
    """Summarize a conversation history into a concise memory.

    Args:
        chat_history: List of message dicts with 'role' and 'content' keys.
        llm_fn: Optional callable that takes a prompt and returns a string.
            If None, uses a simple concatenation approach.

    Returns:
        A summary string.
    """
    if not chat_history:
        return ""

    if llm_fn is not None:
        conversation_text = "\n".join(f"{msg['role']}: {msg['content']}" for msg in chat_history)
        prompt = (
            "Summarize the following conversation in 2-3 sentences, "
            "capturing key topics, decisions, and action items:\n\n"
            f"{conversation_text}"
        )
        return llm_fn(prompt)

    # Fallback: extract key messages
    user_messages = [m["content"] for m in chat_history if m.get("role") == "user"]
    if user_messages:
        return f"User discussed: {'; '.join(user_messages[-3:])}"
    return ""


def should_create_summary(chat_history: list[dict[str, str]]) -> bool:
    """Determine if the conversation is long enough to warrant a summary.

    Args:
        chat_history: Current conversation history.

    Returns:
        True if the number of turns exceeds the threshold.
    """
    return len(chat_history) >= SUMMARY_THRESHOLD_TURNS
