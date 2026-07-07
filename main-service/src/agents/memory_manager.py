"""Memory management node for post-response memory operations.

Handles:
- Short-term memory: managed automatically by LangGraph's SqliteSaver checkpointer
- Long-term memory: summarizes and stores conversation when it gets long enough
"""

from typing import Any

from src.core.config import settings
from src.core.logging import get_logger
from src.core.state import AgentState
from src.graph.neo4j_driver import get_driver
from src.memory.long_term import should_create_summary, store_memory, summarize_conversation

logger = get_logger(__name__)


def _get_embedding(text: str) -> list[float]:
    """Generate a dense embedding for memory storage.

    Args:
        text: The text to embed.

    Returns:
        A 1024-dimensional embedding vector.
    """
    try:
        from langchain_community.embeddings import JinaEmbeddings

        embeddings = JinaEmbeddings(
            model_name=settings.jina_embeddings_model,
            jina_api_key=settings.jina_api_key,
        )
        return embeddings.embed_query(text)
    except Exception:
        logger.warning("Jina embedding failed for memory, using zero vector fallback")
        return [0.0] * settings.jina_embeddings_dim


def memory_manager_node(state: AgentState) -> dict[str, Any]:
    """Manage memory after agent response.

    Short-term memory is handled automatically by the LangGraph checkpointer.
    This node handles long-term memory: when the conversation grows long enough,
    it summarizes the chat history and stores it as a Memory node in Neo4j.

    Args:
        state: Current agent state with chat_history and the new exchange.

    Returns:
        Empty dict (no state changes needed for the simple case).
    """
    chat_history = state.get("chat_history", [])
    session_id = state.get("session_id", "")
    query = state.get("query", "")
    answer = state.get("answer", "")

    # Append the current exchange to history for summary evaluation
    current_history = list(chat_history)
    current_history.append({"role": "user", "content": query})
    current_history.append({"role": "assistant", "content": answer})

    if should_create_summary(current_history):
        logger.info(
            "Conversation for session %s reached %d turns, creating long-term memory",
            session_id,
            len(current_history),
        )
        try:
            summary = summarize_conversation(current_history)
            if summary:
                embedding = _get_embedding(summary)
                driver = get_driver()
                memory_id = store_memory(
                    driver=driver,
                    content=summary,
                    embedding=embedding,
                    session_id=session_id,
                )
                logger.info("Stored long-term memory %s for session %s", memory_id, session_id)
        except Exception:
            logger.exception("Failed to store long-term memory for session %s", session_id)

    return {}
