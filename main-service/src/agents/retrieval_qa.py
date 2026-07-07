"""Retrieval QA agent node for hybrid document retrieval and answer generation."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.core.config import settings
from src.core.logging import get_logger
from src.core.state import AgentState
from src.graph.neo4j_driver import get_driver
from src.retrieval.colbert_encoder import get_colbert_encoder
from src.retrieval.colbert_retrieval import ColbertRetriever
from src.retrieval.graph_retrieval import GraphContextRetriever

logger = get_logger(__name__)

_colbert_retriever: ColbertRetriever | None = None
_graph_retriever: GraphContextRetriever | None = None


def _get_colbert_retriever() -> ColbertRetriever:
    """Return the singleton ColbertRetriever instance."""
    global _colbert_retriever  # noqa: PLW0603
    if _colbert_retriever is None:
        encoder = get_colbert_encoder()
        _colbert_retriever = ColbertRetriever(
            cache_dir=settings.colbert_cache_dir,
            encoder=encoder,
        )
    return _colbert_retriever


def _get_graph_retriever() -> GraphContextRetriever:
    """Return the singleton GraphContextRetriever instance."""
    global _graph_retriever  # noqa: PLW0603
    if _graph_retriever is None:
        driver = get_driver()
        _graph_retriever = GraphContextRetriever(driver)
    return _graph_retriever


def _get_llm() -> BaseChatModel:
    """Return the configured LLM for answer generation."""
    if settings.llm_provider == "deepseek":
        return ChatOpenAI(
            model=settings.deepseek_model,
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            temperature=0.3,
        )
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.3,
    )


def _get_embedding(text: str) -> list[float]:
    """Generate a dense embedding for the given text using Jina embeddings v3.

    Falls back to a zero vector if embedding generation fails.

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
        logger.warning("Jina embedding failed, using zero vector fallback")
        return [0.0] * settings.jina_embeddings_dim


def retrieval_qa_node(state: AgentState) -> dict[str, Any]:
    """Execute hybrid retrieval and generate an answer.

    Retrieval flow:
    1. ColBERT MaxSim -> colbert_doc_ids, colbert_scores
    2. Neo4j graph traversal (is_latest) -> graph_context
    3. Community summaries -> community_context
    4. Long-term memory -> long_term_memory_context
    5. Merge all context -> final_context
    6. LLM generates answer from final_context

    Args:
        state: Current agent state containing the query.

    Returns:
        Partial state update with retrieval results and generated answer.
    """
    query = state["query"]
    logger.info("Starting retrieval_qa for query: %s", query[:100])

    # 1. ColBERT retrieval
    colbert_retriever = _get_colbert_retriever()
    colbert_results = colbert_retriever.search(query, top_k=settings.colbert_top_k)
    colbert_doc_ids = [r["doc_id"] for r in colbert_results]
    colbert_scores = {r["doc_id"]: r["score"] for r in colbert_results}

    logger.info(
        "ColBERT found %d documents: %s",
        len(colbert_doc_ids),
        colbert_doc_ids[:3],
    )

    # If no ColBERT results, return a message
    if not colbert_doc_ids:
        return {
            "colbert_doc_ids": [],
            "colbert_scores": {},
            "graph_context": "",
            "community_context": "",
            "long_term_memory_context": "",
            "final_context": "",
            "answer": (
                "I couldn't find any relevant documents for your query. "
                "Please make sure documents have been ingested, or try rephrasing your question."
            ),
        }

    # 2. Neo4j graph traversal
    graph_retriever = _get_graph_retriever()
    graph_context = graph_retriever.retrieve_context(colbert_doc_ids)

    # 3. Community summaries
    query_embedding = _get_embedding(query)
    community_context = graph_retriever.retrieve_community_summaries(
        query_embedding=query_embedding,
        threshold=settings.community_similarity_threshold,
    )

    # 4. Long-term memory
    long_term_memory_context = graph_retriever.retrieve_long_term_memory(
        query_embedding=query_embedding,
    )

    # 5. Merge all context
    context_parts: list[str] = []
    if graph_context:
        context_parts.append(f"## Document Context\n{graph_context}")
    if community_context:
        context_parts.append(f"## Community Summaries\n{community_context}")
    if long_term_memory_context:
        context_parts.append(f"## Relevant Memory\n{long_term_memory_context}")

    final_context = "\n\n".join(context_parts) if context_parts else "No relevant context found."

    # 6. LLM generates answer
    llm = _get_llm()
    chat_history = state.get("chat_history", [])

    system_prompt = (
        "You are an internal AI assistant for a company. "
        "Answer the user's question based on the provided context. "
        "If the context doesn't contain enough information, say so honestly. "
        "Always cite which document your answer comes from. "
        "Respond in the same language as the user's question."
    )

    messages = [SystemMessage(content=system_prompt)]

    # Add recent chat history (last 6 messages)
    for msg in chat_history[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(SystemMessage(content=f"Previous assistant response: {content}"))

    messages.append(
        HumanMessage(content=f"Context:\n{final_context}\n\nQuestion: {query}\n\nAnswer:")
    )

    try:
        response = llm.invoke(messages)
        answer = response.content
    except Exception:
        logger.exception("LLM answer generation failed")
        answer = (
            "I encountered an error while generating an answer. "
            "Here is the relevant context I found:\n\n" + final_context[:2000]
        )

    return {
        "colbert_doc_ids": colbert_doc_ids,
        "colbert_scores": colbert_scores,
        "graph_context": graph_context,
        "community_context": community_context,
        "long_term_memory_context": long_term_memory_context,
        "final_context": final_context,
        "answer": answer,
    }
