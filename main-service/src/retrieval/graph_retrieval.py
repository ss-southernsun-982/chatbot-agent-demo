"""Neo4j graph context retrieval for document chunks and community summaries."""

from neo4j import Driver

from src.core.logging import get_logger

logger = get_logger(__name__)


class GraphContextRetriever:
    """Retrieve document context from Neo4j by doc_ids.

    Queries the Neo4j graph for document nodes matching the given doc_ids,
    filters for latest versions, and formats the context for LLM consumption.
    """

    def __init__(self, driver: Driver) -> None:
        """Initialize the graph context retriever.

        Args:
            driver: A Neo4j driver instance.
        """
        self._driver = driver

    def retrieve_context(self, doc_ids: list[str]) -> str:
        """Retrieve and format document context for the given doc_ids.

        Fetches only documents where is_latest = true to ensure freshness.

        Args:
            doc_ids: List of document IDs to retrieve.

        Returns:
            Formatted context string with ingested_at timestamps and content.
            Format per document:
            [Thoi gian cap nhat: {ingested_at}]
            Noi dung: {text}
        """
        if not doc_ids:
            return ""

        query = (
            "MATCH (d:Document) "
            "WHERE d.doc_id IN $doc_ids AND d.is_latest = true "
            "RETURN d.doc_id AS doc_id, d.text AS text, "
            "d.ingested_at AS ingested_at "
            "ORDER BY d.ingested_at DESC"
        )

        context_parts: list[str] = []

        with self._driver.session() as session:
            result = session.run(query, doc_ids=doc_ids)
            for record in result:
                doc_id = record["doc_id"]
                text = record["text"] or ""
                ingested_at = record["ingested_at"] or "unknown"

                formatted = f"[Thời gian cập nhật: {ingested_at}]\nNội dung: {text}"
                context_parts.append(formatted)
                logger.debug("Retrieved context for %s", doc_id)

        if not context_parts:
            logger.warning("No context found for doc_ids: %s", doc_ids)

        return "\n\n---\n\n".join(context_parts)

    def retrieve_community_summaries(
        self,
        query_embedding: list[float],
        threshold: float,
        top_k: int = 5,
    ) -> str:
        """Retrieve community summaries using vector similarity.

        Falls back gracefully if the community summary index does not exist.

        Args:
            query_embedding: Dense embedding vector for the query (1024-dim).
            threshold: Minimum similarity score to include a summary.
            top_k: Maximum number of summaries to return.

        Returns:
            Formatted community summary context, or empty string if none found.
        """
        query = (
            "CALL db.index.vector.queryNodes('document_embedding_index', $top_k, $embedding) "
            "YIELD node, score "
            "WHERE score >= $threshold AND node.community_summary IS NOT NULL "
            "RETURN node.doc_id AS doc_id, node.community_summary AS summary, score "
            "ORDER BY score DESC"
        )

        context_parts: list[str] = []

        with self._driver.session() as session:
            try:
                result = session.run(
                    query,
                    top_k=top_k,
                    embedding=query_embedding,
                    threshold=threshold,
                )
                for record in result:
                    doc_id = record["doc_id"]
                    summary = record["summary"]
                    score = record["score"]
                    context_parts.append(
                        f"[Community Summary - {doc_id} (score: {score:.2f})]\n{summary}"
                    )
            except Exception:
                logger.warning("Community summary retrieval failed (index may not exist), skipping")

        return "\n\n---\n\n".join(context_parts)

    def retrieve_long_term_memory(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> str:
        """Retrieve long-term memory entries using vector similarity.

        Args:
            query_embedding: Dense embedding vector for the query (1024-dim).
            top_k: Maximum number of memory entries to return.

        Returns:
            Formatted long-term memory context, or empty string if none found.
        """
        query = (
            "CALL db.index.vector.queryNodes('memory_embedding_index', $top_k, $embedding) "
            "YIELD node, score "
            "RETURN node.memory_id AS memory_id, node.content AS content, "
            "node.created_at AS created_at, score "
            "ORDER BY score DESC"
        )

        context_parts: list[str] = []

        with self._driver.session() as session:
            try:
                result = session.run(
                    query,
                    top_k=top_k,
                    embedding=query_embedding,
                )
                for record in result:
                    content = record["content"] or ""
                    created_at = record["created_at"] or "unknown"
                    score = record["score"]
                    context_parts.append(f"[Memory - {created_at} (score: {score:.2f})]\n{content}")
            except Exception:
                logger.warning("Long-term memory retrieval failed (index may not exist), skipping")

        return "\n\n---\n\n".join(context_parts)
