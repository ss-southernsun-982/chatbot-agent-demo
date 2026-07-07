"""Document management API endpoints."""

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.core.config import settings
from src.core.logging import get_logger
from src.graph.neo4j_driver import get_driver

logger = get_logger(__name__)
router = APIRouter()


class DocumentInfo(BaseModel):
    """Information about an indexed document."""

    doc_id: str
    filename: str
    ingested_at: str
    is_latest: bool


@router.post("/ingest")
async def trigger_ingestion() -> dict[str, Any]:
    """Trigger document ingestion from the parsed output directory.

    Starts a background task that scans the parsed_output_dir for new or
    updated files and ingests them into the vector store and Neo4j graph.

    Returns:
        Status message indicating ingestion was triggered.
    """
    logger.info("Ingestion triggered via API")

    async def _run_ingestion() -> None:
        """Background ingestion task."""
        try:
            from src.api.ingestion import IngestionWatcher
            from src.retrieval.colbert_encoder import get_colbert_encoder
            from src.retrieval.colbert_retrieval import ColbertRetriever

            driver = get_driver()
            encoder = get_colbert_encoder()
            colbert_retriever = ColbertRetriever(
                cache_dir=settings.colbert_cache_dir,
                encoder=encoder,
            )

            watcher = IngestionWatcher(
                driver=driver,
                colbert_retriever=colbert_retriever,
                embedding_fn=None,
            )
            await watcher.ingest_all()
            logger.info("Ingestion completed successfully")
        except Exception:
            logger.exception("Ingestion failed")

    asyncio.create_task(_run_ingestion())
    return {"status": "ingestion_started", "message": "Document ingestion started in background"}


@router.get("", response_model=dict[str, Any])
async def list_documents(limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """List indexed documents.

    Args:
        limit: Maximum number of documents to return.
        offset: Number of documents to skip for pagination.

    Returns:
        Dict with 'total' count and 'documents' list.
    """
    driver = get_driver()

    # Get total count
    count_query = "MATCH (d:Document) RETURN count(d) AS total"
    with driver.session() as session:
        result = session.run(count_query)
        record = result.single()
        total = record["total"] if record else 0

    # Get documents
    query = (
        "MATCH (d:Document) "
        "RETURN d.doc_id AS doc_id, d.filename AS filename, "
        "d.ingested_at AS ingested_at, d.is_latest AS is_latest "
        "ORDER BY d.ingested_at DESC "
        "SKIP $offset LIMIT $limit"
    )

    documents: list[dict[str, Any]] = []
    with driver.session() as session:
        result = session.run(query, offset=offset, limit=limit)
        for record in result:
            documents.append(
                {
                    "doc_id": record["doc_id"],
                    "filename": record.get("filename", ""),
                    "ingested_at": record.get("ingested_at", ""),
                    "is_latest": record.get("is_latest", True),
                }
            )

    return {
        "total": total,
        "documents": documents,
        "limit": limit,
        "offset": offset,
    }


@router.get("/{doc_id}")
async def get_document(doc_id: str) -> dict[str, Any]:
    """Get details for a specific document.

    Args:
        doc_id: The document ID to retrieve.

    Returns:
        Document details including text content.
    """
    driver = get_driver()
    query = (
        "MATCH (d:Document {doc_id: $doc_id}) "
        "RETURN d.doc_id AS doc_id, d.filename AS filename, "
        "d.text AS text, d.ingested_at AS ingested_at, "
        "d.is_latest AS is_latest"
    )

    with driver.session() as session:
        result = session.run(query, doc_id=doc_id)
        record = result.single()

    if record is None:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")

    return {
        "doc_id": record["doc_id"],
        "filename": record.get("filename", ""),
        "text": record.get("text", ""),
        "ingested_at": record.get("ingested_at", ""),
        "is_latest": record.get("is_latest", True),
    }
