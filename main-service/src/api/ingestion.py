"""Ingestion watcher and processor for parsed markdown documents.

Watches the parsed_output_dir for new/changed files and ingests them into
ColBERT cache and Neo4j graph. Handles versioning (is_latest) and idempotency.
"""

import asyncio
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from neo4j import Driver

from src.core.config import settings
from src.core.logging import get_logger
from src.retrieval.colbert_retrieval import ColbertRetriever

logger = get_logger(__name__)

# Minimum file age in seconds before processing (avoids partial writes)
MIN_FILE_AGE_SECONDS = 5


def _parse_doc_id(filename: str) -> tuple[str, str, str]:
    """Parse a formatted output filename into (date_str, stem, hash4).

    Args:
        filename: The filename without directory path (e.g., '20260707_report_a1b2.md').

    Returns:
        Tuple of (date_str, stem, hash4).

    Raises:
        ValueError: If the filename does not match the expected format.
    """
    if not filename.endswith(".md"):
        raise ValueError(f"Not a markdown file: {filename}")

    base = filename[:-3]
    parts = base.split("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid filename format: {filename}")

    date_str = parts[0]
    remainder = parts[1]

    if len(date_str) != 8 or not date_str.isdigit():
        raise ValueError(f"Invalid date portion: {date_str}")

    last_underscore = remainder.rfind("_")
    if last_underscore == -1:
        raise ValueError(f"Cannot extract hash from: {filename}")

    stem = remainder[:last_underscore]
    hash4 = remainder[last_underscore + 1 :]

    if len(hash4) != 4:
        raise ValueError(f"Invalid hash4: {hash4}")

    return date_str, stem, hash4


class IngestionWatcher:
    """Watches parsed_output_dir for new files and ingests them.

    Tracks ingested documents in Neo4j with is_latest flag for versioning.
    If a newer version of a document exists, the old version is marked
    is_latest=false and the new version is set to is_latest=true.
    """

    def __init__(
        self,
        driver: Driver,
        colbert_retriever: ColbertRetriever,
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        """Initialize the ingestion watcher.

        Args:
            driver: Neo4j driver instance.
            colbert_retriever: ColBERT retriever for indexing documents.
            embedding_fn: Optional function to generate dense embeddings.
                If None, a zero-vector fallback is used.
        """
        self._driver = driver
        self._colbert_retriever = colbert_retriever
        self._embedding_fn = embedding_fn
        self._watch_task: asyncio.Task[None] | None = None
        self._running = False

    async def start(self) -> None:
        """Start the background file watcher using asyncio.create_task."""
        if self._running:
            logger.warning("Ingestion watcher is already running")
            return
        self._running = True
        self._watch_task = asyncio.create_task(self._watch_loop())
        logger.info("Ingestion watcher started")

    async def stop(self) -> None:
        """Stop the background file watcher."""
        import contextlib

        self._running = False
        if self._watch_task is not None:
            self._watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watch_task
            self._watch_task = None
        logger.info("Ingestion watcher stopped")

    async def _watch_loop(self) -> None:
        """Main watch loop - scan directory periodically for new files."""
        scan_interval = 30  # seconds

        while self._running:
            try:
                await self._scan_and_ingest()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Error in ingestion watch loop")
            await asyncio.sleep(scan_interval)

    async def _scan_and_ingest(self) -> None:
        """Scan parsed_output_dir for new or changed files and ingest them."""
        parsed_dir = settings.parsed_output_dir
        if not parsed_dir.exists():
            logger.warning("Parsed output directory does not exist: %s", parsed_dir)
            return

        for file_path in parsed_dir.glob("*.md"):
            try:
                # Skip files still being written (mtime < 5 seconds ago)
                file_mtime = os.path.getmtime(file_path)
                age_seconds = datetime.now().timestamp() - file_mtime
                if age_seconds < MIN_FILE_AGE_SECONDS:
                    logger.debug("Skipping recently modified file: %s", file_path.name)
                    continue

                await self.ingest_file(file_path)
            except ValueError:
                logger.warning("Skipping file with invalid name: %s", file_path.name)
            except Exception:
                logger.exception("Failed to ingest file: %s", file_path.name)

    async def ingest_all(self) -> None:
        """Ingest all files in parsed_output_dir (one-time scan)."""
        await self._scan_and_ingest()

    async def ingest_file(self, file_path: Path) -> None:
        """Ingest a single parsed markdown file.

        Steps:
        1. Parse filename to get doc_id
        2. Check if already ingested with same hash
        3. Read file content
        4. Index with ColBERT
        5. Generate dense embedding
        6. Store in Neo4j (set old version to is_latest=false if updating)

        Args:
            file_path: Path to the parsed markdown file.
        """
        filename = file_path.name
        date_str, stem, hash4 = _parse_doc_id(filename)
        doc_id = f"{date_str}_{stem}_{hash4}"

        # Check if already ingested
        if self._is_already_ingested(doc_id):
            logger.debug("Document %s already ingested, skipping", doc_id)
            return

        # Read content
        text = file_path.read_text(encoding="utf-8")
        if not text.strip():
            logger.warning("Empty file: %s, skipping", filename)
            return

        logger.info("Ingesting document: %s (%d chars)", doc_id, len(text))

        # Check for existing versions of the same stem and mark them as not latest
        self._mark_old_versions(stem, doc_id)

        # Index with ColBERT
        try:
            self._colbert_retriever.index_document(doc_id, text)
        except Exception:
            logger.exception("ColBERT indexing failed for %s", doc_id)

        # Generate dense embedding
        embedding = self._generate_embedding(text)

        # Store in Neo4j
        self._store_in_neo4j(
            doc_id=doc_id,
            filename=filename,
            text=text,
            embedding=embedding,
        )

        logger.info("Successfully ingested document: %s", doc_id)

    def _is_already_ingested(self, doc_id: str) -> bool:
        """Check if a document with the given doc_id already exists in Neo4j.

        Args:
            doc_id: The document ID to check.

        Returns:
            True if the document already exists.
        """
        query = "MATCH (d:Document {doc_id: $doc_id}) RETURN count(d) AS cnt"
        with self._driver.session() as session:
            result = session.run(query, doc_id=doc_id)
            record = result.single()
            return record is not None and record["cnt"] > 0

    def _mark_old_versions(self, stem: str, current_doc_id: str) -> None:
        """Mark old versions of a document as is_latest=false.

        Finds documents with the same stem but different doc_id and sets
        is_latest to false.

        Args:
            stem: The document stem (filename without date and hash).
            current_doc_id: The current document's doc_id (excluded from update).
        """
        # Find documents with matching stem pattern
        query = (
            "MATCH (d:Document) "
            "WHERE d.doc_id CONTAINS $stem AND d.doc_id <> $current_doc_id "
            "AND d.is_latest = true "
            "SET d.is_latest = false "
            "RETURN d.doc_id AS doc_id"
        )
        with self._driver.session() as session:
            result = session.run(query, stem=stem, current_doc_id=current_doc_id)
            for record in result:
                logger.info(
                    "Marked %s as not latest (replaced by %s)",
                    record["doc_id"],
                    current_doc_id,
                )

    def _generate_embedding(self, text: str) -> list[float]:
        """Generate a dense embedding for the document text.

        Args:
            text: The document text.

        Returns:
            A 1024-dimensional embedding vector.
        """
        if self._embedding_fn is not None:
            try:
                return self._embedding_fn(text)
            except Exception:
                logger.warning("Custom embedding function failed, using fallback")

        # Fallback: try Jina embeddings
        try:
            from langchain_community.embeddings import JinaEmbeddings

            embeddings = JinaEmbeddings(
                model_name=settings.jina_embeddings_model,
                jina_api_key=settings.jina_api_key,
            )
            return embeddings.embed_query(text[:8000])  # Truncate for embedding limits
        except Exception:
            logger.warning("Jina embedding failed, using zero vector fallback")
            return [0.0] * settings.jina_embeddings_dim

    def _store_in_neo4j(
        self,
        doc_id: str,
        filename: str,
        text: str,
        embedding: list[float],
    ) -> None:
        """Store a document in Neo4j with metadata and embedding.

        Args:
            doc_id: Unique document identifier.
            filename: Original filename.
            text: Full document text.
            embedding: 1024-dim dense embedding vector.
        """
        ingested_at = datetime.now(UTC).isoformat()

        query = (
            "CREATE (d:Document {"
            "  doc_id: $doc_id,"
            "  filename: $filename,"
            "  text: $text,"
            "  embedding: $embedding,"
            "  ingested_at: $ingested_at,"
            "  is_latest: true"
            "}) "
            "RETURN d.doc_id AS doc_id"
        )

        with self._driver.session() as session:
            result = session.run(
                query,
                doc_id=doc_id,
                filename=filename,
                text=text,
                embedding=embedding,
                ingested_at=ingested_at,
            )
            record = result.single()
            if record:
                logger.info("Stored document %s in Neo4j", doc_id)
