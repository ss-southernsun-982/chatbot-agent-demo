"""ColBERT retrieval with MaxSim scoring and per-document cache."""

import heapq
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.core.logging import get_logger
from src.retrieval.colbert_encoder import ColbertEncoder

logger = get_logger(__name__)


def _l2_normalize(x: NDArray[np.float32]) -> NDArray[np.float32]:
    """L2-normalize a 2D array along the last axis."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return x / norms


def maxsim_score(
    query_emb: NDArray[np.float32],
    doc_emb: NDArray[np.float32],
) -> float:
    """Compute ColBERT MaxSim score between a query and a document.

    Algorithm:
        1. L2 normalize both embeddings
        2. Dot product: (query_tokens, dim) @ (dim, doc_tokens) -> (Q, D)
        3. Max over document token axis -> (Q,)
        4. SUM over query tokens -> scalar

    Never use mean.
    """
    q = _l2_normalize(query_emb)
    d = _l2_normalize(doc_emb)
    similarity_matrix = q @ d.T  # (query_tokens, doc_tokens)
    max_per_query_token = similarity_matrix.max(axis=1)  # (query_tokens,)
    return float(max_per_query_token.sum())


class ColbertRetriever:
    """Retrieve documents using ColBERT MaxSim with on-disk per-document cache."""

    def __init__(self, cache_dir: Path, encoder: ColbertEncoder) -> None:
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._encoder = encoder

    def _cache_path(self, doc_id: str) -> Path:
        """Return the cache file path for a document."""
        return self._cache_dir / f"{doc_id}.npy"

    def index_document(self, doc_id: str, text: str) -> None:
        """Encode a document and persist its token embeddings to cache."""
        embeddings = self._encoder.encode_documents([text])
        cache_file = self._cache_path(doc_id)
        np.save(cache_file, embeddings[0])
        logger.info("Indexed document %s to cache", doc_id)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, float]]:
        """Search cached documents using MaxSim and return top-K results.

        Iterates per document, computes MaxSim, and maintains a running top-K
        using a min-heap to avoid loading all scores into memory.

        Returns:
            List of dicts with 'doc_id' and 'score' keys, sorted descending.
        """
        query_emb = self._encoder.encode_query(query)

        # Min-heap of (score, doc_id); we keep at most top_k entries
        heap: list[tuple[float, str]] = []

        cache_files = list(self._cache_dir.glob("*.npy"))
        if not cache_files:
            logger.warning("No cached documents found in %s", self._cache_dir)
            return []

        for cache_file in cache_files:
            doc_id = cache_file.stem
            try:
                doc_emb = np.load(cache_file)
            except Exception:
                logger.warning("Failed to load cache for %s, skipping", doc_id)
                continue

            score = maxsim_score(query_emb, doc_emb)

            if len(heap) < top_k:
                heapq.heappush(heap, (score, doc_id))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, doc_id))

        # Sort descending by score
        results = sorted(
            [{"doc_id": doc_id, "score": score} for score, doc_id in heap],
            key=lambda x: x["score"],
            reverse=True,
        )
        return results
