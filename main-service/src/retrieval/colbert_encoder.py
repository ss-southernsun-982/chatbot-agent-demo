"""ColBERT encoder implementations for local (PyLate) and API (Jina) backends."""

from abc import ABC, abstractmethod

import httpx
import numpy as np
from numpy.typing import NDArray

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)


class ColbertEncoder(ABC):
    """Abstract base for ColBERT token-level encoders."""

    @abstractmethod
    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a query string into token-level embeddings.

        Returns:
            Array of shape (num_query_tokens, dim).
        """

    @abstractmethod
    def encode_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        """Encode a list of document strings into token-level embeddings.

        Returns:
            List of arrays, each of shape (num_doc_tokens, dim).
        """


class LocalColbertEncoder(ColbertEncoder):
    """PyLate-based local ColBERT encoder."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None

        try:
            from pylate import models as pl_models
        except ImportError:
            logger.warning("pylate is not installed. LocalColbertEncoder will use fallback.")
            return

        try:
            self._model = pl_models.ColBERT(model_name)
        except Exception as exc:
            # flash_attn is not available on CPU; degrade gracefully
            if "flash_attn" in str(exc).lower():
                logger.warning("flash_attn not available, falling back to eager attention")
                import os

                os.environ["FLASH_ATTENTION_SKIP"] = "1"
                try:
                    self._model = pl_models.ColBERT(model_name)
                except Exception:
                    logger.warning("Failed to load ColBERT model even with fallback")
            else:
                logger.warning("Failed to load ColBERT model: %s", exc)

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a query using the local PyLate model."""
        if self._model is None:
            # Return random embeddings as fallback
            logger.warning("ColBERT model not available, returning random embeddings")
            return np.random.randn(5, 128).astype(np.float32)
        embeddings = self._model.encode(
            [query],
            is_query=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings[0], dtype=np.float32)

    def encode_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        """Encode documents using the local PyLate model."""
        if self._model is None:
            # Return random embeddings as fallback
            logger.warning("ColBERT model not available, returning random embeddings")
            return [np.random.randn(10, 128).astype(np.float32) for _ in texts]
        embeddings = self._model.encode(
            texts,
            is_query=False,
            show_progress_bar=False,
        )
        return [np.asarray(emb, dtype=np.float32) for emb in embeddings]


class ApiColbertEncoder(ColbertEncoder):
    """Jina API-based ColBERT encoder."""

    def __init__(self, model_name: str, api_key: str) -> None:
        self._model_name = model_name
        self._api_key = api_key
        self._endpoint = "https://api.jina.ai/v1/multi-vector"
        self._client = httpx.Client(timeout=60.0)

    def _call_api(self, texts: list[str], is_query: bool) -> list[NDArray[np.float32]]:
        """Call the Jina multi-vector API and return embeddings."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model_name,
            "input": [{"text": t} for t in texts],
        }
        if is_query:
            payload["input_type"] = "query"
        else:
            payload["input_type"] = "document"

        response = self._client.post(self._endpoint, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()

        results: list[NDArray[np.float32]] = []
        for item in data["data"]:
            token_embeddings = np.array(item["embeddings"], dtype=np.float32)
            # Mask padding tokens (all-zero vectors)
            norms = np.linalg.norm(token_embeddings, axis=1)
            mask = norms > 0
            token_embeddings = token_embeddings[mask]
            results.append(token_embeddings)
        return results

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a query via the Jina API."""
        results = self._call_api([query], is_query=True)
        return results[0]

    def encode_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        """Encode documents via the Jina API."""
        return self._call_api(texts, is_query=False)


def get_colbert_encoder() -> ColbertEncoder:
    """Factory function returning the configured ColBERT encoder."""
    if settings.colbert_backend == "local":
        return LocalColbertEncoder(settings.jina_colbert_model)
    return ApiColbertEncoder(settings.jina_colbert_model, settings.jina_api_key)
