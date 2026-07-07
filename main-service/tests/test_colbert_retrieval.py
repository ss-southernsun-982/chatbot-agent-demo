"""Tests for ColBERT retrieval with MaxSim scoring."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.retrieval.colbert_encoder import ColbertEncoder
from src.retrieval.colbert_retrieval import ColbertRetriever


class MockEncoder(ColbertEncoder):
    """Mock ColBERT encoder that returns random embeddings for testing."""

    def __init__(self, dim: int = 32) -> None:
        self._dim = dim

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Return random query embeddings of shape (5, dim)."""
        return np.random.randn(5, self._dim).astype(np.float32)

    def encode_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        """Return random document embeddings of shape (10, dim) per text."""
        return [np.random.randn(10, self._dim).astype(np.float32) for _ in texts]


class DeterministicEncoder(ColbertEncoder):
    """Encoder that returns deterministic embeddings for reproducible tests."""

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Return fixed query embeddings."""
        # 3 query tokens, 4 dimensions
        return np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )

    def encode_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        """Return fixed document embeddings based on text content."""
        results = []
        for text in texts:
            if "match" in text.lower():
                # Documents that should match well with the query
                results.append(
                    np.array(
                        [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, 1.0],
                        ],
                        dtype=np.float32,
                    )
                )
            else:
                # Documents that should not match well
                results.append(
                    np.array(
                        [
                            [0.0, 0.0, 0.0, 1.0],
                            [0.0, 0.0, 1.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [1.0, 0.0, 0.0, 0.0],
                        ],
                        dtype=np.float32,
                    )
                )
        return results


def test_maxsim_algorithm() -> None:
    """Test that MaxSim correctly implements: normalize -> dot -> max -> SUM."""
    from src.retrieval.colbert_retrieval import ColbertRetriever

    # Create known embeddings
    # Query: 2 tokens, 3 dimensions
    query_emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    # Document: 3 tokens, 3 dimensions
    doc_emb = np.array(
        [
            [1.0, 0.0, 0.0],  # Best match for query token 0
            [0.0, 0.0, 1.0],  # No match for either
            [0.0, 1.0, 0.0],  # Best match for query token 1
        ],
        dtype=np.float32,
    )

    score = ColbertRetriever._maxsim(query_emb, doc_emb)

    # Step by step:
    # 1. L2 normalize: query already normalized, doc already normalized
    # 2. Dot product:
    #    [[1,0,0] . [1,0,0], [1,0,0] . [0,0,1], [1,0,0] . [0,1,0]] = [1, 0, 0]
    #    [[0,1,0] . [1,0,0], [0,1,0] . [0,0,1], [0,1,0] . [0,1,0]] = [0, 0, 1]
    # 3. Max over doc axis: [1, 1]
    # 4. SUM over query tokens: 2.0
    assert abs(score - 2.0) < 1e-6, f"Expected MaxSim score 2.0, got {score}"


def test_maxsim_with_unnormalized() -> None:
    """Test MaxSim with unnormalized embeddings (should normalize first)."""
    from src.retrieval.colbert_retrieval import ColbertRetriever

    query_emb = np.array(
        [
            [2.0, 0.0, 0.0],  # L2 norm = 2, normalized = [1, 0, 0]
        ],
        dtype=np.float32,
    )

    doc_emb = np.array(
        [
            [3.0, 0.0, 0.0],  # L2 norm = 3, normalized = [1, 0, 0]
            [0.0, 4.0, 0.0],  # L2 norm = 4, normalized = [0, 1, 0]
        ],
        dtype=np.float32,
    )

    score = ColbertRetriever._maxsim(query_emb, doc_emb)
    # After normalization: query=[1,0,0], doc=[[1,0,0],[0,1,0]]
    # Dot product: [1, 0]
    # Max: 1.0
    # Sum: 1.0
    assert abs(score - 1.0) < 1e-6, f"Expected MaxSim score 1.0, got {score}"


def test_index_and_search(tmp_path: Path) -> None:
    """Test that indexing a document and searching returns valid results."""
    encoder = MockEncoder()
    retriever = ColbertRetriever(cache_dir=tmp_path, encoder=encoder)

    retriever.index_document("doc1", "test text about something")

    results = retriever.search("test query", top_k=1)
    assert len(results) <= 1
    assert len(results) >= 0

    if results:
        assert "doc_id" in results[0]
        assert "score" in results[0]
        assert results[0]["doc_id"] == "doc1"
        assert isinstance(results[0]["score"], float)


def test_search_returns_sorted_results(tmp_path: Path) -> None:
    """Test that search results are sorted by score in descending order."""
    encoder = MockEncoder()
    retriever = ColbertRetriever(cache_dir=tmp_path, encoder=encoder)

    # Index multiple documents
    for i in range(5):
        retriever.index_document(f"doc{i}", f"document number {i} with some text")

    results = retriever.search("test query", top_k=5)
    assert len(results) > 0

    # Verify descending order
    scores = [r["score"] for r in results]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1], "Results should be sorted descending by score"


def test_search_top_k_limit(tmp_path: Path) -> None:
    """Test that top_k limits the number of results."""
    encoder = MockEncoder()
    retriever = ColbertRetriever(cache_dir=tmp_path, encoder=encoder)

    for i in range(10):
        retriever.index_document(f"doc{i}", f"document {i}")

    results = retriever.search("query", top_k=3)
    assert len(results) <= 3


def test_cache_file_created(tmp_path: Path) -> None:
    """Test that indexing creates a .npy cache file."""
    encoder = MockEncoder()
    retriever = ColbertRetriever(cache_dir=tmp_path, encoder=encoder)

    retriever.index_document("test_doc", "some text")

    cache_file = tmp_path / "test_doc.npy"
    assert cache_file.exists()

    # Verify it's a valid numpy array
    loaded = np.load(str(cache_file))
    assert loaded.ndim == 2  # (num_tokens, dim)


def test_idempotent_indexing(tmp_path: Path) -> None:
    """Test that indexing the same doc_id twice does not overwrite."""
    encoder = MockEncoder()
    retriever = ColbertRetriever(cache_dir=tmp_path, encoder=encoder)

    retriever.index_document("doc1", "first version")
    first_load = np.load(str(tmp_path / "doc1.npy"))

    retriever.index_document("doc1", "second version")
    second_load = np.load(str(tmp_path / "doc1.npy"))

    # Should be the same (not overwritten)
    np.testing.assert_array_equal(first_load, second_load)


def test_cache_missing_fallback(tmp_path: Path) -> None:
    """Test that searching with no cache files returns empty results without crashing."""
    encoder = MockEncoder()
    retriever = ColbertRetriever(cache_dir=tmp_path, encoder=encoder)

    results = retriever.search("query", top_k=5)
    assert isinstance(results, list)
    assert len(results) == 0


def test_l2_normalize() -> None:
    """Test L2 normalization produces unit vectors."""
    from src.retrieval.colbert_retrieval import ColbertRetriever

    embeddings = np.array(
        [
            [3.0, 4.0],  # norm = 5
            [1.0, 0.0],  # norm = 1
            [0.0, 0.0],  # zero vector edge case
        ],
        dtype=np.float32,
    )

    normalized = ColbertRetriever._l2_normalize(embeddings)

    # Check unit vectors
    norms = np.linalg.norm(normalized, axis=1)
    assert abs(norms[0] - 1.0) < 1e-6
    assert abs(norms[1] - 1.0) < 1e-6
    # Zero vector should remain zero (divided by 1.0 due to our guard)
    assert np.allclose(normalized[2], [0.0, 0.0])
