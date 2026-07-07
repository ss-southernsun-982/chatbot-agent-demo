"""Tests for Neo4j graph context retrieval."""

from unittest.mock import MagicMock

from src.retrieval.graph_retrieval import GraphContextRetriever


def _make_mock_driver(records: list[dict] | None = None) -> MagicMock:
    """Create a mock Neo4j driver that returns specified records.

    Args:
        records: List of record dicts to return from session.run().

    Returns:
        A MagicMock configured as a Neo4j driver.
    """
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)

    if records is not None:
        mock_session.run.return_value = records
    else:
        mock_session.run.return_value = []

    return mock_driver


def test_retrieve_context_format() -> None:
    """Test that retrieve_context returns properly formatted output."""
    mock_records = [
        {
            "doc_id": "20260707_financial_report_a1b2",
            "text": "Q2 revenue increased by 15%",
            "ingested_at": "2026-07-07T10:00:00Z",
        }
    ]
    mock_driver = _make_mock_driver(mock_records)

    retriever = GraphContextRetriever(mock_driver)
    result = retriever.retrieve_context(["20260707_financial_report_a1b2"])

    assert "Nội dung:" in result
    assert "Q2 revenue increased by 15%" in result
    assert "Thời gian cập nhật:" in result
    assert "2026-07-07T10:00:00Z" in result


def test_retrieve_context_empty_doc_ids() -> None:
    """Test that empty doc_ids returns empty string."""
    mock_driver = _make_mock_driver()
    retriever = GraphContextRetriever(mock_driver)

    result = retriever.retrieve_context([])
    assert result == ""


def test_retrieve_context_no_results() -> None:
    """Test that no matching documents returns empty string."""
    mock_driver = _make_mock_driver([])
    retriever = GraphContextRetriever(mock_driver)

    result = retriever.retrieve_context(["nonexistent_doc"])
    assert result == ""


def test_retrieve_context_multiple_documents() -> None:
    """Test that multiple documents are separated properly."""
    mock_records = [
        {
            "doc_id": "doc1",
            "text": "First document content",
            "ingested_at": "2026-07-07T10:00:00Z",
        },
        {
            "doc_id": "doc2",
            "text": "Second document content",
            "ingested_at": "2026-07-06T09:00:00Z",
        },
    ]
    mock_driver = _make_mock_driver(mock_records)
    retriever = GraphContextRetriever(mock_driver)

    result = retriever.retrieve_context(["doc1", "doc2"])

    assert "First document content" in result
    assert "Second document content" in result
    assert "---" in result  # separator


def test_retrieve_context_handles_none_text() -> None:
    """Test that None text values are handled gracefully."""
    mock_records = [
        {
            "doc_id": "doc1",
            "text": None,
            "ingested_at": "2026-07-07T10:00:00Z",
        }
    ]
    mock_driver = _make_mock_driver(mock_records)
    retriever = GraphContextRetriever(mock_driver)

    result = retriever.retrieve_context(["doc1"])
    assert "Nội dung:" in result
    # Should not crash on None text


def test_retrieve_community_summaries_success() -> None:
    """Test community summary retrieval with valid results."""
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    mock_session.run.return_value = [
        {
            "doc_id": "community_1",
            "summary": "This community discusses Q2 financial results.",
            "score": 0.85,
        }
    ]

    retriever = GraphContextRetriever(mock_driver)
    result = retriever.retrieve_community_summaries(
        query_embedding=[0.1] * 1024,
        threshold=0.6,
    )

    assert "Community Summary" in result
    assert "Q2 financial results" in result
    assert "0.85" in result


def test_retrieve_community_summaries_failure_graceful() -> None:
    """Test that community summary retrieval handles exceptions gracefully."""
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    mock_session.run.side_effect = RuntimeError("Index not found")

    retriever = GraphContextRetriever(mock_driver)
    result = retriever.retrieve_community_summaries(
        query_embedding=[0.1] * 1024,
        threshold=0.6,
    )

    # Should return empty string, not raise
    assert result == ""


def test_retrieve_long_term_memory() -> None:
    """Test long-term memory retrieval."""
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    mock_session.run.return_value = [
        {
            "memory_id": "mem-1",
            "content": "User previously discussed budget planning",
            "created_at": "2026-07-01T12:00:00Z",
            "score": 0.92,
        }
    ]

    retriever = GraphContextRetriever(mock_driver)
    result = retriever.retrieve_long_term_memory(
        query_embedding=[0.1] * 1024,
    )

    assert "Memory" in result
    assert "budget planning" in result
    assert "0.92" in result


def test_retrieve_long_term_memory_failure_graceful() -> None:
    """Test that long-term memory retrieval handles exceptions gracefully."""
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__ = MagicMock(return_value=mock_session)
    mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
    mock_session.run.side_effect = RuntimeError("Index not found")

    retriever = GraphContextRetriever(mock_driver)
    result = retriever.retrieve_long_term_memory(
        query_embedding=[0.1] * 1024,
    )

    # Should return empty string, not raise
    assert result == ""
