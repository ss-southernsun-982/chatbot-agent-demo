"""Langfuse observability integration for tracing agent operations."""

from typing import Any

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)

_client: Any | None = None


def get_langfuse_client() -> Any:
    """Return a singleton Langfuse client instance.

    Returns:
        A configured Langfuse client, or None if credentials are not set.

    Raises:
        ImportError: If langfuse is not installed.
    """
    global _client  # noqa: PLW0603
    if _client is not None:
        return _client

    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.info("Langfuse credentials not configured, tracing disabled")
        return None

    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        logger.info("Langfuse client initialized (host=%s)", settings.langfuse_host)
        return _client
    except ImportError:
        logger.warning("langfuse is not installed, tracing disabled")
        return None
    except Exception:
        logger.exception("Failed to initialize Langfuse client")
        return None


def create_trace(
    name: str,
    session_id: str,
    user_message: str,
    metadata: dict[str, Any] | None = None,
) -> Any | None:
    """Create a new Langfuse trace for a chat interaction.

    Args:
        name: Name of the trace (e.g., 'chat', 'retrieval_qa').
        session_id: The session/thread ID for grouping traces.
        user_message: The user's input message.
        metadata: Optional additional metadata.

    Returns:
        The Langfuse Trace object, or None if tracing is disabled.
    """
    client = get_langfuse_client()
    if client is None:
        return None

    try:
        trace = client.trace(
            name=name,
            session_id=session_id,
            input=user_message,
            metadata=metadata or {},
        )
        return trace
    except Exception:
        logger.exception("Failed to create Langfuse trace")
        return None


def create_span(
    trace: Any,
    name: str,
    input_data: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Any | None:
    """Create a span within a trace for a specific operation.

    Args:
        trace: The parent Langfuse Trace object.
        name: Name of the span (e.g., 'colbert_retrieval', 'graph_traversal').
        input_data: Optional input data for the span.
        metadata: Optional additional metadata.

    Returns:
        The Langfuse Span object, or None if tracing is disabled.
    """
    if trace is None:
        return None

    try:
        span = trace.span(
            name=name,
            input=input_data,
            metadata=metadata or {},
        )
        return span
    except Exception:
        logger.exception("Failed to create Langfuse span")
        return None


def end_span(span: Any, output: Any = None, metadata: dict[str, Any] | None = None) -> None:
    """End a Langfuse span with output data.

    Args:
        span: The Langfuse Span to end.
        output: Optional output data.
        metadata: Optional additional metadata.
    """
    if span is None:
        return

    try:
        span.end(output=output, metadata=metadata or {})
    except Exception:
        logger.exception("Failed to end Langfuse span")


def end_trace(trace: Any, output: Any = None, metadata: dict[str, Any] | None = None) -> None:
    """End a Langfuse trace with final output.

    Args:
        trace: The Langfuse Trace to end.
        output: Optional output data.
        metadata: Optional additional metadata.
    """
    if trace is None:
        return

    try:
        trace.update(output=output, metadata=metadata or {})
    except Exception:
        logger.exception("Failed to end Langfuse trace")


def flush() -> None:
    """Flush pending Langfuse events."""
    client = get_langfuse_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            logger.exception("Failed to flush Langfuse events")
