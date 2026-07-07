"""FastAPI application entry point.

Provides the REST API for chat, document management, and system lifecycle.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.logging import get_logger
from src.graph.neo4j_driver import close_driver, get_driver
from src.graph.schema import init_schema, validate_vector_dimensions

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown lifecycle.

    Startup:
    - Initialize Neo4j schema (constraints, indexes)
    - Validate vector dimensions match configuration

    Shutdown:
    - Close the Neo4j driver connection
    """
    logger.info("Starting AI Agent API")
    driver = get_driver()
    init_schema(driver)
    validate_vector_dimensions(driver)
    logger.info("Neo4j schema initialized and validated")
    yield
    logger.info("Shutting down AI Agent API")
    close_driver()


app = FastAPI(
    title="AI Agent API",
    description="Internal AI agent with hybrid retrieval, tool use, and memory",
    version="0.1.0",
    lifespan=lifespan,
)

# Import and include routers after app creation to avoid circular imports
from src.api.chat import router as chat_router  # noqa: E402
from src.api.documents import router as documents_router  # noqa: E402

app.include_router(chat_router, prefix="/chat", tags=["chat"])
app.include_router(documents_router, prefix="/documents", tags=["documents"])


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Return health status of the API."""
    return {"status": "ok"}
