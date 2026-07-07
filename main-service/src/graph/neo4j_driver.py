"""Neo4j driver lifecycle management."""

from neo4j import Driver, GraphDatabase

from src.core.config import settings

_driver: Driver | None = None


def get_driver() -> Driver:
    """Return a singleton Neo4j driver instance."""
    global _driver  # noqa: PLW0603
    if _driver is None:
        _driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
    return _driver


def close_driver() -> None:
    """Close the singleton Neo4j driver if open."""
    global _driver  # noqa: PLW0603
    if _driver is not None:
        _driver.close()
        _driver = None
