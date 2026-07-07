"""Neo4j schema initialization and validation."""

from neo4j import Driver

from src.core.config import settings

SCHEMA_STATEMENTS: list[str] = [
    # Constraints
    "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
    "CREATE CONSTRAINT memory_id_unique IF NOT EXISTS FOR (m:Memory) REQUIRE m.memory_id IS UNIQUE",
    # Indexes
    "CREATE INDEX doc_latest IF NOT EXISTS FOR (d:Document) ON (d.is_latest)",
    "CREATE INDEX doc_ingested IF NOT EXISTS FOR (d:Document) ON (d.ingested_at)",
    # Vector indexes
    (
        "CREATE VECTOR INDEX document_embedding_index IF NOT EXISTS "
        "FOR (d:Document) ON (d.embedding) "
        "OPTIONS {indexConfig: {"
        "`vector.dimensions`: 1024, "
        "`vector.similarity_function`: 'cosine'"
        "}}"
    ),
    (
        "CREATE VECTOR INDEX memory_embedding_index IF NOT EXISTS "
        "FOR (m:Memory) ON (m.embedding) "
        "OPTIONS {indexConfig: {"
        "`vector.dimensions`: 1024, "
        "`vector.similarity_function`: 'cosine'"
        "}}"
    ),
]


def init_schema(driver: Driver) -> None:
    """Initialize Neo4j constraints and indexes."""
    with driver.session() as session:
        for stmt in SCHEMA_STATEMENTS:
            session.run(stmt)


def validate_vector_dimensions(driver: Driver) -> None:
    """Validate that vector indexes match expected embedding dimensions."""
    with driver.session() as session:
        result = session.run(
            "SHOW INDEXES YIELD name, options "
            "WHERE name IN ['document_embedding_index', 'memory_embedding_index']"
        )
        for record in result:
            dims = record["options"]["indexConfig"]["vector.dimensions"]
            if dims != settings.jina_embeddings_dim:
                msg = (
                    f"Vector index {record['name']} has dimension {dims}, "
                    f"expected {settings.jina_embeddings_dim}"
                )
                raise RuntimeError(msg)
