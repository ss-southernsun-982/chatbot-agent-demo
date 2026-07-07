"""Application configuration via Pydantic settings."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env file."""

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "changeme"

    # LLM
    llm_provider: Literal["ollama", "deepseek"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # ColBERT
    colbert_backend: Literal["local", "api"] = "local"
    jina_api_key: str = ""
    jina_colbert_model: str = "jinaai/colbertv2.0"

    # Graph embedding
    jina_embeddings_model: str = "jina-embeddings-v3"
    jina_embeddings_dim: int = 1024

    # Paths
    parsed_output_dir: Path = Path("./data/parsed_output")
    colbert_cache_dir: Path = Path("./data/colbert_cache")

    # Langfuse
    langfuse_public_key: str = "pk-lf-efdebc44-b2db-4be7-a3bd-f05d8cd47fb3"
    langfuse_secret_key: str = "sk-lf-4fe6d86d-d30f-4c92-8b00-0d02b2ccbc12"
    langfuse_host: str = "http://localhost:3000"

    # Guardrails
    guardrails_config_path: Path = Path("./src/guardrails/config.yml")

    # Retrieval
    colbert_top_k: int = 5
    community_similarity_threshold: float = 0.6

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
