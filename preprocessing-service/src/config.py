"""Configuration for the preprocessing service."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Config(BaseSettings):
    """Application configuration loaded from environment variables and .env file."""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    RAW_DOCUMENTS_DIR: Path = Field(
        default=Path("./data/raw_documents"),
        description="Directory containing raw documents to process.",
    )
    PARSED_OUTPUT_DIR: Path = Field(
        default=Path("./data/parsed_output"),
        description="Directory for parsed Markdown output.",
    )
    UNLIMITED_OCR_SERVER_URL: str = Field(
        default="http://localhost:8080/predict",
        description="URL of the Unlimited-OCR inference server.",
    )
    LOG_LEVEL: str = Field(
        default="INFO",
        description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).",
    )
    PROCESSED_MANIFEST_PATH: Path = Field(
        default=Path("./data/.processed_manifest.json"),
        description="Path to the processed files manifest.",
    )
