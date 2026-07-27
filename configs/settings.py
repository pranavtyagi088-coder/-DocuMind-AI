# configs/settings.py
# Author: Pranav Tyagi
# Handles all app configuration via environment variables

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    """
    Central config class - reads .env automatically.
    lru_cache ensures we don't reload config on every call.
    """

    # App info
    app_name: str = Field(default="DocuMind AI")
    app_version: str = Field(default="1.0.0")
    debug_mode: bool = Field(default=True)

    # OpenAI credentials
    openai_api_key: str = Field(default="")

    # AI model selection
    embedding_model: str = Field(default="text-embedding-ada-002")
    llm_model: str = Field(default="gpt-3.5-turbo")
    llm_temperature: float = Field(default=0.1)
    max_tokens: int = Field(default=1000)

    # ChromaDB vector store path
    chroma_persist_dir: str = Field(default="./data/processed/chroma_db")
    collection_name: str = Field(default="documind_collection")

    # Text chunking params
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)

    # Retrieval settings
    top_k_results: int = Field(default=5)
    similarity_threshold: float = Field(default=0.7)

    # FastAPI server settings
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Returns cached settings instance - call this everywhere."""
    return Settings()
