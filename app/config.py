"""
DocuMind — Centralized Configuration

All tuneable parameters live here. Values are loaded from environment
variables (via .env file), with sensible defaults for local development.

Usage:
    from app.config import settings
    print(settings.GROQ_API_KEY)
    print(settings.CHUNK_SIZE)
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    Pydantic BaseSettings automatically reads from .env file and
    environment variables. Env vars take precedence over .env values.
    """

    # --- LLM Configuration ---
    GROQ_API_KEY: str = Field(
        ...,  # Required — app won't start without it
        description="Groq API key for LLM inference"
    )
    LLM_MODEL: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model name for answer generation"
    )

    # --- ChromaDB Configuration ---
    CHROMA_PERSIST_DIR: str = Field(
        default="./chroma_db",
        description="Directory for ChromaDB persistent storage"
    )
    CHROMA_COLLECTION_NAME: str = Field(
        default="documind_chunks",
        description="ChromaDB collection name for document chunks"
    )

    # --- Chunking Configuration ---
    # These are the key parameters to experiment with during evaluation.
    # Change them in .env or pass as env vars to compare different strategies.
    CHUNK_SIZE: int = Field(
        default=500,
        description="Maximum number of characters per text chunk"
    )
    CHUNK_OVERLAP: int = Field(
        default=50,
        description="Number of overlapping characters between consecutive chunks"
    )

    # --- Retrieval Configuration ---
    TOP_K: int = Field(
        default=4,
        description="Number of top chunks to retrieve for each query"
    )

    # --- Embedding Model ---
    EMBEDDING_MODEL_NAME: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformers model for generating embeddings"
    )

    class Config:
        # Load variables from .env file in project root
        env_file = ".env"
        env_file_encoding = "utf-8"
        # Don't fail on extra env vars that aren't defined here
        extra = "ignore"


# Singleton instance — import this throughout the app
settings = Settings()
