"""
DocuMind — Pydantic Request/Response Models

Defines the data shapes for FastAPI endpoints.
Keeping models separate from routes makes the API contract explicit
and easy to reference during interviews.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ===========================
# Request Models
# ===========================

class QuestionRequest(BaseModel):
    """Request body for the /ask endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        description="The natural-language question to answer from ingested documents"
    )


# ===========================
# Response Models
# ===========================

class SourceChunk(BaseModel):
    """A single source chunk returned with an answer for citation."""
    filename: str = Field(description="Source PDF filename")
    page: int = Field(description="Page number in the source PDF (1-indexed)")
    chunk_index: int = Field(description="Index of this chunk within the document")
    chunk_text: str = Field(description="The actual text content of the chunk")
    relevance_score: Optional[float] = Field(
        default=None,
        description="Similarity score from vector search (lower = more similar for L2)"
    )


class AnswerResponse(BaseModel):
    """Response body from the /ask endpoint."""
    answer: str = Field(description="Generated answer grounded in the retrieved context")
    sources: list[SourceChunk] = Field(
        default_factory=list,
        description="Source chunks cited in the answer"
    )
    retrieved_chunks: list[SourceChunk] = Field(
        default_factory=list,
        description="All chunks retrieved from the vector store (for debugging/eval)"
    )


class IngestResponse(BaseModel):
    """Response body from the /upload endpoint."""
    filename: str = Field(description="Name of the ingested PDF file")
    total_pages: int = Field(description="Number of pages in the PDF")
    total_chunks: int = Field(description="Number of chunks created and stored")
    chunk_size: int = Field(description="Character chunk size used")
    chunk_overlap: int = Field(description="Character overlap between chunks")
    message: str = Field(description="Human-readable success message")


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""
    status: str = Field(default="healthy")
    chroma_collection: str = Field(description="Name of the active ChromaDB collection")
    total_documents: int = Field(description="Total chunks in the vector store")
