"""
DocuMind — FastAPI Application

Main entry point for the backend API. Defines endpoints for:
- POST /ask        — Answer questions from ingested documents
- POST /upload     — Upload and ingest a PDF file
- GET  /health     — Health check with vector store stats

Run with:
    uvicorn app.main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Initialize FastAPI app with metadata for auto-docs
app = FastAPI(
    title="DocuMind",
    description="RAG-Based Document Q&A Assistant — ask questions, get answers grounded in your documents.",
    version="1.0.0",
)

# Allow CORS for Streamlit frontend (runs on port 8501 by default)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Fine for portfolio/demo — restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint — redirect to docs."""
    return {
        "message": "Welcome to DocuMind API",
        "docs": "/docs",
        "health": "/health",
    }


# ===========================
# Endpoints will be added in Phase 3:
#   POST /ask      — query the RAG pipeline
#   POST /upload   — upload and ingest a PDF
#   GET  /health   — health check
# ===========================
