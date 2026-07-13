"""
DocuMind — Ingestion CLI Script

Standalone script to ingest a PDF file into the ChromaDB vector store.
Runs the complete pipeline: load PDF → chunk text → embed → store.

Usage:
    # Basic usage (uses defaults from .env)
    python -m ingestion.ingest --file data/sample_pdfs/example.pdf

    # Custom chunk parameters (for experimentation)
    python -m ingestion.ingest --file data/sample_pdfs/example.pdf --chunk-size 300 --chunk-overlap 30

    # Show help
    python -m ingestion.ingest --help
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path so imports work when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

# Load .env before importing config (which reads env vars on import)
load_dotenv()

from app.config import settings
from ingestion.loader import load_pdf
from ingestion.chunker import chunk_pages
from ingestion.embedder import embed_texts
from ingestion.store import store_chunks


def run_ingestion(
    file_path: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> dict:
    """
    Run the complete ingestion pipeline for a single PDF file.

    Pipeline steps:
        1. Load PDF → extract text page-by-page
        2. Chunk text → split into overlapping segments
        3. Embed chunks → generate vector embeddings (local, free)
        4. Store → upsert into ChromaDB with metadata

    Args:
        file_path: Path to the PDF file.
        chunk_size: Override chunk size (defaults to .env / config value).
        chunk_overlap: Override chunk overlap (defaults to .env / config value).

    Returns:
        Summary dict with ingestion statistics.
    """
    # Use provided values or fall back to config defaults
    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap or settings.CHUNK_OVERLAP

    print(f"\n{'='*60}")
    print(f"  DocuMind Ingestion Pipeline")
    print(f"{'='*60}")
    print(f"  File:          {file_path}")
    print(f"  Chunk size:    {size} chars")
    print(f"  Chunk overlap: {overlap} chars")
    print(f"{'='*60}\n")

    start_time = time.time()

    # Step 1: Load PDF
    print("[1/4] Loading PDF...")
    pages = load_pdf(file_path)

    # Step 2: Chunk text
    print("[2/4] Chunking text...")
    chunks = chunk_pages(pages, chunk_size=size, chunk_overlap=overlap)

    # Step 3: Generate embeddings
    print("[3/4] Generating embeddings...")
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)

    # Step 4: Store in ChromaDB
    print("[4/4] Storing in ChromaDB...")
    num_stored = store_chunks(chunks, embeddings)

    elapsed = time.time() - start_time

    # Print summary
    summary = {
        "filename": Path(file_path).name,
        "total_pages": len(pages),
        "total_chunks": num_stored,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "elapsed_seconds": round(elapsed, 2),
    }

    print(f"\n{'='*60}")
    print(f"  ✅ Ingestion Complete!")
    print(f"{'='*60}")
    print(f"  File:       {summary['filename']}")
    print(f"  Pages:      {summary['total_pages']}")
    print(f"  Chunks:     {summary['total_chunks']}")
    print(f"  Time:       {summary['elapsed_seconds']}s")
    print(f"{'='*60}\n")

    return summary


def main():
    """CLI entry point for the ingestion script."""
    parser = argparse.ArgumentParser(
        description="DocuMind — Ingest a PDF file into the vector store",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m ingestion.ingest --file data/sample_pdfs/example.pdf
  python -m ingestion.ingest --file report.pdf --chunk-size 300 --chunk-overlap 30
        """,
    )
    parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to the PDF file to ingest",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=f"Max characters per chunk (default: {settings.CHUNK_SIZE} from .env)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help=f"Overlap between chunks (default: {settings.CHUNK_OVERLAP} from .env)",
    )

    args = parser.parse_args()
    run_ingestion(args.file, args.chunk_size, args.chunk_overlap)


if __name__ == "__main__":
    main()
