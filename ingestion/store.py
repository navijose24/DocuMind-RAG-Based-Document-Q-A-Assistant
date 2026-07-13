"""
DocuMind — ChromaDB Vector Store

Handles storing and managing document chunk embeddings in ChromaDB.
Uses persistent storage so data survives between runs.

ChromaDB collection schema:
    - ids:        Unique chunk IDs (format: "{filename}_chunk_{index}")
    - embeddings: Vector embeddings from sentence-transformers
    - documents:  Raw chunk text (stored for retrieval)
    - metadatas:  Structured metadata per chunk:
                    - source: PDF filename
                    - page: Page number (1-indexed)
                    - chunk_index: Global chunk index (0-based)

Usage:
    from ingestion.store import get_collection, store_chunks
    
    collection = get_collection()
    store_chunks(collection, chunks, embeddings)
"""

import chromadb
from app.config import settings


def get_chroma_client() -> chromadb.ClientAPI:
    """
    Create a persistent ChromaDB client.

    The client stores data on disk at CHROMA_PERSIST_DIR so vectors
    survive between runs. No external database needed.

    Returns:
        ChromaDB PersistentClient instance.
    """
    client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    return client


def get_collection(
    client: chromadb.ClientAPI | None = None,
    collection_name: str | None = None,
) -> chromadb.Collection:
    """
    Get or create the ChromaDB collection for document chunks.

    Uses get_or_create_collection so it's safe to call multiple times —
    won't error if the collection already exists.

    Args:
        client: Optional ChromaDB client. Creates one if not provided.
        collection_name: Collection name override. Defaults to config value.

    Returns:
        ChromaDB Collection instance.
    """
    if client is None:
        client = get_chroma_client()

    name = collection_name or settings.CHROMA_COLLECTION_NAME

    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},  # Use cosine similarity for search
    )
    return collection


def store_chunks(
    chunks: list[dict],
    embeddings: list[list[float]],
    collection: chromadb.Collection | None = None,
) -> int:
    """
    Store document chunks with their embeddings in ChromaDB.

    Uses upsert (insert or update) so re-ingesting the same document
    updates existing chunks rather than creating duplicates.

    Args:
        chunks: List of chunk dicts from chunker.py, each with:
                {"text": str, "source": str, "page_number": int, "chunk_index": int}
        embeddings: Corresponding embedding vectors from embedder.py.
        collection: Optional ChromaDB collection. Creates default if not provided.

    Returns:
        Number of chunks stored.

    Raises:
        ValueError: If chunks and embeddings lists have different lengths.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings"
        )

    if collection is None:
        collection = get_collection()

    # Prepare data for ChromaDB upsert
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        # Create a unique ID for each chunk
        # Format: "filename_chunk_0", "filename_chunk_1", etc.
        chunk_id = f"{chunk['source']}_chunk_{chunk['chunk_index']}"
        ids.append(chunk_id)
        documents.append(chunk["text"])
        metadatas.append({
            "source": chunk["source"],
            "page": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
        })

    # Upsert in batches (ChromaDB has a batch size limit)
    # Default ChromaDB batch limit is ~41666 but we use smaller batches
    # for memory efficiency and progress feedback
    batch_size = 500
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.upsert(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end],
        )

    print(f"  ✓ Stored {len(ids)} chunks in ChromaDB collection '{collection.name}'")
    return len(ids)
