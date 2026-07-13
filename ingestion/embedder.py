"""
DocuMind — Embedding Generator

Generates vector embeddings for text chunks using sentence-transformers.
Uses the all-MiniLM-L6-v2 model by default — free, local, no API cost.

Model details:
    - all-MiniLM-L6-v2: 384-dimensional embeddings, ~80MB model
    - Fast inference on CPU (~14k sentences/sec)
    - Good quality for semantic similarity tasks
    - Trained on 1B+ sentence pairs

The model is lazy-loaded on first use to avoid slow imports when
the module is imported but not used (e.g., during testing).

Usage:
    from ingestion.embedder import get_embedder, embed_texts
    
    # Option 1: Direct function
    embeddings = embed_texts(["Hello world", "How are you?"])
    
    # Option 2: Get the model instance for reuse
    model = get_embedder()
    embeddings = model.encode(["Hello world"])
"""

from sentence_transformers import SentenceTransformer

# Module-level cache for the embedding model (singleton pattern)
_model: SentenceTransformer | None = None


def get_embedder(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """
    Get or create the sentence-transformers embedding model.

    Uses a module-level singleton to avoid loading the model multiple times.
    First call downloads the model (~80MB) if not cached locally.

    Args:
        model_name: Name of the sentence-transformers model to use.

    Returns:
        SentenceTransformer model instance.
    """
    global _model
    if _model is None:
        print(f"  ⏳ Loading embedding model '{model_name}'...")
        _model = SentenceTransformer(model_name)
        print(f"  ✓ Embedding model loaded ({_model.get_sentence_embedding_dimension()}d)")
    return _model


def embed_texts(
    texts: list[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    show_progress: bool = False,
) -> list[list[float]]:
    """
    Generate embeddings for a list of text strings.

    Args:
        texts: List of text strings to embed.
        model_name: Sentence-transformers model name.
        batch_size: Number of texts to encode in each batch (memory trade-off).
        show_progress: Whether to show a progress bar during encoding.

    Returns:
        List of embedding vectors (each is a list of floats).
        Length matches the input texts list.
    """
    if not texts:
        return []

    model = get_embedder(model_name)

    # Encode texts to embeddings
    # .tolist() converts numpy arrays to Python lists for ChromaDB compatibility
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )

    print(f"  ✓ Generated {len(embeddings)} embeddings ({embeddings.shape[1]}d)")
    return embeddings.tolist()
