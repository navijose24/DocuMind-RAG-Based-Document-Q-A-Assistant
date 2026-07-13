"""
DocuMind — Text Chunker

Splits extracted PDF text into overlapping chunks for embedding and retrieval.
Uses LangChain's RecursiveCharacterTextSplitter, which splits on natural
boundaries (paragraphs → sentences → words) to keep chunks semantically coherent.

Key parameters (configurable via .env or CLI args):
    - chunk_size:    Max characters per chunk (default: 500)
    - chunk_overlap: Overlap between consecutive chunks (default: 50)

Why these defaults?
    - 500 chars ≈ 100 tokens — fits well within embedding model context
    - 50 overlap preserves context at chunk boundaries
    - These are starting points; the eval harness lets you compare alternatives

Usage:
    from ingestion.chunker import chunk_pages
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[dict]:
    """
    Split page texts into overlapping chunks with preserved metadata.

    Args:
        pages: List of page dicts from loader.py, each with:
               {"text": str, "page_number": int, "source": str}
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List of chunk dicts, each containing:
            - text (str): The chunk text content
            - source (str): Source PDF filename
            - page_number (int): Page the chunk originated from
            - chunk_index (int): Global index of this chunk (0-based)

    Raises:
        ValueError: If chunk_size <= chunk_overlap (overlap must be smaller).
    """
    # Validate parameters
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})"
        )

    # Initialize the splitter with natural-boundary separators
    # RecursiveCharacterTextSplitter tries to split on these separators
    # in order: paragraphs → newlines → sentences → words → characters
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,  # Character-based length
        separators=["\n\n", "\n", ". ", " ", ""],  # Split priority order
    )

    chunks = []
    global_chunk_index = 0

    for page in pages:
        # Split the page text into chunks
        page_chunks = splitter.split_text(page["text"])

        for chunk_text in page_chunks:
            chunks.append({
                "text": chunk_text,
                "source": page["source"],
                "page_number": page["page_number"],
                "chunk_index": global_chunk_index,
            })
            global_chunk_index += 1

    print(
        f"  ✓ Created {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks
