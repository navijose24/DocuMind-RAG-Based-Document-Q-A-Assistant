"""
DocuMind — PDF Loader

Extracts text from PDF files page-by-page using pdfplumber.
Returns structured data with text content and metadata (page number, source filename).

Why pdfplumber over PyPDF2?
- Better text extraction quality, especially for complex layouts
- Handles tables and multi-column PDFs more reliably
- Still lightweight and doesn't require external system dependencies

Usage:
    from ingestion.loader import load_pdf
    pages = load_pdf("data/sample_pdfs/example.pdf")
    # pages = [{"text": "...", "page_number": 1, "source": "example.pdf"}, ...]
"""

import os
from pathlib import Path

import pdfplumber


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF file, page by page.

    Args:
        file_path: Path to the PDF file (absolute or relative).

    Returns:
        List of dicts, each containing:
            - text (str): Extracted text content of the page
            - page_number (int): 1-indexed page number
            - source (str): Filename of the PDF (without directory path)

    Raises:
        FileNotFoundError: If the PDF file doesn't exist at the given path.
        ValueError: If the PDF has no extractable text content.
    """
    # Validate file exists
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    if not file_path.suffix.lower() == ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    filename = file_path.name  # Just the filename, no directory path
    pages = []

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            # Extract text from the page
            text = page.extract_text()

            # Skip pages with no extractable text (e.g., scanned images)
            if not text or not text.strip():
                print(f"  ⚠ Page {page_num}: No extractable text (skipped)")
                continue

            pages.append({
                "text": text.strip(),
                "page_number": page_num,
                "source": filename,
            })

    # Validate we got some content
    if not pages:
        raise ValueError(
            f"No text could be extracted from '{filename}'. "
            "The PDF may be scanned/image-based. Consider using OCR (e.g., Tesseract) first."
        )

    print(f"  ✓ Loaded {len(pages)} pages from '{filename}'")
    return pages
