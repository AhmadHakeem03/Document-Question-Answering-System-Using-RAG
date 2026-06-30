"""
ingestion.py — PDF loading, text extraction, and chunking
for the RAG PDF Study Assistant.

Designed for PDFs in the 100-1000 page range:
  - Streams pages instead of loading all at once (memory-safe)
  - Cleans noisy extracted text (headers, footers, ligatures)
  - Uses RecursiveCharacterTextSplitter with overlap
  - Returns chunks with metadata (source, page number)
"""

import re
import fitz  # PyMuPDF
from pathlib import Path
from dataclasses import dataclass, field
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

# Chunk size and overlap tuned for 100–1000 page PDFs.
# Larger chunks = more context per retrieval hit.
# Overlap = prevents losing context at chunk boundaries.
CHUNK_SIZE    = 800   # characters (approx. 150–200 tokens)
CHUNK_OVERLAP = 150   # characters of overlap between chunks

# Pages to skip at the start and end (cover, TOC, index, etc.)
# Adjust based on your PDF structure.
SKIP_FIRST_N_PAGES = 0
SKIP_LAST_N_PAGES  = 0

# Minimum characters a page must have to be worth chunking.
# Filters out blank pages, image-only pages, or page-number-only pages.
MIN_PAGE_CHARS = 80


# ─────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────

@dataclass
class DocumentChunk:
    """
    A single chunk of text extracted from a PDF, with metadata.

    Attributes:
        text        : The actual chunk content passed to the embedder.
        source      : Filename of the original PDF.
        page_number : 1-indexed page the chunk came from.
        chunk_index : Position of this chunk in the full chunk list.
    """
    text:        str
    source:      str
    page_number: int
    chunk_index: int = field(default=0)

    def __repr__(self):
        preview = self.text[:60].replace("\n", " ")
        return (
            f"DocumentChunk(page={self.page_number}, "
            f"chunk={self.chunk_index}, preview='{preview}...')"
        )


# ─────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────

# Common PDF ligature artifacts (e.g. "ﬁle" instead of "file")
_LIGATURES = {
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
}

def _clean_text(text: str) -> str:
    """
    Clean raw text extracted from a PDF page.

    Why each step exists:
      1. Ligature fix   — PyMuPDF sometimes returns ligature Unicode
                          characters that confuse tokenizers.
      2. Hyphen join    — PDFs split words across lines with hyphens;
                          we rejoin them to restore the full word.
      3. Whitespace     — Multiple spaces/tabs from column layouts
                          collapse into a single space.
      4. Blank lines    — Trim runs of 3+ blank lines to 2 max,
                          preserving paragraph breaks but removing junk.
      5. Strip          — Remove leading/trailing whitespace.
    """
    # 1. Fix ligatures
    for lig, replacement in _LIGATURES.items():
        text = text.replace(lig, replacement)

    # 2. Rejoin hyphenated line-breaks  (e.g. "recog-\nnition" → "recognition")
    text = re.sub(r"-\n(\w)", r"\1", text)

    # 3. Collapse multiple spaces/tabs into a single space
    text = re.sub(r"[ \t]+", " ", text)

    # 4. Reduce 3+ consecutive blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 5. Strip
    return text.strip()


# ─────────────────────────────────────────────
# Page extraction (streaming, memory-safe)
# ─────────────────────────────────────────────

def _extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """
    Open the PDF and extract text page-by-page using PyMuPDF.

    Why streaming instead of loading all pages at once:
      For 1000-page PDFs, loading everything into memory at once
      can spike RAM. PyMuPDF's page-by-page iteration keeps memory
      usage flat regardless of PDF size.

    Returns:
        List of (page_number, cleaned_text) tuples.
        page_number is 1-indexed to match the actual PDF page numbers.
        Pages below MIN_PAGE_CHARS are skipped (blank/image-only).
    """
    pages = []

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        print(f"[ingestion] Opened '{pdf_path.name}' — {total_pages} pages total.")

        # Determine the range of pages to process
        start = SKIP_FIRST_N_PAGES
        end   = total_pages - SKIP_LAST_N_PAGES

        for page_index in range(start, end):
            page     = doc[page_index]
            raw_text = page.get_text("text")  # "text" mode = plain text extraction
            cleaned  = _clean_text(raw_text)

            # Skip pages with too little content
            if len(cleaned) < MIN_PAGE_CHARS:
                continue

            pages.append((page_index + 1, cleaned))  # 1-indexed

        print(f"[ingestion] Extracted {len(pages)} usable pages "
              f"(skipped {total_pages - len(pages)} blank/short pages).")

    return pages


# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────

def _chunk_pages(
    pages:     list[tuple[int, str]],
    pdf_name:  str,
) -> list[DocumentChunk]:
    """
    Split each page's text into overlapping chunks.

    Why RecursiveCharacterTextSplitter:
      It tries to split on paragraph breaks first (\n\n),
      then sentence breaks (\n), then spaces, then characters.
      This preserves semantic boundaries much better than
      splitting on a fixed character count blindly.

    Why overlap:
      If a sentence spans the boundary of two chunks, both chunks
      carry that sentence, so the embedder can find it from either side.

    Why chunk per-page instead of concatenating all pages first:
      Keeps page_number metadata accurate. If we joined all pages
      into one string, we'd lose track of which chunk came from
      which page — crucial for citations in answers.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # priority order
        length_function=len,
    )

    all_chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page_number, page_text in pages:
        page_chunks = splitter.split_text(page_text)

        for chunk_text in page_chunks:
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            # Add the chunk with metadata
            all_chunks.append(DocumentChunk(
                text=chunk_text,
                source=pdf_name,
                page_number=page_number,
                chunk_index=chunk_index,
            ))
            chunk_index += 1

    return all_chunks


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def ingest_pdf(pdf_path: str | Path) -> list[DocumentChunk]:
    """
    Full ingestion pipeline: PDF → cleaned pages → chunks.

    Args:
        pdf_path: Path to the PDF file (str or Path).

    Returns:
        List of DocumentChunk objects ready for embedding.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError:        If the PDF yields no usable text
                           (e.g. a fully scanned/image PDF).

    Usage:
        from ingestion import ingest_pdf

        chunks = ingest_pdf("data/uploaded_pdfs/lecture_notes.pdf")
        print(f"Total chunks: {len(chunks)}")
        print(chunks[0])
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.suffix}")

    # Step 1: Extract text page-by-page
    pages = _extract_pages(pdf_path)

    if not pages:
        raise ValueError(
            f"No usable text extracted from '{pdf_path.name}'. "
            "The PDF may be image-based (scanned). "
            "Consider running OCR first with a tool like pytesseract or Adobe."
        )

    # Step 2: Chunk extracted pages
    chunks = _chunk_pages(pages, pdf_name=pdf_path.name)

    print(
        f"[ingestion] Done. "
        f"{len(pages)} pages → {len(chunks)} chunks "
        f"(avg {len(chunks) // len(pages)} chunks/page)."
    )

    return chunks


def ingest_multiple_pdfs(pdf_dir: str | Path) -> list[DocumentChunk]:
    """
    Ingest all PDFs in a directory (useful for multi-document study sessions).

    Args:
        pdf_dir: Path to a folder containing .pdf files.

    Returns:
        Combined list of DocumentChunk objects from all PDFs.
        Each chunk carries its source filename for attribution.

    Usage:
        chunks = ingest_multiple_pdfs("data/uploaded_pdfs/")
    """
    pdf_dir = Path(pdf_dir)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {pdf_dir}")

    print(f"[ingestion] Found {len(pdf_files)} PDF(s) in '{pdf_dir}'.")

    all_chunks: list[DocumentChunk] = []
    for pdf_file in pdf_files:
        try:
            chunks = ingest_pdf(pdf_file)
            all_chunks.extend(chunks)
        except ValueError as e:
            # Don't abort the whole batch for one bad file
            print(f"[ingestion] WARNING: Skipping '{pdf_file.name}': {e}")

    print(f"[ingestion] Total across all PDFs: {len(all_chunks)} chunks.")
    return all_chunks


# ─────────────────────────────────────────────
# Quick test (run directly: python ingestion.py)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ingestion.py <path_to_pdf>")
        sys.exit(1)

    test_path = sys.argv[1]
    chunks = ingest_pdf(test_path)

    print(f"\n--- Sample chunks ---")
    for chunk in chunks[:3]:
        print(f"\n{chunk}")
        print(f"Text preview: {chunk.text[:120]}...")