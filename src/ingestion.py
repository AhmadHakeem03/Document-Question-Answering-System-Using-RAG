"""
ingestion.py — PDF loading, text extraction, and chunking
for the RAG PDF Study Assistant (LangChain version).

Designed for PDFs in the 100-1000 page range:
  - Streams pages instead of loading all at once (memory-safe)
  - Cleans noisy extracted text (headers, footers, ligatures)
  - Uses LangChain's RecursiveCharacterTextSplitter with overlap
  - Returns langchain_core.documents.Document objects, each carrying
    metadata (source filename, page number) — this is the format every
    other LangChain component downstream expects (vectorstores, chains).
"""

import re
import fitz  # PyMuPDF
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

CHUNK_SIZE    = 800   # characters (approx. 150–200 tokens)
CHUNK_OVERLAP = 150   # characters of overlap between chunks

SKIP_FIRST_N_PAGES = 0
SKIP_LAST_N_PAGES  = 0

MIN_PAGE_CHARS = 80   # pages with less text than this are skipped


# ─────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────

_LIGATURES = {
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st",
}

def _clean_text(text: str) -> str:
    """
    Clean raw text extracted from a PDF page.

      1. Ligature fix   — fix merged glyph characters (ﬁ -> fi)
      2. Hyphen join    — rejoin words split across line breaks
      3. Whitespace     — collapse runs of spaces/tabs from columns
      4. Blank lines    — cap runs of 3+ blank lines at 2
      5. Strip          — trim leading/trailing whitespace
    """
    for lig, replacement in _LIGATURES.items():
        text = text.replace(lig, replacement)

    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ─────────────────────────────────────────────
# Page extraction (streaming, memory-safe)
# ─────────────────────────────────────────────

def _extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """
    Open the PDF and extract text page-by-page using PyMuPDF.

    Streaming page-by-page (instead of loading the whole document into
    memory at once) keeps RAM usage flat regardless of PDF size — important
    for 1000-page documents.

    Returns:
        List of (page_number, cleaned_text) tuples. page_number is 1-indexed.
    """
    pages = []

    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        print(f"[ingestion] Opened '{pdf_path.name}' — {total_pages} pages total.")

        start = SKIP_FIRST_N_PAGES
        end   = total_pages - SKIP_LAST_N_PAGES

        for page_index in range(start, end):
            page     = doc[page_index]
            raw_text = page.get_text("text")
            cleaned  = _clean_text(raw_text)

            if len(cleaned) < MIN_PAGE_CHARS:
                continue

            pages.append((page_index + 1, cleaned))

        print(f"[ingestion] Extracted {len(pages)} usable pages "
              f"(skipped {total_pages - len(pages)} blank/short pages).")

    return pages # list of (page_number, cleaned_text) tuples


# ─────────────────────────────────────────────
# Chunking → LangChain Documents
# ─────────────────────────────────────────────

def _chunk_pages(pages: list[tuple[int, str]], pdf_name: str) -> list[Document]:
    """
    Split each page's text into overlapping chunks and wrap each chunk
    in a langchain_core.documents.Document.

    Why Document instead of a custom dataclass:
      Every LangChain component (text splitters, vectorstores, retrievers,
      chains) speaks Document natively. Using it here means zero glue code
      is needed when these chunks get handed to FAISS.from_documents() later.

    Why chunk per-page instead of concatenating all pages first:
      Keeps page metadata accurate — crucial for citations in answers.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    documents: list[Document] = []
    chunk_index = 0

    for page_number, page_text in pages:
        for chunk_text in splitter.split_text(page_text):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            documents.append(Document(
                page_content=chunk_text,
                metadata={
                    "source":      pdf_name,
                    "page":        page_number,
                    "chunk_index": chunk_index,
                },
            ))
            chunk_index += 1

    return documents


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def ingest_pdf(pdf_path: str | Path) -> list[Document]:
    """
    Full ingestion pipeline: PDF → cleaned pages → LangChain Documents.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError:        If the PDF yields no usable text
                           (e.g. a fully scanned/image PDF — needs OCR).
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.suffix}")

    pages = _extract_pages(pdf_path)

    if not pages:
        raise ValueError(
            f"No usable text extracted from '{pdf_path.name}'. "
            "The PDF may be image-based (scanned). Run OCR first."
        )

    documents = _chunk_pages(pages, pdf_name=pdf_path.name)

    print(
        f"[ingestion] Done. {len(pages)} pages → {len(documents)} chunks "
        f"(avg {len(documents) // len(pages)} chunks/page)."
    )

    return documents


def ingest_multiple_pdfs(pdf_dir: str | Path) -> list[Document]:
    """Ingest all PDFs in a directory into a single combined list of Documents."""
    pdf_dir   = Path(pdf_dir)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {pdf_dir}")

    print(f"[ingestion] Found {len(pdf_files)} PDF(s) in '{pdf_dir}'.")

    all_documents: list[Document] = []
    for pdf_file in pdf_files:
        try:
            all_documents.extend(ingest_pdf(pdf_file))
        except ValueError as e:
            print(f"[ingestion] WARNING: Skipping '{pdf_file.name}': {e}")

    print(f"[ingestion] Total across all PDFs: {len(all_documents)} chunks.")
    return all_documents


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ingestion.py <path_to_pdf>")
        sys.exit(1)

    docs = ingest_pdf(sys.argv[1])

    print("\n--- Sample chunks ---")
    for doc in docs[:3]:
        print(f"\n[page {doc.metadata['page']}] {doc.page_content[:120]}...")