"""
vectorstore.py — FAISS index management for the RAG PDF Study Assistant.

Responsibilities:
  - Build a FAISS index from embedded chunks
  - Save the index + metadata to disk (persist between sessions)
  - Load an existing index from disk (skip re-embedding)
  - Search the index for top-K nearest chunks given a query vector
  - Support adding new PDFs to an existing index (incremental update)
"""

import pickle
import numpy as np
import faiss
from pathlib import Path
from dataclasses import dataclass, field

from ingestion import DocumentChunk


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

# Directory where the FAISS index and metadata are saved.
VECTORSTORE_DIR = Path("vectorstore/faiss_index")

# Filenames inside VECTORSTORE_DIR
INDEX_FILE    = "index.faiss"   # The FAISS binary index
METADATA_FILE = "metadata.pkl"  # Parallel list of DocumentChunks

# Number of results to return from a similarity search.
DEFAULT_TOP_K = 5

# FAISS index type to use.
# "flat" = exact brute-force search — correct every time.
# For 100–1000 page PDFs, flat is perfectly fast (< 100ms per query).
# Only switch to IVF or HNSW if you exceed ~500k chunks.
INDEX_TYPE = "flat"


# ─────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────

@dataclass
class SearchResult:
    """
    A single result returned from a similarity search.

    Attributes:
        chunk    : The original DocumentChunk (text + metadata).
        score    : L2 distance from the query vector.
                   Lower = more similar. NOT a percentage.
        rank     : Position in the result list (0 = most similar).
    """
    chunk: DocumentChunk
    score: float
    rank:  int

    def __repr__(self):
        preview = self.chunk.text[:60].replace("\n", " ")
        return (
            f"SearchResult(rank={self.rank}, score={self.score:.4f}, "
            f"page={self.chunk.page_number}, preview='{preview}...')"
        )


# ─────────────────────────────────────────────
# FAISS index factory
# ─────────────────────────────────────────────

def _build_faiss_index(dim: int) -> faiss.Index:
    """
    Create a new empty FAISS index.

    Args:
        dim: Embedding dimension (e.g. 384 for all-MiniLM-L6-v2).

    Why IndexFlatL2:
      - Exact nearest-neighbor search (no approximation errors).
      - Zero configuration — no training step needed.
      - For our scale (100–1000 pages ≈ 500–8000 chunks), brute-force
        L2 search completes in well under 100ms. No need for IVF/HNSW.
      - Easy to wrap in IndexIDMap for future chunk deletion support.

    Why L2 and not cosine:
      sentence-transformers embeddings are NOT unit-normalized by default.
      L2 distance on raw vectors is the correct metric.
      If you switch to a model that outputs unit vectors, swap to
      IndexFlatIP (inner product) for cosine similarity.
    """
    index = faiss.IndexFlatL2(dim)
    return index


# ─────────────────────────────────────────────
# Main VectorStore class
# ─────────────────────────────────────────────

class VectorStore:
    """
    Wraps a FAISS index with chunk metadata and disk persistence.

    Typical workflow:
        # First run (index doesn't exist yet)
        vs = VectorStore()
        vs.build(chunks, embeddings)
        vs.save()

        # Subsequent runs (load from disk, skip re-embedding)
        vs = VectorStore()
        vs.load()
        results = vs.search(query_vector, top_k=5)

        # Adding a new PDF to an existing index
        vs.load()
        vs.add(new_chunks, new_embeddings)
        vs.save()
    """

    def __init__(self):
        self._index:  faiss.Index | None   = None   # FAISS index object
        self._chunks: list[DocumentChunk]  = []     # Parallel metadata list
        self._dim:    int | None           = None   # Embedding dimension

    # ── Properties ──────────────────────────

    @property
    def size(self) -> int:
        """Number of vectors currently in the index."""
        return self._index.ntotal if self._index else 0

    @property
    def is_empty(self) -> bool:
        return self.size == 0

    @property
    def dim(self) -> int | None:
        return self._dim

    # ── Build ────────────────────────────────

    def build(
        self,
        chunks:     list[DocumentChunk],
        embeddings: np.ndarray,
    ) -> None:
        """
        Build a brand-new FAISS index from chunks and their embeddings.

        Args:
            chunks:     List of DocumentChunk objects (from ingestion.py).
            embeddings: 2D float32 numpy array, shape (N, embedding_dim).
                        Must be in the same order as chunks.

        Why we validate dtype and shape here:
          FAISS requires float32 strictly. If you pass float64 (numpy default),
          FAISS silently fails or crashes. We cast and validate early.
        """
        embeddings = _validate_embeddings(embeddings)

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings."
            )

        self._dim    = embeddings.shape[1]
        self._index  = _build_faiss_index(self._dim)
        self._chunks = list(chunks)

        self._index.add(embeddings)

        print(
            f"[vectorstore] Built index: {self.size} vectors, "
            f"dim={self._dim}, type={INDEX_TYPE}."
        )

    # ── Add (incremental update) ─────────────

    def add(
        self,
        new_chunks:     list[DocumentChunk],
        new_embeddings: np.ndarray,
    ) -> None:
        """
        Add new chunks to an existing index without rebuilding from scratch.

        Use this when the user uploads a second PDF — you don't need to
        re-embed everything already in the index.

        Args:
            new_chunks:     New DocumentChunk objects to add.
            new_embeddings: Embeddings for those chunks, shape (N, dim).

        Raises:
            RuntimeError: If the index hasn't been built or loaded yet.
            ValueError:   If the embedding dimension doesn't match.
        """
        if self._index is None:
            raise RuntimeError(
                "Index is empty. Call build() or load() before add()."
            )

        new_embeddings = _validate_embeddings(new_embeddings)

        if new_embeddings.shape[1] != self._dim:
            raise ValueError(
                f"Dimension mismatch: index has dim={self._dim}, "
                f"new embeddings have dim={new_embeddings.shape[1]}."
            )

        # Update chunk_index to continue from where we left off
        offset = len(self._chunks)
        for i, chunk in enumerate(new_chunks):
            chunk.chunk_index = offset + i

        self._index.add(new_embeddings)
        self._chunks.extend(new_chunks)

        print(
            f"[vectorstore] Added {len(new_chunks)} vectors. "
            f"Index now has {self.size} total."
        )

    # ── Search ───────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[SearchResult]:
        """
        Find the top-K most similar chunks to a query embedding.

        Args:
            query_vector: 1D or 2D float32 numpy array (the embedded question).
            top_k:        Number of results to return.

        Returns:
            List of SearchResult objects sorted by similarity (closest first).

        Why we cap top_k at self.size:
          FAISS raises an error if you request more results than vectors exist.
          This guard lets you call search() on a small index without crashing.
        """
        if self._index is None or self.is_empty:
            raise RuntimeError(
                "Index is empty. Build or load the index before searching."
            )

        query_vector = _validate_embeddings(
            query_vector.reshape(1, -1)  # FAISS expects shape (1, dim)
        )

        if query_vector.shape[1] != self._dim:
            raise ValueError(
                f"Query dim={query_vector.shape[1]} doesn't match "
                f"index dim={self._dim}."
            )

        # Clamp top_k so we never request more than what's in the index
        actual_k = min(top_k, self.size)

        # D = distances (L2), I = indices into self._chunks
        distances, indices = self._index.search(query_vector, actual_k)

        results = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx == -1:
                # FAISS returns -1 when it can't fill top_k (shouldn't happen
                # after the clamp above, but safe to guard)
                continue
            results.append(SearchResult(
                chunk=self._chunks[idx],
                score=float(dist),
                rank=rank,
            ))

        return results

    # ── Save ─────────────────────────────────

    def save(self, directory: str | Path = VECTORSTORE_DIR) -> None:
        """
        Persist the FAISS index and chunk metadata to disk.

        Two files are saved:
          index.faiss   — Binary FAISS index (native format, fast I/O).
          metadata.pkl  — Pickled list of DocumentChunk objects.

        Why two separate files instead of one:
          FAISS has its own optimized binary format. We can't pickle a
          FAISS index object. Keeping them separate lets FAISS handle its
          own serialization while we use pickle for the metadata.

        Args:
            directory: Folder to save into. Created if it doesn't exist.
        """
        if self._index is None or self.is_empty:
            raise RuntimeError("Nothing to save — index is empty.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path    = directory / INDEX_FILE
        metadata_path = directory / METADATA_FILE

        # Save FAISS index
        faiss.write_index(self._index, str(index_path))

        # Save metadata
        with open(metadata_path, "wb") as f:
            pickle.dump(
                {
                    "chunks": self._chunks,
                    "dim":    self._dim,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,  # fastest, smallest file
            )

        print(
            f"[vectorstore] Saved {self.size} vectors to '{directory}'.\n"
            f"  index    → {index_path}\n"
            f"  metadata → {metadata_path}"
        )

    # ── Load ─────────────────────────────────

    def load(self, directory: str | Path = VECTORSTORE_DIR) -> None:
        """
        Load a previously saved FAISS index and chunk metadata from disk.

        Call this at the start of every session to skip re-embedding.

        Args:
            directory: Folder to load from (same path used in save()).

        Raises:
            FileNotFoundError: If the index or metadata file is missing.
        """
        directory = Path(directory)
        index_path    = directory / INDEX_FILE
        metadata_path = directory / METADATA_FILE

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at '{index_path}'. "
                "Run the ingestion + embedding pipeline first."
            )
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata file not found at '{metadata_path}'. "
                "The index may be corrupted — rebuild it."
            )

        # Load FAISS index
        self._index = faiss.read_index(str(index_path))

        # Load metadata
        with open(metadata_path, "rb") as f:
            data = pickle.load(f)

        self._chunks = data["chunks"]
        self._dim    = data["dim"]

        print(
            f"[vectorstore] Loaded {self.size} vectors from '{directory}' "
            f"(dim={self._dim})."
        )

    # ── Utilities ────────────────────────────

    def exists(self, directory: str | Path = VECTORSTORE_DIR) -> bool:
        """
        Check whether a saved index exists at the given directory.

        Use this in the main pipeline to decide:
          if vs.exists(): vs.load()
          else:           vs.build(...); vs.save()
        """
        directory = Path(directory)
        return (
            (directory / INDEX_FILE).exists() and
            (directory / METADATA_FILE).exists()
        )

    def get_indexed_sources(self) -> list[str]:
        """
        Return a deduplicated list of PDF filenames currently in the index.

        Useful for telling the user which documents are loaded,
        or for skipping re-ingestion of a PDF that's already indexed.
        """
        return list({chunk.source for chunk in self._chunks})

    def is_source_indexed(self, pdf_name: str) -> bool:
        """
        Check if a specific PDF filename is already in the index.

        Args:
            pdf_name: Just the filename, e.g. "lecture_notes.pdf"
        """
        return pdf_name in self.get_indexed_sources()

    def stats(self) -> dict:
        """
        Return a summary dict — useful for debugging or a UI status panel.
        """
        sources = self.get_indexed_sources()
        return {
            "total_vectors":  self.size,
            "embedding_dim":  self._dim,
            "total_sources":  len(sources),
            "indexed_files":  sources,
            "index_type":     INDEX_TYPE,
        }

    def __repr__(self):
        return (
            f"VectorStore(size={self.size}, dim={self._dim}, "
            f"sources={self.get_indexed_sources()})"
        )


# ─────────────────────────────────────────────
# Shared validation helper
# ─────────────────────────────────────────────

def _validate_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """
    Ensure embeddings are a 2D float32 numpy array.

    Why float32:
      FAISS only operates on float32. numpy defaults to float64.
      Passing float64 causes a FAISS internal type error that's
      hard to debug. We cast here once instead of everywhere else.

    Why 2D:
      FAISS always expects shape (N, dim). A 1D array of shape (dim,)
      will crash it. We enforce 2D here so callers don't have to.
    """
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings)

    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    return embeddings


# ─────────────────────────────────────────────
# Quick test (run directly: python vectorstore.py)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=== VectorStore smoke test ===\n")

    # Simulate 10 fake chunks and random 384-dim embeddings (all-MiniLM-L6-v2 size)
    fake_chunks = [
        DocumentChunk(
            text=f"This is the content of fake chunk number {i}.",
            source="test.pdf",
            page_number=i + 1,
            chunk_index=i,
        )
        for i in range(10)
    ]
    fake_embeddings = np.random.rand(10, 384).astype(np.float32)

    # Build
    vs = VectorStore()
    vs.build(fake_chunks, fake_embeddings)
    print(vs)

    # Save
    vs.save("vectorstore/test_index")

    # Load fresh instance
    vs2 = VectorStore()
    vs2.load("vectorstore/test_index")
    print(vs2)

    # Search with a random query vector
    query = np.random.rand(384).astype(np.float32)
    results = vs2.search(query, top_k=3)

    print("\n--- Top-3 results ---")
    for r in results:
        print(r)

    # Stats
    print("\n--- Stats ---")
    import json
    print(json.dumps(vs2.stats(), indent=2))