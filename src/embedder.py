"""
embedder.py — Text embedding for the RAG PDF Study Assistant.

Wraps sentence-transformers to produce float32 numpy vectors
for both document chunks (at index time) and user queries (at query time).

Model: all-MiniLM-L6-v2
  - 384-dimensional output vectors
  - Fast on CPU (no GPU required)
  - Good semantic quality for English academic/technical text
  - Fits comfortably within FAISS IndexFlatL2
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from ingestion import DocumentChunk


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

# Model name from HuggingFace Hub.
# Downloaded automatically on first run (~90 MB), cached locally after that.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Batch size for encoding large chunk lists.
# 64 is a safe default for CPU. Increase to 128–256 if you have a GPU.
BATCH_SIZE = 64


# ─────────────────────────────────────────────
# Embedder class
# ─────────────────────────────────────────────

class Embedder:
    """
    Loads a sentence-transformer model and exposes two methods:
      - embed_chunks(chunks)  : encode a list of DocumentChunks → ndarray
      - embed_text(text)      : encode a single string → 1D ndarray

    The model is loaded once on __init__ and reused for all calls.
    Loading takes ~1-2 seconds; individual encode calls are fast.

    Usage:
        embedder = Embedder()
        embeddings = embedder.embed_chunks(chunks)   # shape: (N, 384)
        query_vec  = embedder.embed_text("What is entropy?")  # shape: (384,)
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"[embedder] Loading model '{model_name}'...")
        self._model = SentenceTransformer(model_name)
        self._dim   = self._model.get_sentence_embedding_dimension()
        print(f"[embedder] Model ready. Embedding dimension: {self._dim}")

    @property
    def dim(self) -> int:
        """Embedding dimension — must match the FAISS index dimension."""
        return self._dim

    def embed_chunks(self, chunks: list[DocumentChunk]) -> np.ndarray:
        """
        Encode a list of DocumentChunks into a 2D float32 numpy array.

        Args:
            chunks: List of DocumentChunk objects (from ingestion.py).

        Returns:
            np.ndarray of shape (len(chunks), embedding_dim), dtype float32.

        Why batch encoding:
          Encoding one chunk at a time is ~10x slower than batching.
          SentenceTransformer.encode() handles batching internally when
          you pass a list — we just control the batch_size for memory.

        Why show_progress_bar=True:
          For 1000-page PDFs this can produce 5,000+ chunks. Without a
          progress bar the process looks frozen for 30-60 seconds.
        """
        if not chunks:
            raise ValueError("Cannot embed an empty chunk list.")

        texts = [chunk.text for chunk in chunks]

        print(f"[embedder] Encoding {len(texts)} chunks (batch_size={BATCH_SIZE})...")

        embeddings = self._model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        # Guarantee float32 — FAISS will reject float64
        embeddings = embeddings.astype(np.float32)

        print(f"[embedder] Done. Output shape: {embeddings.shape}")
        return embeddings

    def embed_text(self, text: str) -> np.ndarray:
        """
        Encode a single string (e.g. a user query) into a 1D float32 vector.

        Args:
            text: Any plain-text string.

        Returns:
            np.ndarray of shape (embedding_dim,), dtype float32.

        Why no batching here:
          Queries are encoded one at a time at query latency.
          Batching overhead would add delay without any benefit.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed an empty or whitespace-only string.")

        embedding = self._model.encode(
            text,
            convert_to_numpy=True,
        )

        return embedding.astype(np.float32)


# ─────────────────────────────────────────────
# Quick test (run directly: python embedder.py)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion import DocumentChunk

    embedder = Embedder()

    # Test embed_text
    vec = embedder.embed_text("What is the second law of thermodynamics?")
    print(f"\nembed_text output: shape={vec.shape}, dtype={vec.dtype}")

    # Test embed_chunks
    fake_chunks = [
        DocumentChunk(text=f"Sample chunk text number {i}.", source="test.pdf",
                      page_number=i + 1, chunk_index=i)
        for i in range(5)
    ]
    vecs = embedder.embed_chunks(fake_chunks)
    print(f"embed_chunks output: shape={vecs.shape}, dtype={vecs.dtype}")