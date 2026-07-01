"""
vectorstore.py — FAISS vector store management (LangChain version)
for the RAG PDF Study Assistant.

This replaces the hand-rolled embedder.py + vectorstore.py pair with
LangChain's own abstractions:

  - HuggingFaceEmbeddings  : wraps sentence-transformers (all-MiniLM-L6-v2),
                              same model as before, now speaking LangChain's
                              standard Embeddings interface.
  - FAISS (langchain_community.vectorstores)
                            : wraps faiss-cpu, but also stores the Document
                              text + metadata alongside the vectors internally
                              (via an in-memory docstore), so we no longer
                              need a separate metadata.pkl file or manual
                              index<->chunk alignment bookkeeping.

Why switch to LangChain here specifically:
  Every retriever, chain, and memory object in LangChain expects a
  VectorStore with a .as_retriever() method. Using LangChain's FAISS
  wrapper means the rest of the pipeline (rag_pipeline.py) can plug
  straight into LCEL without any glue code.
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_community.vectorstores import FAISS


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

# Same model used in the original embedder.py — 384-dim, fast on CPU,
# good semantic quality for English academic/technical text.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

VECTORSTORE_DIR = Path("vectorstore/faiss_index")

DEFAULT_TOP_K = 5


# ─────────────────────────────────────────────
# Embeddings factory
# ─────────────────────────────────────────────

def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Build the embeddings object used both at index time (embedding chunks)
    and at query time (embedding the user's question).

    Using ONE shared embeddings object for both is essential — chunk
    vectors and query vectors must live in the same semantic space for
    similarity search to mean anything. LangChain's FAISS wrapper takes
    this same embeddings object for both build() and search(), so there's
    no risk of accidentally using two different models.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": False},
    )


# ─────────────────────────────────────────────
# Build / load / save helpers
# ─────────────────────────────────────────────

def build_vectorstore(
    documents:  list[Document],
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Build a brand-new FAISS vector store from a list of Documents.

    Why FAISS.from_documents() instead of building chunks + embeddings
    separately (as the old vectorstore.py did):
      LangChain's FAISS wrapper handles embedding the documents AND
      building the index AND keeping the Document text/metadata aligned
      with each vector, all in one call. It internally maintains its own
      docstore (an id -> Document mapping) and index-to-docstore-id
      mapping, so we no longer track chunk_index/page alignment by hand.

    Args:
        documents:  List of Document objects (from ingestion.py).
        embeddings: Optional pre-built embeddings object. If not given,
                    a fresh one is created via get_embeddings().
    """
    if not documents:
        raise ValueError("Cannot build a vector store from an empty document list.")

    embeddings = embeddings or get_embeddings()

    print(f"[vectorstore] Embedding and indexing {len(documents)} chunks...")
    store = FAISS.from_documents(documents, embeddings)
    print(f"[vectorstore] Built index with {store.index.ntotal} vectors.")

    return store


def add_documents(store: FAISS, new_documents: list[Document]) -> None:
    """
    Add new chunks to an existing FAISS store (incremental update).

    Use this when the user uploads a second PDF — LangChain's FAISS
    wrapper embeds and appends the new documents in-place without
    touching the vectors already in the index.
    """
    if not new_documents:
        return
    print(f"[vectorstore] Adding {len(new_documents)} new chunks to existing index...")
    store.add_documents(new_documents)
    print(f"[vectorstore] Index now has {store.index.ntotal} total vectors.")


def save_vectorstore(store: FAISS, directory: str | Path = VECTORSTORE_DIR) -> None:
    """
    Persist the FAISS index (and its internal docstore) to disk.

    LangChain's save_local() writes everything needed — the binary FAISS
    index plus a pickle of the docstore — into one folder. This replaces
    the old project's manual split between index.faiss and metadata.pkl;
    LangChain does the equivalent internally, in the same folder.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    store.save_local(str(directory))
    print(f"[vectorstore] Saved {store.index.ntotal} vectors to '{directory}'.")


def load_vectorstore(
    directory:  str | Path = VECTORSTORE_DIR,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Load a previously saved FAISS store from disk.

    Args:
        directory:  Folder previously passed to save_vectorstore().
        embeddings: Must produce vectors of the same dimension/model used
                    to build the saved index. If not given, a fresh
                    embeddings object is created with the same model name.

    Note on allow_dangerous_deserialization:
      LangChain's loader unpickles the docstore, so it requires explicitly
      opting in to deserialization. This is safe here because we are only
      ever loading an index *we* created and saved ourselves, not one from
      an untrusted source.
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(
            f"No saved index found at '{directory}'. "
            "Run the ingestion + indexing pipeline first."
        )

    embeddings = embeddings or get_embeddings()

    store = FAISS.load_local(
        str(directory),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print(f"[vectorstore] Loaded {store.index.ntotal} vectors from '{directory}'.")
    return store


def vectorstore_exists(directory: str | Path = VECTORSTORE_DIR) -> bool:
    """Check whether a saved FAISS index exists at the given directory."""
    directory = Path(directory)
    return (directory / "index.faiss").exists() and (directory / "index.pkl").exists()


# ─────────────────────────────────────────────
# Search helper
# ─────────────────────────────────────────────

def search(store: FAISS, query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[Document, float]]:
    """
    Find the top-K most similar chunks to a text query.

    Returns:
        List of (Document, score) tuples, sorted by similarity.
        score is an L2 distance — LOWER is more similar, same convention
        as the original project (it is NOT a 0-1 similarity percentage).

    Note: we pass the query as raw text, not a pre-embedded vector —
    LangChain's similarity_search_with_score() embeds the query internally
    using the same embeddings object the store was built with.
    """
    return store.similarity_search_with_score(query, k=top_k)


def get_indexed_sources(store: FAISS) -> list[str]:
    """Return a deduplicated list of PDF filenames currently in the store."""
    docstore_dict = store.docstore._dict  # internal, but stable across LangChain versions
    return sorted({doc.metadata["source"] for doc in docstore_dict.values()})


# ─────────────────────────────────────────────
# Quick test (run directly: python vectorstore.py)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=== VectorStore (LangChain) smoke test ===\n")

    fake_docs = [
        Document(
            page_content=f"This is the content of fake chunk number {i}.",
            metadata={"source": "test.pdf", "page": i + 1, "chunk_index": i},
        )
        for i in range(10)
    ]

    embeddings = get_embeddings()
    store = build_vectorstore(fake_docs, embeddings)

    save_vectorstore(store, "vectorstore/test_index")
    store2 = load_vectorstore("vectorstore/test_index", embeddings)

    print("\n--- Top-3 results for 'fake chunk number 3' ---")
    for doc, score in search(store2, "fake chunk number 3", top_k=3):
        print(f"score={score:.4f} | page={doc.metadata['page']} | {doc.page_content[:50]}")

    print("\nIndexed sources:", get_indexed_sources(store2))