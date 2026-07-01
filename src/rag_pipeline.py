"""
rag_pipeline.py — Full RAG orchestration for the PDF Study Assistant
(LangChain version, built with LCEL — LangChain Expression Language).

Connects:
  ingestion.py    → Document chunks
  vectorstore.py  → FAISS store + embeddings (LangChain wrappers)
  ChatGoogleGenerativeAI → Gemini, via the official langchain-google-genai
                            integration (wraps the new google-genai SDK
                            under the hood)

Two query modes, matching the original design:
  1. ask(question)  — single-turn, no memory
  2. chat(question) — multi-turn, conversation history kept in memory

Why LCEL instead of a prebuilt chain like ConversationalRetrievalChain:
  Prebuilt chains hide prompt construction inside the library, which makes
  it hard to control exactly how excerpts are labeled and cited — and that
  citation behavior is the core feature of this app. LCEL lets us compose
  small, transparent pieces (retriever | format | prompt | llm) while still
  getting LangChain's standard interfaces (retrievers, message history).
"""

import os
import textwrap
from dataclasses import dataclass, field
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from ingestion import ingest_pdf, ingest_multiple_pdfs
from vectorstore import (
    get_embeddings,
    build_vectorstore,
    add_documents,
    save_vectorstore,
    load_vectorstore,
    vectorstore_exists,
    get_indexed_sources,
    search,
    VECTORSTORE_DIR,
)


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

load_dotenv()  # reads GEMINI_API_KEY from .env

GEMINI_MODEL    = "gemini-2.5-flash"
TOP_K_CHUNKS    = 5
MAX_HISTORY     = 6     # max conversation turns kept (each = 1 human + 1 ai)
MAX_CHUNK_CHARS = 600   # truncate long chunks in the prompt to stay focused

SYSTEM_PROMPT = textwrap.dedent("""
    You are a Study Assistant that answers questions strictly based on
    the provided PDF document excerpts.

    Rules you must follow:
    1. Only use information from the CONTEXT EXCERPTS provided below.
    2. If the answer is not found in the excerpts, say:
       "I couldn't find this in the provided document. Try rephrasing
       or check a different section."
    3. Always cite the page number(s) your answer came from, like:
       (Source: page 12) or (Sources: pages 4, 17).
    4. Keep answers clear, concise, and plain text.
    5. Do not use markdown formatting such as bold, bullet markers, or headings.
    6. For definitions or concepts, explain them in simple terms first,
       then add detail if needed.
    7. Do not make up facts or use prior training knowledge to fill gaps.
""").strip()


# ─────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────

@dataclass
class RAGResponse:
    """
    Everything returned from a single RAG query.

    Attributes:
        answer            : The final generated answer from Gemini.
        retrieved_docs    : The (Document, score) pairs used to ground the answer.
        question          : The original user question.
        sources           : Deduplicated (filename, page) tuples, sorted by page.
    """
    answer:         str
    retrieved_docs: list[tuple[Document, float]]
    question:       str
    sources:        list[tuple[str, int]] = field(default_factory=list)

    def print_sources(self):
        if not self.sources:
            print("No sources found.")
            return
        print("\n--- Sources used ---")
        for filename, page in self.sources:
            print(f"  * {filename}, page {page}")

    def __repr__(self):
        return (
            f"RAGResponse(question='{self.question[:50]}...', "
            f"chunks_used={len(self.retrieved_docs)}, "
            f"answer_length={len(self.answer)})"
        )


# ─────────────────────────────────────────────
# Prompt helpers
# ─────────────────────────────────────────────

def _format_docs(docs: list[Document]) -> str:
    """
    Format retrieved Documents into a labelled context block for the prompt.

    Each excerpt is labelled with its source file and page number — pulled
    straight from doc.metadata, which ingestion.py attached to every chunk —
    so Gemini can cite them accurately in its answer.
    """
    lines = ["CONTEXT EXCERPTS:", ""]

    for i, doc in enumerate(docs, start=1):
        text = doc.page_content
        if len(text) > MAX_CHUNK_CHARS:
            text = text[:MAX_CHUNK_CHARS] + "..."

        lines.append(
            f"[Excerpt {i} | Source: {doc.metadata['source']}, "
            f"Page {doc.metadata['page']}]"
        )
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def _extract_sources(docs: list[Document]) -> list[tuple[str, int]]:
    """Deduplicate and sort (filename, page) from retrieved documents."""
    seen, sources = set(), []
    for doc in docs:
        key = (doc.metadata["source"], doc.metadata["page"])
        if key not in seen:
            seen.add(key)
            sources.append(key)
    return sorted(sources, key=lambda x: x[1])


# ─────────────────────────────────────────────
# RAG Pipeline
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestrates the full RAG flow: retrieve -> prompt -> generate,
    built on LangChain's LCEL runnables.

    Quick start:
        pipeline = RAGPipeline()
        pipeline.build_index_from_pdf("data/uploaded_pdfs/textbook.pdf")
        response = pipeline.ask("What is osmosis?")
        print(response.answer)
        response.print_sources()

    Subsequent sessions (index already built):
        pipeline = RAGPipeline()
        pipeline.load_index()
        response = pipeline.chat("Explain chapter 3 in simple terms.")
    """

    def __init__(self):
        self._embeddings = get_embeddings()
        self._store       = None   # FAISS, set by build_index_* / load_index
        self._llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=0.2,
            google_api_key=_get_api_key(),
        )

        # One InMemoryChatMessageHistory per "session_id". We only ever use
        # a single session ("default") since this pipeline is single-user,
        # but RunnableWithMessageHistory requires the session-keyed shape.
        self._histories: dict[str, InMemoryChatMessageHistory] = {}

        self._prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ])

        # Base chain: prompt -> llm -> plain string output
        base_chain = self._prompt | self._llm | StrOutputParser()

        # Wrap it so LangChain automatically reads/writes message history
        # for us on every .invoke() call, keyed by session_id.
        self._chain_with_history = RunnableWithMessageHistory(
            base_chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )

    def _get_session_history(self, session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in self._histories:
            self._histories[session_id] = InMemoryChatMessageHistory()
        return self._histories[session_id]

    # ── Index management ─────────────────────────────────────────────────

    def build_index_from_pdf(self, pdf_path: str) -> None:
        """Ingest one PDF, embed all chunks, build and save the FAISS index."""
        print(f"\n[pipeline] Ingesting '{pdf_path}'...")
        documents = ingest_pdf(pdf_path)

        self._store = build_vectorstore(documents, self._embeddings)
        save_vectorstore(self._store)
        print(f"[pipeline] Index ready — {self._store.index.ntotal} vectors.\n")

    def build_index_from_directory(self, pdf_dir: str) -> None:
        """Ingest all PDFs in a folder, embed, build and save the FAISS index."""
        print(f"\n[pipeline] Ingesting all PDFs in '{pdf_dir}'...")
        documents = ingest_multiple_pdfs(pdf_dir)

        self._store = build_vectorstore(documents, self._embeddings)
        save_vectorstore(self._store)
        print(f"[pipeline] Index ready — {self._store.index.ntotal} vectors.\n")

    def add_pdf_to_index(self, pdf_path: str) -> None:
        """Add one new PDF to an already-loaded index (incremental update)."""
        if self._store is None:
            raise RuntimeError(
                "No index loaded. Call load_index() or build_index_from_pdf() first."
            )

        pdf_name = os.path.basename(pdf_path)
        if pdf_name in get_indexed_sources(self._store):
            print(f"[pipeline] '{pdf_name}' is already indexed. Skipping.")
            return

        documents = ingest_pdf(pdf_path)
        add_documents(self._store, documents)
        save_vectorstore(self._store)
        print(f"[pipeline] Done — index now has {self._store.index.ntotal} vectors.")

    def load_index(self) -> None:
        """Load an existing FAISS index from disk."""
        if not vectorstore_exists():
            raise FileNotFoundError(
                "No saved index found. Run build_index_from_pdf() first."
            )
        self._store = load_vectorstore(VECTORSTORE_DIR, self._embeddings)

    # ── Retrieval ────────────────────────────────────────────────────────

    def _retrieve(self, question: str) -> list[tuple[Document, float]]:
        """
        Fetch the top-K most similar chunks to the question.

        The query is embedded internally by LangChain's similarity_search,
        using the SAME embeddings object the store was built with — both
        vectors must live in the same semantic space for similarity to
        be meaningful.
        """
        if self._store is None:
            raise RuntimeError("Index is empty. Load or build the index before querying.")
        return search(self._store, question, top_k=TOP_K_CHUNKS)

    # ── Public API ───────────────────────────────────────────────────────

    def ask(self, question: str) -> RAGResponse:
        """
        Single-turn RAG query — no conversation memory.
        Best for: isolated questions, batch evaluation, testing.
        """
        scored_docs   = self._retrieve(question)
        docs          = [d for d, _ in scored_docs]
        context_block = _format_docs(docs)
        prompt_input  = f"{context_block}\nQUESTION:\n{question}"

        # invoke the base prompt|llm chain directly — no history involved
        chain  = self._prompt.partial(history=[]) | self._llm | StrOutputParser()
        answer = chain.invoke({"input": prompt_input})

        return RAGResponse(
            answer=answer,
            retrieved_docs=scored_docs,
            question=question,
            sources=_extract_sources(docs),
        )

    def chat(self, question: str, session_id: str = "default") -> RAGResponse:
        """
        Multi-turn RAG query with conversation memory.

        Context is retrieved FRESH on every turn based on the current
        question (not from history) — this keeps every answer grounded
        in the document rather than drifting based on prior chat turns.
        The conversation history itself (held by RunnableWithMessageHistory)
        is still passed to Gemini, so it can resolve follow-ups like
        "give me an example" using the prior turn's context.

        Note: MAX_HISTORY is enforced by trimming self._histories[session_id]
        after each turn — LangChain's InMemoryChatMessageHistory keeps
        everything by default, so we cap it manually below.
        """
        scored_docs   = self._retrieve(question)
        docs          = [d for d, _ in scored_docs]
        context_block = _format_docs(docs)
        prompt_input  = f"{context_block}\nQUESTION:\n{question}"

        answer = self._chain_with_history.invoke(
            {"input": prompt_input},
            config={"configurable": {"session_id": session_id}},
        )

        self._trim_history(session_id)

        return RAGResponse(
            answer=answer,
            retrieved_docs=scored_docs,
            question=question,
            sources=_extract_sources(docs),
        )

    def _trim_history(self, session_id: str) -> None:
        """Keep only the most recent MAX_HISTORY turns (human+ai pairs)."""
        history = self._get_session_history(session_id)
        max_messages = MAX_HISTORY * 2
        if len(history.messages) > max_messages:
            history.messages = history.messages[-max_messages:]

    def clear_history(self, session_id: str = "default") -> None:
        """Reset conversation memory. Useful when switching study topics."""
        self._histories[session_id] = InMemoryChatMessageHistory()
        print("[pipeline] Conversation history cleared.")

    def status(self) -> dict:
        """Return pipeline state — useful for debugging or a UI status panel."""
        history = self._histories.get("default")
        return {
            "index_loaded":    self._store is not None,
            "vectors":         self._store.index.ntotal if self._store else 0,
            "indexed_sources": get_indexed_sources(self._store) if self._store else [],
            "history_turns":   len(history.messages) // 2 if history else 0,
            "gemini_model":    GEMINI_MODEL,
            "top_k":           TOP_K_CHUNKS,
        }


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found. "
            "Add it to your .env file: GEMINI_API_KEY=your_key_here"
        )
    return api_key


def create_pipeline(pdf_path: str | None = None) -> RAGPipeline:
    """
    Build or load a RAGPipeline in one call.

    - If a saved index exists on disk  -> loads it (fast path)
    - If not and pdf_path is given     -> ingests the PDF and builds the index
    """
    pipeline = RAGPipeline()

    if vectorstore_exists():
        pipeline.load_index()
    elif pdf_path:
        pipeline.build_index_from_pdf(pdf_path)
    else:
        raise ValueError(
            "No saved index found and no pdf_path provided. "
            "Pass a PDF path to build the index on first run."
        )

    return pipeline


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import json

    print("=== RAG PDF Study Assistant (LangChain) ===\n")

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else None

    try:
        pipeline = create_pipeline(pdf_path)
    except (FileNotFoundError, ValueError, EnvironmentError) as e:
        print(f"[error] {e}")
        print("Usage: python rag_pipeline.py <path_to_pdf>")
        sys.exit(1)

    print("\nPipeline status:")
    print(json.dumps(pipeline.status(), indent=2))

    print("\nEntering chat mode. Commands: 'quit', 'clear', 'status'\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[pipeline] Exiting.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("[pipeline] Goodbye.")
            break
        if question.lower() == "clear":
            pipeline.clear_history()
            continue
        if question.lower() == "status":
            print(json.dumps(pipeline.status(), indent=2))
            continue

        response = pipeline.chat(question)
        print(f"\nAssistant: {response.answer}")
        response.print_sources()
        print()