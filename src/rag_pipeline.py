"""
rag_pipeline.py — Full RAG orchestration for the PDF Study Assistant.

Uses the NEW google-genai SDK (google-genai >= 1.0.0).
The old google.generativeai package is deprecated — do not use it.

This module connects every component:
  ingestion.py   → DocumentChunk
  embedder.py    → Embedder (embed_text, embed_chunks)
  vectorstore.py → VectorStore (build, save, load, search)
  Gemini API     → google.genai.Client → generate answer

Two query modes:
  1. ask(question)  — single-turn, no memory, best for one-off questions
  2. chat(question) — multi-turn, conversation history kept in memory
"""

import os
import textwrap
from dataclasses import dataclass, field
from dotenv import load_dotenv

import google.genai as genai
from google.genai import types

from ingestion import DocumentChunk, ingest_pdf, ingest_multiple_pdfs
from embedder import Embedder
from vectorstore import VectorStore, SearchResult


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

load_dotenv()  # reads GEMINI_API_KEY from .env

GEMINI_MODEL    = "gemini-2.5-flash"
TOP_K_CHUNKS    = 5     # chunks retrieved per query
MAX_HISTORY     = 6     # max conversation turns kept (each = 1 user + 1 model)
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
    4. Keep answers clear, structured, and concise.
    5. For definitions or concepts, explain them in simple terms first,
       then add detail if needed.
    6. Do not make up facts or use prior training knowledge to fill gaps.
""").strip()


# ─────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────

@dataclass
class RAGResponse:
    """
    Everything returned from a single RAG query.

    Attributes:
        answer          : The final generated answer from Gemini.
        retrieved_chunks: The top-K chunks used to ground the answer.
        question        : The original user question.
        sources         : Deduplicated (filename, page_number) tuples, sorted by page.
    """
    answer:           str
    retrieved_chunks: list[SearchResult]
    question:         str
    sources:          list[tuple[str, int]] = field(default_factory=list)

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
            f"chunks_used={len(self.retrieved_chunks)}, "
            f"answer_length={len(self.answer)})"
        )


# ─────────────────────────────────────────────
# Gemini client setup (new google-genai SDK)
# ─────────────────────────────────────────────

def _init_gemini_client() -> genai.Client:
    """
    Initialize the new google-genai Client.

    The new SDK uses genai.Client(api_key=...) instead of
    genai.configure() + GenerativeModel(). The Client object is
    stateless and safe to reuse across all requests.

    Raises:
        EnvironmentError: If GEMINI_API_KEY is missing from .env
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found. "
            "Add it to your .env file: GEMINI_API_KEY=your_key_here"
        )
    return genai.Client(api_key=api_key)


# ─────────────────────────────────────────────
# Prompt builders
# ─────────────────────────────────────────────

def _build_context_block(results: list[SearchResult]) -> str:
    """
    Format retrieved chunks into a labelled context block for the prompt.

    Each excerpt is labelled with its source file and page number so
    Gemini can cite them accurately in its answer.
    """
    lines = ["CONTEXT EXCERPTS:", ""]

    for i, result in enumerate(results, start=1):
        chunk = result.chunk
        text  = chunk.text

        if len(text) > MAX_CHUNK_CHARS:
            text = text[:MAX_CHUNK_CHARS] + "..."

        lines.append(
            f"[Excerpt {i} | Source: {chunk.source}, Page {chunk.page_number}]"
        )
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def _build_prompt(question: str, context_block: str) -> str:
    """
    Assemble the final user prompt: context on top, question at the bottom.

    Why question at the bottom:
      LLMs attend more strongly to recent content. Placing the question
      right before the model's turn keeps it in focus while the context
      block anchors factual grounding above it.
    """
    return f"{context_block}\nQUESTION:\n{question}"


def _extract_sources(results: list[SearchResult]) -> list[tuple[str, int]]:
    """Deduplicate and sort (filename, page_number) from retrieved chunks."""
    seen    = set()
    sources = []
    for result in results:
        key = (result.chunk.source, result.chunk.page_number)
        if key not in seen:
            seen.add(key)
            sources.append(key)
    return sorted(sources, key=lambda x: x[1])


# ─────────────────────────────────────────────
# RAG Pipeline
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestrates the full RAG flow: retrieve -> prompt -> generate.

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
        self._embedder:    Embedder    = Embedder()
        self._vectorstore: VectorStore = VectorStore()
        self._client:      genai.Client = _init_gemini_client()

        # Conversation history stored as google.genai Content objects.
        # Each Content has a role ("user" or "model") and a list of Parts.
        self._history: list[types.Content] = []

    # ── Index management ─────────────────────────────────────────────────

    def build_index_from_pdf(self, pdf_path: str) -> None:
        """Ingest one PDF, embed all chunks, build and save the FAISS index."""
        print(f"\n[pipeline] Ingesting '{pdf_path}'...")
        chunks = ingest_pdf(pdf_path)

        print(f"[pipeline] Embedding {len(chunks)} chunks...")
        embeddings = self._embedder.embed_chunks(chunks)

        print("[pipeline] Building FAISS index...")
        self._vectorstore.build(chunks, embeddings)
        self._vectorstore.save()
        print(f"[pipeline] Index ready — {self._vectorstore.size} vectors.\n")

    def build_index_from_directory(self, pdf_dir: str) -> None:
        """Ingest all PDFs in a folder, embed, build and save the FAISS index."""
        print(f"\n[pipeline] Ingesting all PDFs in '{pdf_dir}'...")
        chunks = ingest_multiple_pdfs(pdf_dir)

        print(f"[pipeline] Embedding {len(chunks)} chunks...")
        embeddings = self._embedder.embed_chunks(chunks)

        print("[pipeline] Building FAISS index...")
        self._vectorstore.build(chunks, embeddings)
        self._vectorstore.save()
        print(f"[pipeline] Index ready — {self._vectorstore.size} vectors.\n")

    def add_pdf_to_index(self, pdf_path: str) -> None:
        """
        Add one new PDF to an already-loaded index (incremental update).
        Skips re-embedding documents already in the index.
        """
        if self._vectorstore.is_empty:
            raise RuntimeError(
                "No index loaded. Call load_index() or build_index_from_pdf() first."
            )
        pdf_name = pdf_path.split("/")[-1].split("\\")[-1]
        if self._vectorstore.is_source_indexed(pdf_name):
            print(f"[pipeline] '{pdf_name}' is already indexed. Skipping.")
            return

        print(f"[pipeline] Adding '{pdf_name}' to existing index...")
        chunks     = ingest_pdf(pdf_path)
        embeddings = self._embedder.embed_chunks(chunks)
        self._vectorstore.add(chunks, embeddings)
        self._vectorstore.save()
        print(f"[pipeline] Done — index now has {self._vectorstore.size} vectors.")

    def load_index(self) -> None:
        """
        Load an existing FAISS index from disk.
        Call this at the start of every session after the first build.
        """
        if not self._vectorstore.exists():
            raise FileNotFoundError(
                "No saved index found. "
                "Run build_index_from_pdf() first to create one."
            )
        self._vectorstore.load()
        print(f"[pipeline] Index loaded — {self._vectorstore.size} vectors.")

    # ── Retrieval ────────────────────────────────────────────────────────

    def _retrieve(self, question: str) -> list[SearchResult]:
        """
        Embed the question and fetch the top-K most similar chunks.

        The query must be embedded with the same model used for the chunks —
        both vectors must live in the same semantic space for FAISS similarity
        to be meaningful.
        """
        query_vector = self._embedder.embed_text(question)
        return self._vectorstore.search(query_vector, top_k=TOP_K_CHUNKS)

    # ── Generation (new google-genai SDK) ────────────────────────────────

    def _generate(
        self,
        prompt:  str,
        history: list[types.Content],
    ) -> str:
        """
        Send a prompt to Gemini and return the response text.

        New SDK pattern:
          client.chats.create(model=..., config=..., history=[...])
          chat.send_message(prompt)

        The GenerateContentConfig carries:
          - system_instruction : injected once, not in history
          - temperature        : 0.2 keeps answers factual and consistent

        Why we cap history at MAX_HISTORY * 2:
          Each Content object (user + model pair) adds tokens. Capping
          at 6 turns keeps overhead under ~2,000 tokens per request.
        """
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
        )

        # Cap history to avoid bloating the context window
        capped_history = history[-(MAX_HISTORY * 2):]

        chat = self._client.chats.create(
            model=GEMINI_MODEL,
            config=config,
            history=capped_history,
        )

        response = chat.send_message(prompt)
        return response.text

    # ── Public API ───────────────────────────────────────────────────────

    def ask(self, question: str) -> RAGResponse:
        """
        Single-turn RAG query — no conversation memory.

        Best for: isolated questions, batch evaluation, testing.

        Flow:
            question
              -> embed_text()
              -> FAISS search (top-K chunks)
              -> build context block + prompt
              -> Gemini (no history)
              -> RAGResponse
        """
        if self._vectorstore.is_empty:
            raise RuntimeError(
                "Index is empty. Load or build the index before querying."
            )

        results       = self._retrieve(question)
        context_block = _build_context_block(results)
        prompt        = _build_prompt(question, context_block)
        answer        = self._generate(prompt, history=[])
        sources       = _extract_sources(results)

        return RAGResponse(
            answer=answer,
            retrieved_chunks=results,
            question=question,
            sources=sources,
        )

    def chat(self, question: str) -> RAGResponse:
        """
        Multi-turn RAG query with conversation memory.

        Best for: interactive study sessions where follow-up
        questions should reference previous answers.

        Context is retrieved FRESH on every turn based on the current
        question — it is not pulled from history. This ensures every
        answer is grounded in the document, not just the conversation.

        History stores the full prompt (context + question) as the
        user turn so Gemini can reference page excerpts in follow-ups.
        """
        if self._vectorstore.is_empty:
            raise RuntimeError(
                "Index is empty. Load or build the index before querying."
            )

        # Fresh retrieval every turn
        results       = self._retrieve(question)
        context_block = _build_context_block(results)
        prompt        = _build_prompt(question, context_block)

        # Generate with existing history
        answer = self._generate(prompt, history=self._history)

        # Append this turn to history using new SDK Content/Part types
        self._history.append(
            types.Content(role="user",  parts=[types.Part(text=prompt)])
        )
        self._history.append(
            types.Content(role="model", parts=[types.Part(text=answer)])
        )

        sources = _extract_sources(results)

        return RAGResponse(
            answer=answer,
            retrieved_chunks=results,
            question=question,
            sources=sources,
        )

    def clear_history(self) -> None:
        """Reset conversation memory. Useful when switching study topics."""
        self._history = []
        print("[pipeline] Conversation history cleared.")

    def status(self) -> dict:
        """Return pipeline state — useful for debugging or a UI status panel."""
        return {
            "index_loaded":    not self._vectorstore.is_empty,
            "vectors":         self._vectorstore.size,
            "indexed_sources": self._vectorstore.get_indexed_sources(),
            "history_turns":   len(self._history) // 2,
            "gemini_model":    GEMINI_MODEL,
            "top_k":           TOP_K_CHUNKS,
        }


# ─────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────

def create_pipeline(pdf_path: str | None = None) -> RAGPipeline:
    """
    Build or load a RAGPipeline in one call.

    - If a saved index exists on disk  -> loads it (fast path, ~1 second)
    - If not and pdf_path is given     -> ingests the PDF and builds the index

    Usage:
        # First run
        pipeline = create_pipeline("data/uploaded_pdfs/textbook.pdf")

        # All subsequent runs (index already built)
        pipeline = create_pipeline()

        response = pipeline.ask("Define entropy.")
    """
    pipeline = RAGPipeline()

    if pipeline._vectorstore.exists():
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

    print("=== RAG PDF Study Assistant ===\n")

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else None

    try:
        pipeline = create_pipeline(pdf_path)
    except (FileNotFoundError, ValueError) as e:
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