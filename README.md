# PDF Study Assistant v1

PDF Study Assistant v1 is a FastAPI-based study tool that lets a user upload a PDF, build a searchable knowledge index from it, and ask questions that are answered using retrieved passages from the document. The assistant is designed around a Retrieval-Augmented Generation (RAG) flow, so answers are grounded in PDF excerpts and include page-level sources.

This first version focuses on the core end-to-end experience:

- Upload a PDF from the browser.
- Extract readable text page by page.
- Clean and split the text into chunks.
- Embed chunks into a FAISS vector index.
- Retrieve the most relevant chunks for each question.
- Ask Gemini to answer only from the retrieved context.
- Return the answer with cited PDF pages.

## Tech Stack

- FastAPI for the backend API and web server.
- Jinja2 templates for the main web page.
- PyMuPDF for PDF text extraction.
- LangChain for document objects, chunking, prompts, message history, and RAG orchestration.
- HuggingFace sentence-transformers for local text embeddings.
- FAISS for vector similarity search.
- Gemini through `langchain-google-genai` for final answer generation.
- pytest and FastAPI TestClient for basic backend testing.
- Docker for containerized local deployment.

## Project Flow

1. The user opens the web page and uploads a PDF.
2. The backend saves the file under `data/uploads/`.
3. `RAGPipeline` starts the indexing process.
4. `ingestion.py` reads the PDF page by page using PyMuPDF.
5. Extracted text is cleaned by fixing ligatures, joining hyphenated line breaks, and normalizing whitespace.
6. Each page is split into overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`.
7. Each chunk is stored as a LangChain `Document` with metadata such as source filename, page number, and chunk index.
8. `vectorstore.py` embeds the chunks with `sentence-transformers/all-MiniLM-L6-v2`.
9. A FAISS index is built and saved under `vectorstore/faiss_index/`.
10. When the user asks a question, the question is embedded and compared against the FAISS index.
11. The top matching chunks are formatted as context excerpts.
12. Gemini receives the question, conversation history, and retrieved context.
13. The response is returned to the UI with source pages.

## Techniques Used

### Page-Level Ingestion

The PDF is processed page by page instead of loading the entire document into memory. This keeps memory usage more stable for large PDFs and preserves page numbers for citations.

### Text Cleaning

The ingestion step cleans common PDF extraction issues, including ligatures, broken hyphenated words, repeated whitespace, and excessive blank lines.

### Fixed-Size Overlapping Chunking

Version 1 uses fixed character-based chunks:

- Chunk size: `800` characters
- Chunk overlap: `150` characters

Overlap helps preserve context across chunk boundaries, which improves retrieval quality for questions that depend on nearby sentences.

### Semantic Search

Chunks are embedded using `sentence-transformers/all-MiniLM-L6-v2`, then stored in FAISS. Queries are matched against the vector index using similarity search.

### RAG Answer Generation

The LLM does not answer directly from general knowledge. It receives only the retrieved PDF excerpts and is instructed to answer strictly from that context. The prompt also requires page citations and a fallback message when the answer is not found.

### Conversation Memory

The chat path keeps a short in-memory conversation history. Retrieval still happens fresh on every question, while history helps with follow-up questions.

## API Overview

- `GET /` renders the main UI.
- `GET /health` returns a simple health check.
- `POST /api/upload` accepts a PDF file, indexes it, and stores the active pipeline in app state.
- `POST /api/query` accepts a question and returns an answer, sources, and pipeline status.
- `GET /api/status` returns whether an index is currently loaded.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file with your Gemini API key:

```env
GEMINI_API_KEY=your_key_here
```

Run the app:

```bash
uvicorn app:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

Run tests:

```bash
pytest
```

## Docker

The project includes a `Dockerfile` for running the FastAPI app in a container. The image uses Python 3.11 slim, installs the ML/vector dependencies, copies the project files, and starts Uvicorn on port `8000`.

Build the image:

```bash
docker build -t pdf-study-assistant:v1 .
```

Run the container with your `.env` file:

```bash
docker run --env-file .env -p 8000:8000 pdf-study-assistant:v1
```

Then open:

```text
http://127.0.0.1:8000
```

To keep uploaded PDFs and FAISS indexes after the container stops, mount local folders as volumes:

```bash
docker run --env-file .env -p 8000:8000 -v "${PWD}/data/uploads:/app/data/uploads" -v "${PWD}/vectorstore/faiss_index:/app/vectorstore/faiss_index" pdf-study-assistant:v1
```

The `.dockerignore` file excludes the virtual environment, Python caches, `.env`, uploaded PDFs, and generated vector indexes from the Docker build context.

## Project Structure

```text
PDF_Study_Assistant/
|-- .dockerignore
|-- app.py
|-- config.py
|-- Dockerfile
|-- requirements.txt
|-- README.md
|-- data/
|   `-- uploads/
|-- src/
|   |-- ingestion.py
|   |-- rag_pipeline.py
|   `-- vectorstore.py
|-- static/
|   `-- app.js
|-- templates/
|   `-- index.html
|-- tests/
|   `-- test_app.py
`-- vectorstore/
    `-- faiss_index/
```

### Important Files

- `app.py`: FastAPI app, upload endpoint, query endpoint, and UI routing.
- `Dockerfile`: Container definition for running the app with Uvicorn.
- `.dockerignore`: Keeps local secrets, caches, uploads, and generated indexes out of Docker builds.
- `src/ingestion.py`: PDF extraction, text cleaning, and chunk creation.
- `src/vectorstore.py`: Embedding model setup, FAISS build/load/save/search helpers.
- `src/rag_pipeline.py`: Main RAG orchestration, prompt formatting, retrieval, chat, and citations.
- `templates/index.html`: Browser interface for uploading PDFs and asking questions.
- `static/app.js`: Frontend request handling for upload and query actions.
- `tests/test_app.py`: Basic health endpoint test.

## Current Limitations in Version 1

Version 1 proves the basic RAG workflow, but it still has several known limitations:

- No evaluation dataset yet, so quality improvements are hard to measure.
- No OCR fallback, so scanned PDFs may fail if text cannot be extracted.
- Chunking is fixed-size and does not yet understand headings, paragraphs, or page structure.
- Retrieval is similarity-only, which can miss useful chunks that do not appear in the top results.
- There is no reranking step to choose the best chunks from a larger candidate set.
- The final answer depends heavily on whatever context retrieval returns.

## Improvement Plan for Version 1

Based on the provided improvement image, the next work should improve v1 in this priority order:

1. Add evaluation first: create 20-50 test questions with expected source pages to measure whether the system gets better or worse.
2. Add OCR fallback for scanned PDFs where normal text extraction returns little or no usable text.
3. Replace fixed chunking with smarter chunking by page, heading, and paragraph.
4. Improve retrieval with hybrid search, query expansion, and a larger `top_k`.
5. Add reranking: retrieve a larger set, such as top 20, then keep the best 5.
6. Improve answer safety with confidence thresholds, source checking, and better fallback behavior.

This project should continue from PDF Study Assistant v1 by improving the weaknesses above before adding larger features.
