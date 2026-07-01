# Document Intelligence API

A **production-grade** Retrieval-Augmented Generation (RAG) API — upload documents (PDF, TXT, MD) or paste text, then ask questions in natural language. Powered by **ChromaDB** for vector search and **Ollama** for local LLM inference. **Zero external API keys required.**

![CI](https://img.shields.io/github/actions/workflow/status/amori27/document-intelligence-api/ci.yml?branch=main&style=flat-square&label=CI)
![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker)
![Tests](https://img.shields.io/badge/Tests-40%2B-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## Features

| Feature | Description |
|---|---|
| **Upload Documents** | PDF, TXT, MD — or paste text directly |
| **Intelligent Chunking** | Semantic-aware text splitting with configurable overlap |
| **Vector Search** | Sentence embeddings (all-MiniLM-L6-v2) via ChromaDB |
| **RAG Q&A** | Retrieve relevant chunks + generate answers via local LLM |
| **Document Management** | List, query by ID, delete indexed documents |
| **Fully Offline** | No API keys, no data leaves your server |

---

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/)
- At least 4 GB RAM (for the local LLM)

### Run

```bash
git clone https://github.com/amori27/document-intelligence-api.git
cd document-intelligence-api

# Start everything (Ollama + ChromaDB + API)
docker compose up --build

# On first run, pull the LLM model:
docker exec doc-intel-ollama ollama pull llama3.2:3b
```

The API will be available at **http://localhost:8000**. Interactive docs at **http://localhost:8000/docs**.

---

## API Reference

Base URL: `http://localhost:8000`

### `POST /documents/upload` — Upload a file

Upload a PDF, TXT, or MD file to index.

**Request:** multipart/form-data with a `file` field.

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@report.pdf"
```

**Response:**
```json
{
  "document": {
    "id": "a1b2c3d4e5f6",
    "filename": "report.pdf",
    "content_type": "pdf",
    "chunk_count": 12,
    "char_count": 8450,
    "created_at": "2025-01-15T10:30:00+00:00"
  },
  "message": "Document indexed successfully with 12 chunks."
}
```

---

### `POST /documents/index` — Index text directly

Paste text content without a file.

**Request:**
```json
{
  "text": "Artificial intelligence is transforming healthcare. AI helps doctors diagnose diseases faster and more accurately.",
  "filename": "ai-notes.txt"
}
```

**Response:** Same shape as upload.

---

### `GET /documents` — List all documents

```bash
curl http://localhost:8000/documents
```

**Response:**
```json
{
  "documents": [
    {
      "id": "a1b2c3d4e5f6",
      "filename": "report.pdf",
      "content_type": "pdf",
      "chunk_count": 12,
      "char_count": 8450,
      "created_at": "2025-01-15T10:30:00+00:00"
    }
  ],
  "total": 1
}
```

---

### `DELETE /documents/{id}` — Delete a document

```bash
curl -X DELETE http://localhost:8000/documents/a1b2c3d4e5f6
```

**Response:**
```json
{
  "message": "Deleted 12 chunks for document 'a1b2c3d4e5f6'.",
  "deleted_doc_id": "a1b2c3d4e5f6"
}
```

---

### `POST /query` — Ask a question (RAG)

Retrieve relevant document chunks and generate an answer.

**Request:**
```json
{
  "question": "What does AI do in healthcare?",
  "n_results": 5,
  "doc_id": null
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `question` | string | — | Your question (1–10 000 chars) |
| `n_results` | int | `5` | Number of chunks to retrieve (1–50) |
| `doc_id` | string or null | `null` | Scope to a single document |

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does AI do in healthcare?"}'
```

**Response:**
```json
{
  "question": "What does AI do in healthcare?",
  "answer": "Based on the provided documents, AI helps in healthcare by enabling faster and more accurate diagnosis of diseases. Machine learning models analyze medical imaging data, patient records, and genomic information to assist doctors in identifying conditions earlier than traditional methods.",
  "sources": [
    {
      "id": "a1b2c3d4e5f6:chunk:0",
      "text": "Artificial intelligence is transforming healthcare...",
      "score": 0.8942,
      "metadata": {
        "doc_id": "a1b2c3d4e5f6",
        "filename": "report.pdf",
        "chunk_index": 0
      }
    }
  ],
  "total_chunks_retrieved": 3
}
```

---

### `GET /health` — Health check

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "service": "Document Intelligence API",
  "version": "1.0.0",
  "ollama_connected": true,
  "vector_store": "chromadb",
  "total_documents": 3,
  "total_chunks": 28
}
```

---

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌──────────────┐
│  Client     │────▶│  FastAPI API     │────▶│  ChromaDB    │
│  (curl/UI)  │     │  (RAG Pipeline)  │     │  (Vectors)   │
└─────────────┘     └──────┬───────────┘     └──────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Ollama      │
                    │  (Local LLM) │
                    └──────────────┘
```

1. **Ingestion**: Documents are parsed, chunked (1000 chars, 200 overlap), and embedded via `all-MiniLM-L6-v2`
2. **Storage**: Embeddings and metadata stored in persistent ChromaDB
3. **Retrieval**: User question is embedded → vector search returns top-k most similar chunks
4. **Generation**: Retrieved chunks + question are sent to Ollama LLM for answer synthesis

---

## Real-World Use Cases

### 1. Internal Knowledge Base

Upload company policies, runbooks, and documentation. Employees can ask natural-language questions instead of searching through files.

```bash
curl -X POST http://localhost:8000/documents/upload -F "file=@onboarding-guide.pdf"
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the PTO policy?"}'
```

### 2. Research Paper Analysis

Upload a batch of research papers (PDF). Query across all of them to find relevant findings.

### 3. Legal Document Review

Upload contracts and legal documents. Ask about specific clauses, obligations, or dates.

### 4. Code Documentation Assistant

Upload README files, API docs, and architecture documents. Ask technical questions about the codebase.

### 5. Personal Meeting Notes

Paste meeting transcripts. Ask "What were the action items from last week's meeting?"

---

## Project Structure

```
document-intelligence-api/
├── app/
│   ├── main.py              # FastAPI app with all routes
│   ├── models.py            # Pydantic v2 request/response schemas
│   ├── core/
│   │   └── config.py        # Settings via pydantic-settings
│   └── services/
│       ├── ingestion.py     # Document parsing + semantic chunking
│       ├── vectorstore.py   # ChromaDB CRUD operations
│       ├── retriever.py     # Vector search + context formatting
│       └── generator.py     # Ollama LLM interaction
├── tests/
│   ├── test_ingestion.py
│   ├── test_vectorstore.py
│   ├── test_retriever.py
│   ├── test_generator.py
│   └── test_api.py          # Full API integration tests
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Tech Stack

| Technology | Purpose |
|---|---|
| **Python 3.12** | Runtime |
| **FastAPI** | Web framework with automatic OpenAPI docs |
| **Pydantic v2** | Request/response validation and settings |
| **ChromaDB** | Vector database (persistent, embedded) |
| **ChromaDB built-in** | ONNX-based text embeddings (all-MiniLM-L6-v2) |
| **Ollama** | Local LLM inference |
| **PyMuPDF** | PDF text extraction |
| **pytest + httpx** | Async integration and unit tests |
| **Ruff** | Linting and formatting |
| **Docker Compose** | Orchestrated deployment |

---

## Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run tests (Ollama-dependent tests are excluded)
pytest tests/ -v --tb=short

# Run all tests including Ollama integration
pytest tests/ -v --tb=short -m ""

# Lint
ruff check app/ tests/

# Auto-fix
ruff check --fix app/ tests/

# Run with hot reload (requires ChromaDB and Ollama running separately)
uvicorn app.main:app --reload
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DOC_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `DOC_OLLAMA_MODEL` | `llama3.2:3b` | Ollama model name |
| `DOC_CHROMA_PERSIST_DIR` | `/data/chromadb` | ChromaDB persistence directory |
| `DOC_EMBEDDING_MODEL` | `default` | Embedding model (Chromadb built-in) |
| `DOC_CHUNK_SIZE` | `1000` | Characters per chunk |
| `DOC_CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `DOC_MAX_DOCUMENT_SIZE_MB` | `10` | Max upload size |
| `DOC_DEBUG` | `false` | Enable debug mode |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Author

**Amir Asaad** — AI / Python Engineer

- amirasaadprog@gmail.com
- [LinkedIn](https://www.linkedin.com/in/amirasaad-ai)
- [GitHub](https://github.com/amori27)
