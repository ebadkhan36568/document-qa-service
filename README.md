# Document Q&A Service

A Retrieval-Augmented Generation (RAG) REST API built with FastAPI that answers questions strictly grounded in indexed PDF manuals using hybrid search (ChromaDB vector search + BM25 keyword search) with Reciprocal Rank Fusion (RRF) and strict citation verification.

## Features

- **Hybrid Retrieval:** Combines semantic search (`chromadb`) and lexical search (`rank_bm25`) merged via Reciprocal Rank Fusion (`k=60`).
- **Grounded Generation & Citation Verification:** Queries Groq (`openai/gpt-oss-20b`) at `temperature=0` and enforces regex-based citation verification `(filename.pdf, page X)` against retrieved context chunks.
- **Score Thresholding:** Rejects low-confidence retrievals before calling the LLM to reduce hallucinations and unnecessary API calls.
- **Request & Question Telemetry:** Logs HTTP latency (`X-Process-Time-Ms` header + `requests.log`) via middleware and logs incoming queries asynchronously to `events.log`.

## Project Structure

```text
├── main.py          # FastAPI application, middleware, routes, and exception handlers
├── ingest.py        # PDF parsing, chunking, ChromaDB/BM25 indexing, hybrid search, and LLM QA pipeline
├── models.py        # Pydantic request/response schemas and custom exceptions
├── storage.py       # File-based logging helpers (requests.log, events.log)
└── test_main.py     # Pytest suite using FastAPI TestClient