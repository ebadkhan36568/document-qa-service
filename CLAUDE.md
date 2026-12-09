# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FastAPI-based Document Q&A microservice implementing Retrieval-Augmented Generation (RAG) over local PDF manuals. It combines ChromaDB vector search and BM25 lexical search via Reciprocal Rank Fusion (RRF), queries Groq (`openai/gpt-oss-20b`), and enforces strict `(source, page X)` citation verification.

## Common Commands

- **Run the API server:** `uvicorn main:app --reload`
- **Ingest PDFs into ChromaDB:** `python ingest.py` (reads hardcoded paths from `manuals/` by default)
- **Run test suite:** `pytest`
- **Run a single test:** `pytest -k test_name`

## Architecture & Data Flow

1. **Ingestion (`ingest.py` -> `store_data`):**
   - Extracts text page-by-page using `pypdf.PdfReader` and splits pages exceeding `chunk_size` (600 chars, 105 overlap) via `chunk_text`.
   - Clears and repopulates the persistent ChromaDB collection (`path="chromadb"`, collection `"document-qa-service"`).
   - Builds an in-memory `BM25Okapi` index (`bm_25`) and populates module-level lists (`global_ids`, `global_chunks`, `global_chunks_metas`).
   - On module import, `load_everything()` hydrates `global_*` and `bm_25` from existing ChromaDB data.

2. **Request Handling (`main.py` -> `POST /ask`):**
   - HTTP middleware (`check_time`) measures request duration, attaches `X-Process-Time-Ms`, and logs to `requests.log`.
   - Validates payload against `models.Question` (`question` 10–1000 chars, `min_score > 0`, `top_k` 1–9).
   - Checks `ingest.global_chunks`; raises `models.NoChunks` (`503`) if empty.
   - Calls `ingest.answer(question, top_k, min_score)` and schedules `storage.log_question` as a FastAPI `BackgroundTask` writing to `events.log`.

3. **Retrieval & Verification (`ingest.py` -> `answer`):**
   - `hybrid_search` queries `semantic_search` (ChromaDB) and `keyword_search` (BM25), then merges rankings with `reciprocal_rank_fusion(..., k=60)`.
   - `score_threshold` checks whether the top RRF score meets `min_score_threshold`. If below, returns `REFUSAL_MSG` without calling the LLM.
   - `build_prompt` wraps retrieved chunks in `<context>` tags and instructs the model to cite facts as `(source, page N)`.
   - `verify_citations` parses `(source, page N)` citations via regex and rejects the entire response (returning `REFUSAL_MSG`) if any citation does not match the retrieved metadata or if no citations are present.

## Coding Conventions & Gotchas

- **Strict Grounding:** Never bypass `verify_citations` or alter `REFUSAL_MSG` (`"I don't know based on the provided documents."`) without updating prompt instructions and tests together.
- **Groq SDK Exceptions:** Catch `groq.APIConnectionError` and `groq.APIStatusError` inside `ingest.py` and re-raise as `models.ConnectionError` / `models.StatusError` so `main.py` exception handlers return proper HTTP status codes (`503` / `504`).
- **Environment:** Requires `GROQ_API_KEY` in `.env` (loaded via `python-dotenv` at import time in `ingest.py`).
- **Git Hygiene:** Ensure `.env`, `chromadb/`, `*.log`, and `__pycache__/` are listed in `.gitignore` before committing.