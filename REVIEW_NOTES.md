### `REVIEW_NOTES.md`

```markdown
# Code Review Notes

Summary of current architecture strengths, known bugs/edge cases, and recommended improvements prior to production deployment.

## What Works Well
- **Anti-Hallucination Guardrails:** Strict system framing (`<context>` treated as data), `temperature=0`, and post-generation regex citation checks (`verify_citations`) prevent unsupported answers from leaking through.
- **Hybrid Search + RRF:** Combining dense embeddings (`ChromaDB`) with sparse keyword matching (`BM25Okapi`) handles both conceptual queries and exact part/error codes well.
- **Clean Error Mapping:** Custom domain exceptions (`NoChunks`, `ConnectionError`, `StatusError`) map cleanly to HTTP `503`/`504` responses via FastAPI exception handlers.

## Known Bugs & Issues to Fix

1. **`async`/`await` Mismatch in `main.py` (`ask_question`)**
   - `main.py` calls `await ingest.answer(...)`, but `def answer(...)` in `ingest.py` is synchronous and returns a `tuple`, not a coroutine. Calling `POST /ask` with indexed chunks will raise a `TypeError: object tuple can't be used in 'await' expression`.
   - **Fix:** Either make `answer()` and `llm_function()` `async` (using `AsyncGroq`), or define `ask_question` as a synchronous `def` endpoint so FastAPI runs it in a threadpool.

2. **Undefined Methods in `ingest.py` (`load_everything`)**
   - `load_everything()` calls `storage.load_orders()` and `storage.load_technicians()`, neither of which exists in `storage.py`. If the `chromadb` directory already contains data on startup, importing `ingest` will crash with an `AttributeError`.
   - **Fix:** Remove those unused calls from `load_everything()`.

3. **Outdated Tests in `test_main.py`**
   - `models.Question` requires `min_score` (`Field(..., gt=0)`), so `test_no_documents_indexed_error` will fail with `422` instead of `503` unless `"min_score"` is included in the test payload.
   - `test_bad_request_length` also omits `min_score` (it still passes with `422`, though for missing field + string length combined).

4. **RRF Score Scale vs. `min_score` Validation**
   - RRF scores (`1 / (60 + rank)`) are very small (`~0.016` to `0.032`). Users passing intuitive thresholds like `0.5` or `0.7` will silently trigger refusals on every query.
   - **Fix:** Document the RRF score range clearly or normalize RRF scores to `[0, 1]` before comparing against `min_score`.

5. **Metadata Memory Bloat in `ingest.py`**
   - `global_chunks_metas` stores `"text": text` (the entire page text) inside every chunk's metadata dictionary, duplicating full-page strings across multiple chunks.
   - **Fix:** Store only `{"source": file_name, "page": page_num}` in metadata since the chunk text is already stored in `documents`.

6. **Thread Safety & Concurrency**
   - `storage.py` opens and appends to `events.log` and `requests.log` without locks or rotation, and `ingest.py` relies on module-level mutable globals (`global_chunks`, `bm_25`). Consider Python's `logging` module with `RotatingFileHandler` and encapsulating retriever state in a class.