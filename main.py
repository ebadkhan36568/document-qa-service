import ingest
import models
import storage
import time, datetime
from fastapi.responses import JSONResponse
from fastapi import FastAPI, Request, Response, BackgroundTasks
app = FastAPI()


@app.get("/")
def home() -> dict:
    return {"message": "Document Q&A Service"}
@app.middleware("http")
async def check_time(request: Request, call_next) -> Response:
    start_time = time.perf_counter()
    response = None
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        process_time = (time.perf_counter() - start_time) * 1000
        if response is not None:
            response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
        storage.log_requests(
            f"Method: {request.method} | "
            f"Path: {request.url.path} | "
            f"Status: {status_code} | "
            f"Time: {process_time:.2f}"
        )

@app.post("/ask", response_model=models.QuestionResponse)
async def ask_question(question: models.Question, background_tasks: BackgroundTasks) -> dict:
    if not ingest.global_chunks:
        raise models.NoChunks
    start_time = time.perf_counter()
    result, sources, pages = await ingest.answer(question.question, question.top_k, question.min_score)
    latency_ms = (time.perf_counter() - start_time) * 1000
    background_tasks.add_task(
        storage.log_question,
        f"Asked question: {question.question} at {datetime.datetime.now()}",
    )
    return {
        "sources": sources,
        "pages": pages,
        "snippet": result["answer"],
        "latency_ms": round(latency_ms, 2)
    }
@app.exception_handler(models.NoChunks)
def no_chunks(request: Request, exc: models.NoChunks):
    return JSONResponse(
        status_code=503,
        content={"message": "NO_DOCUMENTS_INDEXED"}
    )
@app.exception_handler(models.ConnectionError)
def response_failed(request: Request, exc: models.ConnectionError):
    return JSONResponse(
        status_code=503,
        content={"message": "Unable to connect to the AI service."}
    )
@app.exception_handler(models.StatusError)
def status_error(request: Request, exc: models.StatusError):
    return JSONResponse(
        status_code=504,
        content={"message": f"AI service request failed: {exc.code}"}
    )
