"""
FastAPI wrapper around the LangGraph policy Q&A workflow.

Install:
    pip install fastapi uvicorn

Run (from the folder containing main.py, rag_graph.py and api.py):
    uvicorn api:app --reload

Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main import (
    build_vectorstore,
    load_embedding_model,
    load_pdf,
    split_documents,
)
from rag_graph import build_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("policy_api")

resources = {}  # holds the compiled graph, built once at startup


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: build the index and the graph
    documents = load_pdf()
    chunks = split_documents(documents)
    embedding_model = load_embedding_model()
    vectorstore = build_vectorstore(chunks, embedding_model)
    resources["graph"] = build_graph(vectorstore)
    logger.info("Graph ready")
    yield
    resources.clear()


app = FastAPI(title="Policy Q&A API", version="0.1.0", lifespan=lifespan)


# ------------------------------------------------------------- SCHEMAS
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class AskResponse(BaseModel):
    answer: str
    pages: list[int]
    attempts: int
    latency_ms: int


# ----------------------------------------------------------- ENDPOINTS
@app.get("/health")
def health():
    return {"status": "ok", "ready": "graph" in resources}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    graph = resources.get("graph")
    if graph is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    start = time.perf_counter()
    try:
        result = graph.invoke({"question": request.question, "attempts": 0})
    except Exception:
        logger.exception("Graph failed for question: %s", request.question)
        raise HTTPException(status_code=500, detail="Could not generate an answer")

    pages = sorted({d.metadata.get("page", 0) + 1 for d in result.get("docs", [])})
    latency_ms = int((time.perf_counter() - start) * 1000)

    logger.info(
        "question=%r attempts=%s latency_ms=%s",
        request.question,
        result.get("attempts"),
        latency_ms,
    )
    return AskResponse(
        answer=result["answer"],
        pages=pages,
        attempts=result.get("attempts", 0),
        latency_ms=latency_ms,
    )