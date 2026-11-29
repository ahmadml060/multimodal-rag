import os
import time
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from search_core import client, COLLECTION_NAME, ranked_candidates

app = FastAPI(title="Multimodal RAG Search API")

# Abstain when the best rerank score is below this value.
# Set via environment variable after calibration, e.g. setx ABSTAIN_THRESHOLD "-3.0"
# Unset = never abstain (original behaviour).
_raw_threshold = os.getenv("ABSTAIN_THRESHOLD")
ABSTAIN_THRESHOLD: Optional[float] = float(_raw_threshold) if _raw_threshold else None

# --- Prometheus metrics ---
REQUEST_COUNT = Counter("search_requests_total", "Total search requests")
REQUEST_LATENCY = Histogram("search_request_latency_seconds", "Search request latency")
ERROR_COUNT = Counter("search_errors_total", "Total search errors")
ABSTAIN_COUNT = Counter("search_abstentions_total", "Searches where the system abstained")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    paper_id: str
    content_type: str
    text: str
    rerank_score: float


class SearchResponse(BaseModel):
    abstained: bool
    top_score: Optional[float]
    threshold: Optional[float]
    results: List[SearchResult]


def run_search(query: str, top_k: int) -> SearchResponse:
    ranked = ranked_candidates(query)
    top_score = ranked[0][1] if ranked else None

    abstained = ABSTAIN_THRESHOLD is not None and (
        top_score is None or top_score < ABSTAIN_THRESHOLD
    )
    if abstained:
        ABSTAIN_COUNT.inc()
        return SearchResponse(
            abstained=True, top_score=top_score,
            threshold=ABSTAIN_THRESHOLD, results=[],
        )

    results = [
        SearchResult(
            paper_id=hit.payload.get("paper_id", "unknown"),
            content_type=hit.payload.get("content_type", "text"),
            text=hit.payload.get("text", "")[:300],
            rerank_score=score,
        )
        for hit, score in ranked[:top_k]
    ]
    return SearchResponse(
        abstained=False, top_score=top_score,
        threshold=ABSTAIN_THRESHOLD, results=results,
    )

@app.get("/health")
def health():
    try:
        client.get_collection(COLLECTION_NAME)
        return {"status": "ok"}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "detail": str(e)})

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    REQUEST_COUNT.inc()
    start = time.time()
    try:
        return run_search(request.query, request.top_k)
    except Exception:
        ERROR_COUNT.inc()
        raise
    finally:
        REQUEST_LATENCY.observe(time.time() - start)