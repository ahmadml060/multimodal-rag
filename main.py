import time
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding

app = FastAPI(title="Multimodal RAG Search API")

# --- Load models once at startup ---
client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')

COLLECTION_NAME = "paper_chunks"
CANDIDATE_POOL = 20

# --- Prometheus metrics ---
REQUEST_COUNT = Counter("search_requests_total", "Total search requests")
REQUEST_LATENCY = Histogram("search_request_latency_seconds", "Search request latency")
ERROR_COUNT = Counter("search_errors_total", "Total search errors")


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    paper_id: str
    content_type: str
    text: str
    rerank_score: float


def run_search(query: str, top_k: int):
    dense_vector = dense_model.encode(query).tolist()
    sparse_embedding = list(sparse_model.embed([query]))[0]
    sparse_vector = SparseVector(
        indices=sparse_embedding.indices.tolist(),
        values=sparse_embedding.values.tolist()
    )

    candidates = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vector, using="dense", limit=CANDIDATE_POOL),
            Prefetch(query=sparse_vector, using="sparse", limit=CANDIDATE_POOL),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=CANDIDATE_POOL,
    )

    pairs = [(query, hit.payload['text']) for hit in candidates.points]
    rerank_scores = reranker.predict(pairs)

    scored = list(zip(candidates.points, rerank_scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    results = []
    for hit, score in scored[:top_k]:
        results.append(SearchResult(
            paper_id=hit.payload.get("paper_id", "unknown"),
            content_type=hit.payload.get("content_type", "text"),
            text=hit.payload.get("text", "")[:300],
            rerank_score=float(score),
        ))
    return results


@app.get("/health")
def health():
    try:
        client.get_collection(COLLECTION_NAME)
        return {"status": "ok"}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search", response_model=list[SearchResult])
def search(request: SearchRequest):
    REQUEST_COUNT.inc()
    start = time.time()
    try:
        results = run_search(request.query, request.top_k)
        return results
    except Exception:
        ERROR_COUNT.inc()
        raise
    finally:
        REQUEST_LATENCY.observe(time.time() - start)