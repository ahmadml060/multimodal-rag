import os

from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "paper_chunks")
CANDIDATE_POOL = int(os.getenv("CANDIDATE_POOL", "20"))
DENSE_MODEL = os.getenv("DENSE_MODEL", "all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-12-v2")

client = QdrantClient(url=QDRANT_URL)
dense_model = SentenceTransformer(DENSE_MODEL)
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = CrossEncoder(RERANK_MODEL)


def ranked_candidates(query: str):
    """Hybrid retrieval (dense + BM25, RRF) then cross-encoder rerank.
    Returns a list of (hit, rerank_score) sorted best-first."""
    dense_vector = dense_model.encode(query).tolist()
    sparse_embedding = list(sparse_model.embed([query]))[0]
    sparse_vector = SparseVector(
        indices=sparse_embedding.indices.tolist(),
        values=sparse_embedding.values.tolist(),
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

    if not candidates.points:
        return []

    pairs = [(query, hit.payload["text"]) for hit in candidates.points]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates.points, scores), key=lambda x: x[1], reverse=True)
    return [(hit, float(score)) for hit, score in ranked]