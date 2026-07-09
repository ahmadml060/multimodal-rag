# profile_search.py
import time
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding

print("Loading models...")
client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')

COLLECTION_NAME = "paper_chunks"
CANDIDATE_POOL = 20
query = "photo of horses in a field"

print("\n--- Running timed search (models already warm) ---\n")

t0 = time.time()
dense_vector = dense_model.encode(query).tolist()
t1 = time.time()
print(f"Dense embedding:     {t1 - t0:.3f}s")

sparse_embedding = list(sparse_model.embed([query]))[0]
sparse_vector = SparseVector(
    indices=sparse_embedding.indices.tolist(),
    values=sparse_embedding.values.tolist()
)
t2 = time.time()
print(f"Sparse embedding:    {t2 - t1:.3f}s")

candidates = client.query_points(
    collection_name=COLLECTION_NAME,
    prefetch=[
        Prefetch(query=dense_vector, using="dense", limit=CANDIDATE_POOL),
        Prefetch(query=sparse_vector, using="sparse", limit=CANDIDATE_POOL),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=CANDIDATE_POOL,
)
t3 = time.time()
print(f"Qdrant fusion query: {t3 - t2:.3f}s")

pairs = [(query, hit.payload['text']) for hit in candidates.points]
rerank_scores = reranker.predict(pairs)
t4 = time.time()
print(f"Cross-encoder rerank:{t4 - t3:.3f}s  (on {len(pairs)} candidates)")

print(f"\nTOTAL:               {t4 - t0:.3f}s")

# Run it again immediately, to see "warm" cost without first-call overhead
print("\n--- Second run (fully warm) ---\n")
t0 = time.time()
dense_vector = dense_model.encode(query).tolist()
t1 = time.time()
print(f"Dense embedding:     {t1 - t0:.3f}s")

sparse_embedding = list(sparse_model.embed([query]))[0]
sparse_vector = SparseVector(
    indices=sparse_embedding.indices.tolist(),
    values=sparse_embedding.values.tolist()
)
t2 = time.time()
print(f"Sparse embedding:    {t2 - t1:.3f}s")

candidates = client.query_points(
    collection_name=COLLECTION_NAME,
    prefetch=[
        Prefetch(query=dense_vector, using="dense", limit=CANDIDATE_POOL),
        Prefetch(query=sparse_vector, using="sparse", limit=CANDIDATE_POOL),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=CANDIDATE_POOL,
)
t3 = time.time()
print(f"Qdrant fusion query: {t3 - t2:.3f}s")

pairs = [(query, hit.payload['text']) for hit in candidates.points]
rerank_scores = reranker.predict(pairs)
t4 = time.time()
print(f"Cross-encoder rerank:{t4 - t3:.3f}s  (on {len(pairs)} candidates)")

print(f"\nTOTAL:               {t4 - t0:.3f}s")