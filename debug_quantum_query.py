# debug_quantum_query.py
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding

client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')

COLLECTION_NAME = "paper_chunks"
query = "quantum computing Pauli operators symplectic inner product"

dense_vector = dense_model.encode(query).tolist()
sparse_embedding = list(sparse_model.embed([query]))[0]
sparse_vector = SparseVector(
    indices=sparse_embedding.indices.tolist(),
    values=sparse_embedding.values.tolist()
)

candidates = client.query_points(
    collection_name=COLLECTION_NAME,
    prefetch=[
        Prefetch(query=dense_vector, using="dense", limit=20),
        Prefetch(query=sparse_vector, using="sparse", limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=20,
)

pairs = [(query, hit.payload['text']) for hit in candidates.points]
rerank_scores = reranker.predict(pairs)

scored = list(zip(candidates.points, rerank_scores))
scored.sort(key=lambda x: x[1], reverse=True)

print(f"Query: {query}\n")
for i, (hit, score) in enumerate(scored[:5]):
    print(f"Result {i+1} (rerank: {score:.4f}, RRF: {hit.score:.4f})")
    print(f"Paper: {hit.payload['paper_id']}")
    print(f"Text: {hit.payload['text'][:250]}...")
    print()