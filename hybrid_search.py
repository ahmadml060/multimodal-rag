from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

COLLECTION_NAME = "paper_chunks"

query = "What optimizer was used for training?"

# Generate both vector types for the query
dense_vector = dense_model.encode(query).tolist()
sparse_embedding = list(sparse_model.embed([query]))[0]
sparse_vector = SparseVector(
    indices=sparse_embedding.indices.tolist(),
    values=sparse_embedding.values.tolist()
)

# Hybrid query: prefetch from both dense and sparse, fuse with RRF
results = client.query_points(
    collection_name=COLLECTION_NAME,
    prefetch=[
        Prefetch(query=dense_vector, using="dense", limit=20),
        Prefetch(query=sparse_vector, using="sparse", limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=5
)

print(f"Query: {query}\n")
for i, hit in enumerate(results.points):
    print(f"Result {i+1} (RRF score: {hit.score:.4f})")
    print(f"Paper: {hit.payload['paper_id']}, Chunk: {hit.payload['chunk_index']}")
    print(f"Text: {hit.payload['text'][:200]}...")
    print()