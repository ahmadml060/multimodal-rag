from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

COLLECTION_NAME = "paper_chunks"

query = "photo of horses in a field"

dense_vector = dense_model.encode(query).tolist()
sparse_embedding = list(sparse_model.embed([query]))[0]
sparse_vector = SparseVector(
    indices=sparse_embedding.indices.tolist(),
    values=sparse_embedding.values.tolist()
)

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
    content_type = hit.payload.get('content_type', 'text')
    print(f"Result {i+1} (score: {hit.score:.4f}, type: {content_type})")
    print(f"Paper: {hit.payload['paper_id']}")
    print(f"Content: {hit.payload['text'][:200]}...")
    print()