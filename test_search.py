from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

client = QdrantClient(url="http://localhost:6333")
model = SentenceTransformer('all-MiniLM-L6-v2')

COLLECTION_NAME = "paper_chunks"

query = "What optimizer was used for training?"

query_vector = model.encode(query).tolist()

results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=5
)

print(f"Query: {query}\n")
for i, hit in enumerate(results.points):
    print(f"Result {i+1} (score: {hit.score:.4f})")
    print(f"Paper: {hit.payload['paper_id']}, Chunk: {hit.payload['chunk_index']}")
    print(f"Text: {hit.payload['text'][:200]}...")
    print()