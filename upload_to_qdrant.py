import json
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

# Connect to local Qdrant instance
client = QdrantClient(url="http://localhost:6333")

COLLECTION_NAME = "paper_chunks"
VECTOR_SIZE = 384  # matches all-MiniLM-L6-v2 output

# Load embedded chunks
with open('chunk_embeddings.json', 'r') as f:
    chunk_records = json.load(f)

print(f"Loaded {len(chunk_records)} chunks from chunk_embeddings.json")

# Create (or recreate) the collection
client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
)

print(f"Created collection '{COLLECTION_NAME}'")

# Build point objects for Qdrant
points = []
for idx, record in enumerate(chunk_records):
    points.append(
        PointStruct(
            id=idx,  # unique numeric ID per chunk
            vector=record['embedding'],
            payload={
                'paper_id': record['paper_id'],
                'chunk_index': record['chunk_index'],
                'text': record['text']
            }
        )
    )

# Upload in one batch
client.upsert(collection_name=COLLECTION_NAME, points=points)

print(f"Uploaded {len(points)} chunks to Qdrant collection '{COLLECTION_NAME}'")

# Quick sanity check
count = client.count(collection_name=COLLECTION_NAME)
print(f"Collection now contains {count.count} points")