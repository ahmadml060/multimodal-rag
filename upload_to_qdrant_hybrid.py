import json
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, PointStruct, SparseVector
from fastembed import SparseTextEmbedding

client = QdrantClient(url="http://localhost:6333")

COLLECTION_NAME = "paper_chunks"
VECTOR_SIZE = 384  # dense embedding size (all-MiniLM-L6-v2)

# Load embedded chunks (already has dense embeddings from generate_embeddings.py)
with open('chunk_embeddings.json', 'r') as f:
    chunk_records = json.load(f)

print(f"Loaded {len(chunk_records)} chunks from chunk_embeddings.json")

# Load BM25 sparse embedding model (via fastembed, Qdrant-native format)
print("Loading BM25 sparse model...")
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

texts = [record['text'] for record in chunk_records]

print("Generating sparse (BM25) embeddings...")
sparse_embeddings = list(sparse_model.embed(texts))

# Recreate collection with BOTH dense and sparse vector configs
client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config={
        "dense": VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
    },
    sparse_vectors_config={
        "sparse": SparseVectorParams()
    }
)

print(f"Created hybrid collection '{COLLECTION_NAME}' (dense + sparse)")

# Build points with both vector types
points = []
for idx, (record, sparse_emb) in enumerate(zip(chunk_records, sparse_embeddings)):
    points.append(
        PointStruct(
            id=idx,
            vector={
                "dense": record['embedding'],
                "sparse": SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist()
                )
            },
            payload={
                'paper_id': record['paper_id'],
                'chunk_index': record['chunk_index'],
                'text': record['text']
            }
        )
    )

client.upsert(collection_name=COLLECTION_NAME, points=points)

print(f"Uploaded {len(points)} chunks with hybrid (dense+sparse) vectors")

count = client.count(collection_name=COLLECTION_NAME)
print(f"Collection now contains {count.count} points")