import json
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

COLLECTION_NAME = "paper_chunks"

with open('image_captions.json', 'r') as f:
    image_records = json.load(f)

print(f"Embedding {len(image_records)} image captions...")

# Generate dense embeddings for all captions
caption_texts = [record['caption'] for record in image_records]
dense_embeddings = dense_model.encode(caption_texts, show_progress_bar=True)

# Generate sparse (BM25) embeddings for all captions
sparse_embeddings = list(sparse_model.embed(caption_texts))

# Check current highest point ID in the collection so we don't overwrite existing text chunks
existing_count = client.count(collection_name=COLLECTION_NAME).count
start_id = existing_count  # continue IDs after existing chunks

points = []
for idx, (record, dense_emb, sparse_emb) in enumerate(zip(image_records, dense_embeddings, sparse_embeddings)):
    points.append(
        PointStruct(
            id=start_id + idx,
            vector={
                "dense": dense_emb.tolist(),
                "sparse": SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist()
                )
            },
            payload={
                'paper_id': record['paper_id'],
                'page': record['page'],
                'filename': record['filename'],
                'text': record['caption'],
                'content_type': 'image'
            }
        )
    )

client.upsert(collection_name=COLLECTION_NAME, points=points)

print(f"Uploaded {len(points)} image captions to Qdrant collection '{COLLECTION_NAME}'")

new_count = client.count(collection_name=COLLECTION_NAME).count
print(f"Collection now contains {new_count} total points (text chunks + image captions)")