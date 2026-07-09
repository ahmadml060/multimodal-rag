import json
from sentence_transformers import SentenceTransformer

# Load the model (384-dim embeddings)
print("Loading embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load extracted paper data
with open('papers_metadata.json', 'r') as f:
    papers_data = json.load(f)

# Build a flat list of chunk records (one per chunk, across all papers)
chunk_records = []
for paper in papers_data:
    for idx, chunk in enumerate(paper['chunks']):
        chunk_records.append({
            'paper_id': paper['id'],
            'chunk_index': idx,
            'text': chunk
        })

print(f"Total chunks to embed: {len(chunk_records)}")

# Embed all chunks in one batch (faster than looping one-by-one)
texts = [record['text'] for record in chunk_records]
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

# Attach embeddings to their chunk records
for record, embedding in zip(chunk_records, embeddings):
    record['embedding'] = embedding.tolist()  # convert numpy array to plain list for JSON

# Save to disk
with open('chunk_embeddings.json', 'w') as f:
    json.dump(chunk_records, f)

print(f"\nSaved {len(chunk_records)} embedded chunks to chunk_embeddings.json")
print(f"Embedding dimension: {len(chunk_records[0]['embedding'])}")