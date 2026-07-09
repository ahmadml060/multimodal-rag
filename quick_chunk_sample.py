import json
import random

with open("chunk_embeddings.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Adjust this if your JSON structure differs (e.g. data["chunks"] instead of data)
chunks = data if isinstance(data, list) else data.get("chunks", data.get("points", []))

print(f"Total chunks found: {len(chunks)}\n")

sample = random.sample(chunks, min(15, len(chunks)))

for i, chunk in enumerate(sample):
    payload = chunk.get("payload", chunk)  # handle both raw and Qdrant-style structures
    paper_id = payload.get("paper_id", "UNKNOWN")
    text = payload.get("text", "")[:200]
    print(f"[{i+1}] Paper: {paper_id}")
    print(f"    Text: {text}...")
    print()