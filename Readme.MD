# Multimodal RAG Pipeline

A retrieval-augmented generation (RAG) system that indexes both **text and images** from academic papers into a single hybrid search pipeline, with a full evaluation framework and a served API.

## Overview

This project builds an end-to-end multimodal retrieval system over a collection of research papers:

- Extracts **text chunks** and **images** from PDFs
- Generates **captions for images** using a Vision API, so visual content becomes searchable
- Embeds both text and image captions using **dense** (semantic) and **sparse** (BM25) vectors
- Stores everything in **Qdrant** as a unified, hybrid-searchable collection
- Fuses dense + sparse results using **Reciprocal Rank Fusion (RRF)**
- Reranks fused candidates with a **cross-encoder** for higher precision
- Serves the pipeline via a **FastAPI** app instrumented with **Prometheus metrics**
- Includes a custom **evaluation framework** (Hit@K, MRR, NDCG@K) to measure retrieval quality

## Architecture

```
PDFs
 ├── Text extraction ──► Text chunks ──┐
 └── Image extraction ─► Vision captions┘
                                        ▼
                         Dense embeddings (SentenceTransformer)
                         Sparse embeddings (BM25 via fastembed)
                                        ▼
                              Qdrant (hybrid collection)
                                        ▼
                    Query ──► RRF Fusion (dense + sparse)
                                        ▼
                         Cross-Encoder Reranking (top candidates)
                                        ▼
                              Final ranked results
                                        ▼
                    FastAPI (/search, /health, /metrics)
```

**Collection stats:** 369 total points — 319 text chunks + 50 image captions across 20 papers.

## Tech Stack

| Component | Tool |
|---|---|
| Vector database | Qdrant (hybrid dense + sparse search) |
| Dense embeddings | `all-MiniLM-L6-v2` (SentenceTransformers) |
| Sparse embeddings | `Qdrant/bm25` (fastembed) |
| Fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-12-v2` |
| Image captioning | Vision API |
| API | FastAPI + Uvicorn |
| Observability | Prometheus client |
| Evaluation | Custom Hit@K / MRR / NDCG@K framework |

## Evaluation Results

A golden query set of 9 queries (image-based, text-based, and a deliberate no-match query) was used to evaluate the full production pipeline (fusion + rerank):

| Metric | Average |
|---|---|
| Hit@5 | 0.889 |
| MRR | 0.833 |
| NDCG@5 | 0.742 |

- 8 of 9 queries retrieved the correct paper in the top 5.
- The single deliberate "no relevant match" query (unrelated to the corpus) correctly scored 0 across all metrics — confirming the system doesn't force false positives.
- One query saw the correct paper ranked #2 instead of #1, due to topical overlap with an image caption from a different paper — a known characteristic of cross-encoder reranking on broad queries, not a pipeline defect.

Full query-by-query breakdown is reproducible via `run_eval.py`.

## API

The pipeline is served via FastAPI with three endpoints:

- **`POST /search`** — accepts `{"query": str, "top_k": int}`, returns ranked results (paper ID, content type, text/caption, rerank score)
- **`GET /health`** — checks Qdrant connectivity
- **`GET /metrics`** — Prometheus-formatted metrics (`search_requests_total`, `search_request_latency_seconds`, `search_errors_total`)

### Running locally

```bash
# Start Qdrant (persistent, auto-restarting)
docker run -d --name qdrant --restart unless-stopped -p 6333:6333 -v "${PWD}/qdrant_storage:/qdrant/storage" qdrant/qdrant

# Start the API
python -m uvicorn main:app --reload --port 8000
```

### Example request

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "photo of horses in a field", "top_k": 3}'
```

## Project Structure

```
├── extract_content.py          # PDF text extraction
├── extract_images.py           # PDF image extraction
├── caption_images_gemini.py    # Vision API captioning for extracted images
├── generate_embeddings.py      # Dense + sparse embedding generation
├── upload_to_qdrant_hybrid.py  # Uploads text + image embeddings to Qdrant
├── hybrid_search.py            # Core RRF fusion search logic
├── rerank_search.py            # Cross-encoder reranking demo
├── eval_dataset.py             # Golden query set for evaluation
├── eval_metrics.py             # Hit@K, MRR, NDCG@K implementations
├── run_eval.py                 # Runs golden queries through the full pipeline, reports metrics
├── main.py                     # FastAPI app (search, health, metrics endpoints)
└── qdrant_storage/              # Persistent Qdrant data volume
```

## Future Improvements

- **GPU acceleration** — cross-encoder reranking currently runs on CPU (~5s per query, the dominant cost in the pipeline). Moving to a CUDA-enabled GPU would reduce this significantly.
- **Smaller reranker / reduced candidate pool** — a lighter cross-encoder (e.g. `ms-marco-MiniLM-L-6-v2`) or a smaller fusion candidate pool would trade a small amount of ranking quality for meaningfully faster response times.
- **Expanded golden query set** — the current evaluation set (9 queries) is a solid start; a larger, more diverse set would produce more statistically robust metrics.
- **Docker Compose** — packaging Qdrant + the API together for one-command deployment.
- **CRUD endpoints** — currently papers are ingested via standalone scripts; API-driven data management could be added if needed.