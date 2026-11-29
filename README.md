# Multimodal RAG Search System

A production-style Retrieval-Augmented Generation (RAG) system that indexes and searches across both **text and images** extracted from research paper PDFs. Retrieval combines dense semantic search and sparse (BM25) keyword search, fused with Reciprocal Rank Fusion (RRF), and refined with a cross-encoder reranker — served through a FastAPI microservice with health checks and Prometheus metrics.

## Architecture

```
PDFs (papers/)
   |
   |-- extract_content.py / extract_images.py   -> text chunks + extracted images
   |-- caption_images.py / caption_images_gemini.py -> vision-model captions for images
   |-- generate_embeddings.py                   -> dense embeddings (all-MiniLM-L6-v2)
   |-- upload_to_qdrant.py / upload_to_qdrant_hybrid.py
   |          -> indexes dense + sparse (BM25) vectors into Qdrant
   v
Qdrant (dense + sparse collections: paper_chunks)
   |
   |-- hybrid_search.py  -> RRF fusion of dense + sparse candidates
   |-- main.py (FastAPI)
         -> /search  : hybrid retrieval -> cross-encoder rerank -> top-k results
         -> /health   : Qdrant collection health check
         -> /metrics  : Prometheus metrics (request count, latency, errors)
```

## Pipeline stages

1. **Ingestion** — PDFs in `papers/` are parsed for text and embedded images (`extract_content.py`, `extract_images.py`).
2. **Image understanding** — Extracted images are captioned using vision-capable LLMs (Claude via `caption_images.py`, Gemini via `caption_images_gemini.py`) so visual content becomes text-searchable.
3. **Embedding** — Text chunks and image captions are embedded using `all-MiniLM-L6-v2` (`generate_embeddings.py`).
4. **Indexing** — Dense and sparse (BM25, via `fastembed`) vectors are uploaded to Qdrant as named vectors in the same collection (`upload_to_qdrant_hybrid.py`).
5. **Retrieval** — At query time, `main.py` runs a dense query and a sparse query in parallel against Qdrant, fuses the two candidate lists with **Reciprocal Rank Fusion**, then reranks the fused candidates with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) for final precision-ranked results.
6. **Evaluation** — `eval_dataset.py`, `eval_metrics.py`, and `run_eval.py` support retrieval quality evaluation against a labeled query set.

## Tech stack

- **Vector DB:** Qdrant (dense + sparse hybrid collections)
- **Dense embeddings:** `all-MiniLM-L6-v2` (sentence-transformers)
- **Sparse embeddings:** BM25 via `fastembed`
- **Fusion:** Reciprocal Rank Fusion (RRF)
- **Reranking:** `cross-encoder/ms-marco-MiniLM-L-12-v2`
- **Image captioning:** Claude (Anthropic) and Gemini vision models
- **API layer:** FastAPI
- **Observability:** Prometheus metrics (`prometheus_client`)

## Setup

```bash
git clone https://github.com/ahmadml060/multimodal-rag.git
cd multimodal-rag
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Set your API keys as environment variables (do not hardcode):

```bash
setx ANTHROPIC_API_KEY "your-key-here"
setx GEMINI_API_KEY "your-key-here"
```

Start a local Qdrant instance (Docker):

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Running the pipeline

```bash
python download_papers.py        # or place PDFs manually in papers/
python extract_content.py
python extract_images.py
python caption_images.py
python generate_embeddings.py
python upload_to_qdrant_hybrid.py
```

## Running the search API

```bash
uvicorn main:app --reload
```

Example query:

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "attention mechanism in transformers", "top_k": 5}'
```

Health check: `GET /health`
Metrics: `GET /metrics`

## Evaluation

```bash
python run_eval.py
```

Reports retrieval quality metrics (see `eval_metrics.py`) against a labeled query/relevance dataset (`eval_dataset.py`).

## Notes

- `qdrant_storage/` (local Qdrant data) and `venv/` are excluded from version control — regenerate by running the pipeline above.
- PDFs in `papers/` are the source documents used to build the index.
- This project was built as an applied portfolio piece demonstrating hybrid retrieval, multimodal grounding, and production-oriented API design (health checks, metrics, reranking) rather than a bare vector-search demo.