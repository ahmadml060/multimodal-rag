FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/models/hf \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed

WORKDIR /app

# CPU-only PyTorch (the default Linux wheel pulls ~2 GB of CUDA libraries)
RUN pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the models into the image so cold starts don't download anything
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; from fastembed import SparseTextEmbedding; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2'); SparseTextEmbedding(model_name='Qdrant/bm25')"

COPY search_core.py main.py ./

RUN useradd --create-home app && chown -R app:app /opt/models
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]