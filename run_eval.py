from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed import SparseTextEmbedding

from eval_dataset import GOLDEN_QUERIES
from eval_metrics import relevance_score, hit_at_k, mrr, ndcg_at_k

client = QdrantClient(url="http://localhost:6333")
dense_model = SentenceTransformer('all-MiniLM-L6-v2')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

print("Loading cross-encoder reranker...")
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-12-v2')

COLLECTION_NAME = "paper_chunks"
K = 5  # cutoff for Hit@K and NDCG@K
CANDIDATE_POOL = 20  # how many candidates fusion retrieves before reranking

def search(query):
    dense_vector = dense_model.encode(query).tolist()
    sparse_embedding = list(sparse_model.embed([query]))[0]
    sparse_vector = SparseVector(
        indices=sparse_embedding.indices.tolist(),
        values=sparse_embedding.values.tolist()
    )

    candidates = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vector, using="dense", limit=CANDIDATE_POOL),
            Prefetch(query=sparse_vector, using="sparse", limit=CANDIDATE_POOL),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=CANDIDATE_POOL,
    )

    pairs = [(query, hit.payload['text']) for hit in candidates.points]
    rerank_scores = reranker.predict(pairs)

    scored_results = list(zip(candidates.points, rerank_scores))
    scored_results.sort(key=lambda x: x[1], reverse=True)

    return [hit for hit, _ in scored_results]

def run():
    all_hit, all_mrr, all_ndcg = [], [], []
    print(f"\n{'Query':<45} {'Hit@'+str(K):<8} {'MRR':<8} {'NDCG@'+str(K):<8}")
    print("-" * 75)

    for entry in GOLDEN_QUERIES:
        ranked_hits = search(entry["query"])
        scores = [relevance_score(hit.payload, entry) for hit in ranked_hits]

        h = hit_at_k(scores, K)
        m = mrr(scores)
        n = ndcg_at_k(scores, K)

        all_hit.append(h)
        all_mrr.append(m)
        all_ndcg.append(n)

        q_display = entry["query"][:43]
        print(f"{q_display:<45} {h:<8.3f} {m:<8.3f} {n:<8.3f}")

    print("-" * 75)
    n_q = len(GOLDEN_QUERIES)
    print(f"{'AVERAGE':<45} {sum(all_hit)/n_q:<8.3f} {sum(all_mrr)/n_q:<8.3f} {sum(all_ndcg)/n_q:<8.3f}")

if __name__ == "__main__":
    run()