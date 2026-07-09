# eval_metrics.py
import math

def relevance_score(hit_payload, entry):
    """Graded relevance: 2 if paper matches AND type matches, 1 if paper matches only, 0 otherwise."""
    paper_match = hit_payload.get("paper_id") in entry["relevant_papers"]
    if not paper_match:
        return 0
    if entry["expected_type"] is None:
        return 2
    hit_type = hit_payload.get("content_type", "text")
    return 2 if hit_type == entry["expected_type"] else 1

def hit_at_k(scores, k):
    return 1.0 if any(s > 0 for s in scores[:k]) else 0.0

def mrr(scores):
    for i, s in enumerate(scores):
        if s > 0:
            return 1.0 / (i + 1)
    return 0.0

def dcg_at_k(scores, k):
    return sum(s / math.log2(i + 2) for i, s in enumerate(scores[:k]))

def ndcg_at_k(scores, k):
    ideal = sorted(scores, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(scores, k) / idcg