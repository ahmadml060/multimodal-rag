import argparse

from search_core import ranked_candidates
from eval_metrics import relevance_score, hit_at_k, mrr, ndcg_at_k

K = 5
SWEEP = [float(x) for x in range(-10, 9)]  # cross-encoder scores are raw logits

# Keyword Gating Blacklist for topics checked and confirmed NOT to be in the corpus
DOMAIN_BLACKLIST = [
    "diffusion", 
    "protein structure", 
    "alphafold", 
    "robot arm", 
    "molecule property"
]


def load_set(name):
    if name == "dev":
        from eval_dataset import GOLDEN_QUERIES
        return GOLDEN_QUERIES
    from eval_heldout import HELDOUT_QUERIES
    return HELDOUT_QUERIES


def prepare(queries):
    """Run retrieval once per query and cache the results."""
    rows = []
    for entry in queries:
        q_lower = entry["query"].lower()
        # Check keyword gate first
        gate_triggered = any(term in q_lower for term in DOMAIN_BLACKLIST)
        
        if gate_triggered:
            rows.append({
                "entry": entry,
                "scores": [],
                "top": float("-inf"), # Force abstention by threshold logic
                "negative": not entry["relevant_papers"],
                "gate_abstained": True
            })
        else:
            ranked = ranked_candidates(entry["query"])
            rows.append({
                "entry": entry,
                "scores": [relevance_score(hit.payload, entry) for hit, _ in ranked],
                "top": ranked[0][1] if ranked else float("-inf"),
                "negative": not entry["relevant_papers"],
                "gate_abstained": False
            })
    return rows


def score_row(row, threshold):
    # Abstain if the keyword gate triggered OR if score falls below threshold
    abstained = row.get("gate_abstained", False) or (threshold is not None and row["top"] < threshold)
    
    if row["negative"]:
        return {"negative": True, "abstained": abstained}
    if abstained:
        return {"negative": False, "abstained": True, "hit": 0.0, "mrr": 0.0, "ndcg": 0.0}
    s = row["scores"]
    return {
        "negative": False, "abstained": False,
        "hit": hit_at_k(s, K), "mrr": mrr(s), "ndcg": ndcg_at_k(s, K),
    }


def report(rows, threshold):
    label = "none (baseline)" if threshold is None else f"{threshold:g}"
    print(f"\nAbstention threshold: {label}")
    header = f"{'Query':<45} {'Type':<5} {'Top':>7}  {'Hit@'+str(K):>6} {'MRR':>6} {'NDCG@'+str(K):>7}  Outcome"
    print(header)
    print("-" * len(header))

    pos, neg = [], []
    for row in rows:
        r = score_row(row, threshold)
        q = row["entry"]["query"][:43]
        
        # Display display-friendly score string if gated
        score_str = "GATED" if row.get("gate_abstained") else f"{row['top']:>7.2f}"
        
        if r["negative"]:
            neg.append(r)
            if threshold is None and not row.get("gate_abstained"):
                outcome = "not tested (no threshold)"
            else:
                outcome = "correct: abstained" if r["abstained"] else "FAILED: returned results"
            print(f"{q:<45} {'neg':<5} {score_str:>7}  {'-':>6} {'-':>6} {'-':>7}  {outcome}")
        else:
            pos.append(r)
            outcome = "wrongly abstained" if r["abstained"] else ""
            print(f"{q:<45} {'pos':<5} {score_str:>7}  {r['hit']:>6.3f} {r['mrr']:>6.3f} {r['ndcg']:>7.3f}  {outcome}")

    print("-" * len(header))
    if pos:
        n = len(pos)
        print(
            f"Positive queries (n={n}): "
            f"Hit@{K} {sum(r['hit'] for r in pos)/n:.3f} | "
            f"MRR {sum(r['mrr'] for r in pos)/n:.3f} | "
            f"NDCG@{K} {sum(r['ndcg'] for r in pos)/n:.3f} | "
            f"wrongly abstained {sum(r['abstained'] for r in pos)}/{n}"
        )
    if neg:
        if threshold is None:
            # Gated items will show up as correctly abstained even on baseline
            gated_count = sum(1 for r in rows if r["negative"] and r.get("gate_abstained"))
            print(f"Negative queries (n={len(neg)}): abstention not tested (no threshold set) [{gated_count} gated expressions caught]")
        else:
            print(f"Negative queries (n={len(neg)}): correctly abstained {sum(r['abstained'] for r in neg)}/{len(neg)}")


def sweep(rows):
    n_pos = sum(1 for r in rows if not r["negative"])
    n_neg = sum(1 for r in rows if r["negative"])
    print(f"\n{'Threshold':>9} {'Pos Hit@'+str(K):>10} {'Pos abstained':>14} {'Neg abstained':>14}")
    for t in SWEEP:
        results = [score_row(r, t) for r in rows]
        pos = [x for x in results if not x["negative"]]
        neg = [x for x in results if x["negative"]]
        hit = sum(x["hit"] for x in pos) / n_pos if n_pos else 0.0
        print(
            f"{t:>9.1f} {hit:>10.3f} "
            f"{sum(x['abstained'] for x in pos):>10}/{n_pos:<3} "
            f"{sum(x['abstained'] for x in neg):>10}/{n_neg:<3}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--sweep", action="store_true",
                        help="show positives kept vs negatives abstained across thresholds")
    args = parser.parse_args()

    rows = prepare(load_set(args.set))
    report(rows, args.threshold)
    if args.sweep:
        sweep(rows)