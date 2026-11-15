from app.loader import load_chunks
from app.search import SearchEngine
from app.tokenizer import tokenize
from app.llm import rewrite_query

# (question, the chunk that should be found)
GOLDEN_SET = [
    ("What is the standard timeframe for reconsideration after an adverse determination?",
     "ma_reconsiderations_and_appeals#level-1-reconsideration-decision-timeframes"),
    ("What documentation issues often lead to denials?",
     "denial_documentation_gaps#missing-or-outdated-clinical-notes"),
    ("How long does the plan have to decide a Part B drug request?",
     "ma_organization_determinations#medicare-part-b-drug-requests"),
    ("What are the timelines for prior-authorization decisions?",
     "ma_organization_determinations#standard-prior-authorization-decision-timeframe"),
    ("How many days does a member have to file an appeal?",
     "ma_reconsiderations_and_appeals#level-1-filing-a-reconsideration-request"),
    ("What happens if the plan upholds its denial?",
     "ma_reconsiderations_and_appeals#level-2-independent-review-entity-ire"),
    ("Can a new member keep their ongoing treatment without a new prior authorization?",
     "ma_utilization_management_rules#continuity-of-care-for-new-enrollees"),
    ("How should I prepare the doctor for a peer to peer call?",
     "peer_to_peer_review_sop#preparing-the-physician"),
    ("When must a case be sent to compliance?",
     "denial_review_escalation_sop#escalation-to-compliance"),
    ("Who is allowed to deny a request for lack of medical necessity?",
     "ma_organization_determinations#clinical-review-of-adverse-decisions"),
    ("When can a request be fast-tracked?",
     "ma_organization_determinations#expedited-prior-authorization-decision-timeframe"),
    ("Can the plan use stricter rules than traditional Medicare?",
     "ma_utilization_management_rules#coverage-criteria-must-follow-traditional-medicare"),
]


def find_rank(ids: list[str], expected: str):
    # Rank of the expected chunk (1 = first), or None if it wasn't returned.
    if expected in ids:
        return ids.index(expected) + 1
    return None


def evaluate(name, retrieve):
    hits_in_top_3 = 0
    reciprocal_ranks = 0.0

    print(name)
    for question, expected in GOLDEN_SET:
        rank = find_rank(retrieve(question), expected)
        if rank is not None and rank <= 3:
            hits_in_top_3 = hits_in_top_3 + 1
        if rank is not None:
            reciprocal_ranks = reciprocal_ranks + 1 / rank
        print(f"   rank={rank}   {question}")

    recall_at_3 = hits_in_top_3 / len(GOLDEN_SET)
    mrr = reciprocal_ranks / len(GOLDEN_SET)
    print(f"   => recall@3 = {recall_at_3:.2f}   MRR = {mrr:.2f}\n")


def main():
    chunks = load_chunks()
    engine = SearchEngine(chunks)

    # Each retriever: question in -> list of chunk ids out (best first, up to 10).
    def bm25_only(q):
        return [chunks[i].chunk_id for _, i in engine.bm25.search(tokenize(q), top_k=10)]

    def embeddings_only(q):
        return [chunks[i].chunk_id for _, i in engine.embeddings.search(q, top_k=10)]

    def hybrid(q):
        return [r.chunk.chunk_id for r in engine.search(q, top_k=10, rerank=False)]

    def hybrid_reranked(q):
        return [r.chunk.chunk_id for r in engine.search(q, top_k=10)]

    def hybrid_reranked_rewrite(q):
        return [r.chunk.chunk_id for r in engine.search(q, top_k=10, extra_queries=rewrite_query(q))]

    evaluate("BM25", bm25_only)
    evaluate("EMBEDDINGS", embeddings_only)
    evaluate("HYBRID", hybrid)
    evaluate("HYBRID + RERANKER", hybrid_reranked)
    evaluate("HYBRID + RERANKER + REWRITE", hybrid_reranked_rewrite)
    




if __name__ == "__main__":
    main()
