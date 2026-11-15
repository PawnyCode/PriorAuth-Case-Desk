from app.llm import rewrite_query
from app.loader import load_chunks
from app.search import SearchEngine

engine = SearchEngine(load_chunks())
REGULATIONS = ["regulation_summary"]

queries = [
    "reconsideration deadline prior authorization denial",
    "reconsideration deadline for Medicare Advantage denial",
    "reconsideration deadline after denial notice",
]


def rank_of_65(results) -> int | None:
    # The rank of the first chunk containing the 65-day rule, or None if it's missing.
    return next((r.rank for r in results if "65 calendar days" in r.chunk.text), None)


for q in queries:
    rewrites = rewrite_query(q)
    print(f"\nQUERY: {q}")
    print(f"  rewrites: {rewrites}")

    top3 = engine.search(q, top_k=3, doc_types=REGULATIONS)
    top5 = engine.search(q, top_k=5, doc_types=REGULATIONS)
    top5_rw = engine.search(q, top_k=5, doc_types=REGULATIONS, extra_queries=rewrites)

    print(f"  top 3:            65-day rule at rank {rank_of_65(top3)}")
    print(f"  top 5:            65-day rule at rank {rank_of_65(top5)}")
    print(f"  top 5 + rewrites: 65-day rule at rank {rank_of_65(top5_rw)}")
