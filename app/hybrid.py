def reciprocal_rank_fusion(result_lists: list[list[tuple[float, int]]], k: int = 60) -> list[tuple[float, int]]:
    # Each list is [(score, i), ...] from one retriever, best first.
    # We ignore the scores and only use each chunk's rank in each list.
    totals = {}
    for results in result_lists:
        for rank, (score, i) in enumerate(results, start=1):
            totals[i] = totals.get(i, 0) + 1 / (k + rank)

    fused = []
    for i, total in totals.items():
        fused.append((total, i))
    fused.sort(reverse=True)
    return fused
