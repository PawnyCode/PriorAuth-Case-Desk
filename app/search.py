from pydantic import BaseModel

from app.bm25 import BM25Index
from app.document import Chunk
from app.embeddings import EmbeddingIndex
from app.evidence import extract_evidence
from app.hybrid import reciprocal_rank_fusion
from app.reranker import Reranker
from app.tokenizer import tokenize


class SearchResult(BaseModel):
    rank: int
    score: float
    chunk: Chunk
    evidence: list[str] = []


class SearchEngine:
    def __init__(self, chunks: list[Chunk], min_embedding_score: float = 0.3):
        self.chunks = chunks
        self.min_embedding_score = min_embedding_score

        self.texts = [c.section + " " + c.text for c in chunks]
        self.bm25 = BM25Index([tokenize(t) for t in self.texts])    # keyword index
        self.embeddings = EmbeddingIndex(self.texts)                 # meaning index
        self.reranker = Reranker()                                   # precise re-scoring

    def search(self, query: str, top_k: int = 3, rerank: bool = True,
               doc_types: list[str] | None = None,
               extra_queries: list[str] | None = None) -> list[SearchResult]:
        # Metadata filter: which chunk positions may be searched? None = all of them.
        allowed = None
        if doc_types is not None:
            allowed = {i for i, c in enumerate(self.chunks) if c.doc_type in doc_types}

        # The original question plus any rewritten versions of it.
        all_queries = [query] + (extra_queries or [])

        # STAGE 1: every query version proposes candidates from both retrievers.
        candidate_lists = []
        for q in all_queries:
            candidate_lists.append(self.bm25.search(tokenize(q), top_k=10, allowed=allowed))

            embedding_results = []
            for score, i in self.embeddings.search(q, top_k=10, allowed=allowed):
                if score >= self.min_embedding_score:      # drop weak "junk" matches
                    embedding_results.append((score, i))
            candidate_lists.append(embedding_results)

        candidates = reciprocal_rank_fusion(candidate_lists)

        # STAGE 2: rerank. Each candidate keeps its BEST score across all query versions,
        # so a rewrite like "reconsideration" can rescue a question that said "appeal".
        if rerank and candidates:
            candidate_texts = [self.texts[i] for _, i in candidates]
            best = [float("-inf")] * len(candidates)
            for q in all_queries:
                for score, j in self.reranker.rerank(q, candidate_texts):
                    best[j] = max(best[j], score)

            reranked = []
            for j in range(len(candidates)):
                reranked.append((best[j], candidates[j][1]))   # (best score, real chunk position)
            reranked.sort(reverse=True)
            candidates = reranked

        # Keep the best top_k, and pull the evidence sentences out of each.
        results = []
        for rank, (score, i) in enumerate(candidates[:top_k], start=1):
            chunk = self.chunks[i]
            evidence = extract_evidence(self.reranker, query, chunk.section, chunk.text)
            results.append(SearchResult(rank=rank, score=score, chunk=chunk, evidence=evidence))
        return results
