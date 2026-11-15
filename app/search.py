from pydantic import BaseModel

from app.bm25 import BM25Index
from app.document import Chunk
from app.embeddings import EmbeddingIndex
from app.hybrid import reciprocal_rank_fusion
from app.reranker import Reranker
from app.tokenizer import tokenize
from app.evidence import extract_evidence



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
               doc_types: list[str] | None = None) -> list[SearchResult]:
        # Metadata filter: which chunk positions may be searched? None = all of them.
        allowed = None
        if doc_types is not None:
            allowed = {i for i, c in enumerate(self.chunks) if c.doc_type in doc_types}

        # STAGE 1a: each retriever proposes its top 10 candidates.
        bm25_results = self.bm25.search(tokenize(query), top_k=10, allowed=allowed)

        embedding_results = []
        for score, i in self.embeddings.search(query, top_k=10, allowed=allowed):
            if score >= self.min_embedding_score:      # drop weak "junk" matches
                embedding_results.append((score, i))

        # STAGE 1b: merge both lists by rank -> up to 20 candidates.
        candidates = reciprocal_rank_fusion([bm25_results, embedding_results])

        # STAGE 2: the reranker reads (question, candidate) pairs and re-orders them.
        if rerank and candidates:
            candidate_texts = [self.texts[i] for _, i in candidates]
            reranked = []
            for score, j in self.reranker.rerank(query, candidate_texts):
                chunk_position = candidates[j][1]       # j = position in candidates -> real chunk position
                reranked.append((score, chunk_position))
            candidates = reranked

        # Keep the best top_k, and pull the evidence sentences out of each.
        results = []
        for rank, (score, i) in enumerate(candidates[:top_k], start=1):
            chunk = self.chunks[i]
            evidence = extract_evidence(self.reranker, query, chunk.section, chunk.text)
            results.append(SearchResult(rank=rank, score=score, chunk=chunk, evidence=evidence))
        return results
