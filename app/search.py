from pydantic import BaseModel

from app.bm25 import BM25Index
from app.document import Chunk
from app.tokenizer import tokenize


class SearchResult(BaseModel):
    rank: int
    score: float
    chunk: Chunk


class SearchEngine:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # Search the heading too, not just the text.
        all_tokens = [tokenize(c.section + " " + c.text) for c in chunks]
        self.index = BM25Index(all_tokens)                          # blank 1

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        query_tokens = tokenize(query)                            # blank 2
        results = []
        for rank, (score, i) in enumerate(self.index.search(query_tokens, top_k), start=1):
            results.append(SearchResult(rank=rank, score=score, chunk=self.chunks[i]))  # blank 3
        return results
