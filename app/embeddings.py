from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


class EmbeddingIndex:
    # ---------- INDEXING: runs once ----------
    def __init__(self, texts: list[str], model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)     # load the AI model
        self.vectors = self.model.encode(texts)           # every chunk → 384 numbers, ONCE

    # ---------- QUERYING: runs for every question ----------
    def search(self, query: str, top_k: int = 3,
               allowed: set[int] | None = None) -> list[tuple[float, int]]:
        query_vector = self.model.encode(query)           # the question → 384 numbers
        scores = cos_sim(query_vector, self.vectors)[0]   # one similarity score per chunk

        results = []
        for i in range(len(scores)):
            if allowed is not None and i not in allowed:
                continue
            results.append((scores[i].item(), i))
        results.sort(reverse=True)
        return results[:top_k]

