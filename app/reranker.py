from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        self.model = CrossEncoder(model_name)           # downloads once (~90 MB), then cached

    def rerank(self, query: str, texts: list[str]) -> list[tuple[float, int]]:
        # Score every (question, text) pair. The model reads both TOGETHER.
        pairs = [(query, t) for t in texts]
        scores = self.model.predict(pairs)

        results = []
        for i in range(len(texts)):
            results.append((float(scores[i]), i))       # i = position in `texts`
        results.sort(reverse=True)
        return results
