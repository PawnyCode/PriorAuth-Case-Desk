import math
from collections import Counter


class BM25Index:
    # ---------- INDEXING: runs once, when the index is created ----------
    def __init__(self, chunk_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1                                    # saturation knob
        self.b = b                                      # length-penalty knob
        self.N = len(chunk_tokens)                      # number of chunks
        self.lengths = [len(t) for t in chunk_tokens]   # length of each chunk
        self.avgdl = sum(self.lengths) / self.N         # average chunk length
        self.tfs = [Counter(t) for t in chunk_tokens]   # word counts for each chunk

        # Document frequency: in how many chunks does each word appear?
        # set(tokens) removes repeats, so a chunk counts once per word.
        df = Counter()
        for tokens in chunk_tokens:
            df.update(set(tokens))

        # IDF for every word, calculated ONCE and saved.
        self.idf = {}
        for word, count in df.items():
            self.idf[word] = math.log(1 + (self.N - count + 0.5) / (count + 0.5))

    # ---------- QUERYING: runs for every question ----------
    def score(self, query_tokens: list[str], i: int) -> float:
        tf = self.tfs[i]
        length_ratio = self.lengths[i] / self.avgdl
        total = 0.0
        for word in query_tokens:
            f = tf[word]
            if f == 0:
                continue        # word not in this chunk: adds nothing (and may not be in self.idf)
            bm25_tf = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length_ratio))
            total = total + bm25_tf * self.idf[word]
        return total

    def search(self, query_tokens: list[str], top_k: int = 3,
               allowed: set[int] | None = None) -> list[tuple[float, int]]:
        # Returns (score, chunk_position) pairs, best first. Chunks scoring 0 are dropped.
        # If `allowed` is given, only those chunk positions are searched (pre-filtering).
        results = []
        for i in range(self.N):
            if allowed is not None and i not in allowed:
                continue
            s = self.score(query_tokens, i)
            if s > 0:
                results.append((s, i))
        results.sort(reverse=True)
        return results[:top_k]
