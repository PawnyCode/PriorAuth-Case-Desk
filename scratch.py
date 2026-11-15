from app.loader import load_chunks
from app.tokenizer import tokenize
from app.bm25 import BM25Index

chunks = load_chunks()
index = BM25Index([tokenize(c.text) for c in chunks])

query = "What documentation issues often lead to denials?"
for s, i in index.search(tokenize(query), top_k=5):
    print(round(s, 2), chunks[i].citation)
