from app.bm25 import BM25Index
from app.embeddings import EmbeddingIndex
from app.loader import load_chunks
from app.tokenizer import tokenize

chunks = load_chunks()
texts = [c.section + " " + c.text for c in chunks]

bm25 = BM25Index([tokenize(t) for t in texts])
emb = EmbeddingIndex(texts)

questions = [
    "What are the timelines for prior-authorization decisions?",
    "deadline to file a reconsideration",
    "What documentation issues often lead to denials?",
    "banana smoothie",
]

for q in questions:
    print("QUESTION:", q)
    print("  BM25:")
    for score, i in bm25.search(tokenize(q)):
        print("    ", round(score, 2), chunks[i].chunk_id)
    print("  EMBEDDINGS:")
    for score, i in emb.search(q):
        print("    ", round(score, 3), chunks[i].chunk_id)
    print()
