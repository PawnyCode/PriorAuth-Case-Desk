import re

from app.reranker import Reranker


def split_sentences(text: str) -> list[str]:
    flat = text.replace("\n", " ")                       # join lines into one string
    sentences = re.split(r"(?<=[.!?])\s+", flat)         # cut after . ! or ?
    return [s.strip() for s in sentences if s.strip()]  # drop empty pieces


def extract_evidence(reranker: Reranker, query: str, section: str, text: str,
                     max_sentences: int = 2) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    # Score each sentence WITH its heading, so sentences like "it must do so..." keep their context.
    scored = reranker.rerank(query, [section + ": " + s for s in sentences])

    keep = [scored[0][1]]                     # always keep the single best sentence
    for score, j in scored[1:max_sentences]:
        if score > 0:                         # extra sentences only if clearly relevant
            keep.append(j)

    keep.sort()                               # put them back in reading order
    return [sentences[j] for j in keep]
