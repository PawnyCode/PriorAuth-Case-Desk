import sqlite3

from pydantic import BaseModel
from sentence_transformers.util import cos_sim

from app.case_rules import Case
from app.config import settings
from app.review_queue import list_resolved

MIN_SIMILARITY = settings.min_similarity

class PastDecision(BaseModel):
    item_id: int
    service: str
    denial_reason: str
    status: str
    reviewer: str
    reviewer_note: str
    similarity: float

def case_signature(case: Case) -> str:
    # Only the clinical/denial facts. No dates, so "same problem, different month" still matches.
    return f"{case.service}. Denial reason: {case.denial_reason}. {case.details}".strip()

def find_similar_decisions(model, conn: sqlite3.Connection, case: Case,
                           top_k: int = 2, min_similarity: float = MIN_SIMILARITY) -> list[PastDecision]:
    resolved = list_resolved(conn)
    if not resolved:
        return []

    query_vector = model.encode(case_signature(case))
    past_vectors = model.encode([case_signature(item.case) for item in resolved])
    scores = cos_sim(query_vector, past_vectors)[0].tolist()

    ranked = sorted(zip(scores, resolved), key=lambda pair: pair[0], reverse=True)

    found = []
    for score, item in ranked[:top_k]:
        if score < min_similarity:
            break                     # sorted high → low, so everything after is lower too
        found.append(PastDecision(
            item_id=item.id,
            service=item.case.service,
            denial_reason=item.case.denial_reason,
            status=item.status,
            reviewer=item.reviewer or "",
            reviewer_note=item.reviewer_note or "",
            similarity=round(score, 2),
        ))
    return found