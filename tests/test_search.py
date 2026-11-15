import pytest

from app.loader import load_chunks
from app.search import SearchEngine

engine = SearchEngine(load_chunks())     # built once, shared by every test


def top_ids(question):
    return [r.chunk.chunk_id for r in engine.search(question, top_k=3)]


@pytest.mark.parametrize("question, expected_id", [
    ("What is the standard timeframe for reconsideration after an adverse determination?",
     "ma_reconsiderations_and_appeals#level-1-reconsideration-decision-timeframes"),
    ("What documentation issues often lead to denials?",
     "denial_documentation_gaps#missing-or-outdated-clinical-notes"),
    ("How long does the plan have to decide a Part B drug request?",
     "ma_organization_determinations#medicare-part-b-drug-requests"),
    ("What are the timeframes for prior-authorization decisions?",
     "ma_organization_determinations#standard-prior-authorization-decision-timeframe"),
])
def test_expected_section_in_top_3(question, expected_id):
    assert expected_id in top_ids(question)


@pytest.mark.xfail(reason="BM25 can't match 'timelines' to 'timeframes' - fix in Phase 2 with embeddings")
def test_synonym_timelines_vs_timeframes():
    expected = "ma_organization_determinations#standard-prior-authorization-decision-timeframe"
    assert expected in top_ids("What are the timelines for prior-authorization decisions?")


def test_unrelated_question_returns_nothing():
    assert engine.search("banana smoothie") == []
