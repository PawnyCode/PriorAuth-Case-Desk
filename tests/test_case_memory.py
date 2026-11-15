import pytest
from sentence_transformers import SentenceTransformer

from app.case_memory import find_similar_decisions
from app.case_rules import Case
from app.review_queue import add_to_queue, connect, resolve


@pytest.fixture(scope="module")
def model():
    return SentenceTransformer("all-MiniLM-L6-v2")   # loaded once for the whole file


@pytest.fixture
def conn():
    return connect(":memory:")


def make_case(service: str, reason: str) -> Case:
    return Case(notice_date="2026-11-02", today="2026-11-13", service=service, denial_reason=reason)


def add_decision(conn, case: Case, status: str, note: str) -> None:
    item_id = add_to_queue(conn, case, "ESCALATE: yes", "test")
    resolve(conn, item_id, status, reviewer="j.doe", note=note)


def test_finds_the_similar_past_case(model, conn):
    add_decision(conn, make_case("knee replacement", "missing recent clinical notes"),
                 "approved", "Requested notes from the orthopedist")
    add_decision(conn, make_case("physical therapy evaluation", "wrong provider information on the request"),
                 "rejected", "Resubmit with the correct NPI; no appeal needed")

    found = find_similar_decisions(model, conn, make_case("hip replacement", "clinical notes are outdated"))
    assert len(found) == 1
    assert found[0].service == "knee replacement"
    assert found[0].reviewer_note == "Requested notes from the orthopedist"


def test_unrelated_case_finds_nothing(model, conn):
    add_decision(conn, make_case("knee replacement", "missing recent clinical notes"), "approved", "x")
    assert find_similar_decisions(model, conn, make_case("insulin pump", "wrong member ID")) == []


def test_pending_items_are_not_memory(model, conn):
    add_to_queue(conn, make_case("knee replacement", "missing recent clinical notes"), "ESCALATE: yes", "test")
    assert find_similar_decisions(model, conn, make_case("knee replacement", "missing recent clinical notes")) == []
