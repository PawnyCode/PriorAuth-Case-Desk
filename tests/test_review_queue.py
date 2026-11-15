import pytest

from app.case_rules import Case
from app.review_queue import add_to_queue, connect, get_item, list_pending, process_case, resolve


def make_case() -> Case:
    return Case(notice_date="2026-09-15", today="2026-11-13", service="knee replacement",
                denial_reason="missing recent clinical notes")


@pytest.fixture
def conn():
    # A fresh in-memory database for every test: fast, isolated, never touches the real file.
    return connect(":memory:")


def test_added_item_is_pending(conn):
    item_id = add_to_queue(conn, make_case(), "ESCALATE: yes", "deadline within 10 days")
    pending = list_pending(conn)
    assert [i.id for i in pending] == [item_id]
    assert pending[0].case.service == "knee replacement"     # the Case survives the JSON round trip


def test_resolved_item_leaves_the_queue_but_keeps_its_record(conn):
    item_id = add_to_queue(conn, make_case(), "ESCALATE: yes", "deadline within 10 days")
    resolve(conn, item_id, "approved", reviewer="j.doe", note="Filed expedited reconsideration")
    assert list_pending(conn) == []
    item = get_item(conn, item_id)
    assert item.status == "approved"
    assert item.reviewer == "j.doe"


def test_decision_cannot_be_overwritten(conn):
    item_id = add_to_queue(conn, make_case(), "ESCALATE: yes", "reason")
    resolve(conn, item_id, "approved", reviewer="j.doe")
    with pytest.raises(ValueError):
        resolve(conn, item_id, "rejected", reviewer="someone.else")


def test_reviewer_is_required(conn):
    item_id = add_to_queue(conn, make_case(), "ESCALATE: yes", "reason")
    with pytest.raises(ValueError):
        resolve(conn, item_id, "approved", reviewer="  ")

def fake_agent_says(answer_text: str):
    # Builds a fake agent that always returns the same text. No API calls, no cost.
    def agent(engine, case_text: str) -> str:
        return answer_text
    return agent


def make_routine_case() -> Case:
    return Case(notice_date="2026-11-02", today="2026-11-13", service="physical therapy evaluation",
                denial_reason="wrong provider information")


def test_routine_case_is_not_queued(conn):
    answer, item_id = process_case(None, make_routine_case(), fake_agent_says("ESCALATE: no"), conn)
    assert item_id is None
    assert list_pending(conn) == []


def test_agent_escalation_is_queued(conn):
    answer, item_id = process_case(None, make_routine_case(), fake_agent_says("ESCALATE: yes"), conn)
    assert get_item(conn, item_id).reason == "The agent recommended escalation."


def test_guardrail_escalation_is_queued_even_if_agent_says_no(conn):
    # make_case() has a deadline 6 days away: the code rule must win over the agent.
    answer, item_id = process_case(None, make_case(), fake_agent_says("ESCALATE: no"), conn)
    assert item_id is not None
    assert "within 10" in get_item(conn, item_id).reason


def test_unclear_answer_is_queued(conn):
    answer, item_id = process_case(None, make_routine_case(), fake_agent_says("I'm not sure."), conn)
    assert item_id is not None

