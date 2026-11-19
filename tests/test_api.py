from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api import app, get_agent, get_conn, get_engine
from app.config import settings
from app.review_queue import connect

TEST_KEY = "test-key"


def fake_agent_says(answer_text: str):
    def agent(engine, case_text: str) -> str:
        return answer_text
    return agent


def exploding_agent(engine, case_text: str) -> str:
    raise AssertionError("The agent must not run for invalid input")


def days_ago(n: int) -> str:
    # The API uses the real date.today(), so test dates are relative to today.
    return (date.today() - timedelta(days=n)).isoformat()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "api_key", SecretStr(TEST_KEY))      # undone automatically after each test
    db_path = tmp_path / "test.db"

    def test_conn():
        conn = connect(db_path)
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[get_conn] = test_conn
    app.dependency_overrides[get_engine] = lambda: None                      # fake agents don't search
    app.dependency_overrides[get_agent] = lambda: fake_agent_says("ESCALATE: no")
    yield TestClient(app, headers={"X-API-Key": TEST_KEY})             # every request sends the key
    app.dependency_overrides.clear()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_routine_case_is_not_escalated(client):
    # Notice 5 days ago -> deadline 60 days away -> no rule fires, and the agent says no.
    r = client.post("/cases", json={"notice_date": days_ago(5), "service": "physical therapy evaluation",
                                    "denial_reason": "wrong provider information"})
    assert r.status_code == 200
    body = r.json()
    assert body["escalated"] is False
    assert body["item_id"] is None
    assert client.get("/queue").json() == []


def test_deadline_rule_escalates_even_if_agent_says_no(client):
    # Notice 60 days ago -> deadline in 5 days -> the code rule must override the agent's "no".
    r = client.post("/cases", json={"notice_date": days_ago(60), "service": "knee replacement",
                                    "denial_reason": "missing recent clinical notes"})
    body = r.json()
    assert body["escalated"] is True
    queue = client.get("/queue").json()
    assert [q["id"] for q in queue] == [body["item_id"]]
    assert "within 10" in queue[0]["reason"]


def test_response_includes_a_trace_id(client):
    r = client.post("/cases", json={"notice_date": days_ago(5), "service": "x", "denial_reason": "y"})
    assert len(r.json()["trace_id"]) == 8


VALID = {"notice_date": "2026-09-15", "service": "knee replacement", "denial_reason": "missing notes"}


@pytest.mark.parametrize("bad_body", [
    {**VALID, "service": "   "},                                       # blank after stripping
    {**VALID, "servise": "typo"},                                      # unknown field
    {**VALID, "today": "2020-01-01"},                                  # client may not set the date
    {**VALID, "notice_date": "not-a-date"},                            # wrong type
    {k: v for k, v in VALID.items() if k != "denial_reason"},          # missing field
])
def test_invalid_input_is_rejected_before_the_agent_runs(client, bad_body):
    app.dependency_overrides[get_agent] = lambda: exploding_agent
    r = client.post("/cases", json=bad_body)
    assert r.status_code == 422

def test_missing_key_is_rejected(client):
    r = TestClient(app).post("/cases", json=VALID)          # a client WITHOUT the header
    assert r.status_code == 401


def test_wrong_key_is_rejected(client):
    r = TestClient(app, headers={"X-API-Key": "wrong"}).get("/queue")
    assert r.status_code == 401


def test_health_needs_no_key(client):
    assert TestClient(app).get("/health").status_code == 200


def test_server_without_key_fails_closed(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", None)
    assert TestClient(app, headers={"X-API-Key": "anything"}).get("/queue").status_code == 503

