from app.agent_eval import AGENT_CASES, check

JEOPARDY = next(c for c in AGENT_CASES if c["name"] == "health in jeopardy")

GOOD = """DEADLINE: The reconsideration deadline is 2027-01-14 (65 days from 2026-11-10).
ACTION ITEMS: Request an expedited reconsideration.
ESCALATE: Yes, the cardiologist says delay could seriously jeopardize health.
SOURCES: Escalation SOP"""

# Real failure from run 1: the agent invented a second deadline.
INVENTED = GOOD.replace(
    "(65 days from 2026-11-10).",
    "(65 days from 2026-11-10). Escalate within 10 days, which is 2026-11-20.",
)


def test_good_answer_passes():
    assert check(JEOPARDY, GOOD) == []


def test_invented_date_is_caught():
    assert check(JEOPARDY, INVENTED) == ["unexpected date(s) in DEADLINE: ['2026-11-20']"]


def test_bold_mixed_case_header_still_checked():
    bold = INVENTED.replace("DEADLINE:", "**Deadline:**")
    assert check(JEOPARDY, bold) == ["unexpected date(s) in DEADLINE: ['2026-11-20']"]


def test_missing_section_fails_closed():
    no_header = GOOD.replace("DEADLINE:", "Timeline:")
    assert "no DEADLINE section" in check(JEOPARDY, no_header)
