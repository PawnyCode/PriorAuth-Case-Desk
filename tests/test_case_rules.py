from app.case_rules import Case, compute_case_facts, enforce_escalation, parse_escalate


def make_case(notice_date: str, today: str = "2026-11-13", in_transition_period: bool = False) -> Case:
    return Case(notice_date=notice_date, today=today, service="MRI", denial_reason="test",
                in_transition_period=in_transition_period)


def test_deadline_is_notice_plus_65_days():
    facts = compute_case_facts(make_case("2026-10-02"))
    assert str(facts.deadline) == "2026-12-06"


def test_deadline_within_10_days_fires_rule():
    facts = compute_case_facts(make_case("2026-09-15"))
    assert facts.days_left == 6
    assert len(facts.rules_fired) == 1


def test_exactly_10_days_left_fires_rule():
    # Boundary: the SOP says "within 10 calendar days", so 10 itself counts (<=, not <).
    facts = compute_case_facts(make_case("2026-09-19"))
    assert facts.days_left == 10
    assert len(facts.rules_fired) == 1


def test_transition_period_fires_rule_even_with_far_deadline():
    facts = compute_case_facts(make_case("2026-11-02", in_transition_period=True))
    assert facts.days_left > 10
    assert len(facts.rules_fired) == 1
    assert "transition period" in facts.rules_fired[0]


def test_health_in_jeopardy_fires_rule_even_with_far_deadline():
    case = Case(notice_date="2026-11-10", today="2026-11-13", service="cardiac catheterization",
                denial_reason="not medically necessary", health_in_jeopardy=True)
    facts = compute_case_facts(case)
    assert facts.days_left > 10
    assert len(facts.rules_fired) == 1
    assert "jeopardize" in facts.rules_fired[0]


def test_guardrail_escalates_health_in_jeopardy_when_agent_says_no():
    case = Case(notice_date="2026-11-10", today="2026-11-13", service="cardiac catheterization",
                denial_reason="not medically necessary", health_in_jeopardy=True)
    fixed = enforce_escalation("DEADLINE: 2027-01-14\nESCALATE: no, routine case", compute_case_facts(case))
    assert parse_escalate(fixed) is True


def test_far_deadline_fires_no_rule():
    facts = compute_case_facts(make_case("2026-11-02"))
    assert facts.rules_fired == []


def test_guardrail_overrides_a_no():
    facts = compute_case_facts(make_case("2026-09-15"))
    fixed = enforce_escalation("DEADLINE: x\nESCALATE: no, routine case", facts)
    assert parse_escalate(fixed) is True


def test_guardrail_leaves_answer_alone_when_no_rule_fires():
    facts = compute_case_facts(make_case("2026-11-02"))
    answer = "ESCALATE: no, routine case"
    assert enforce_escalation(answer, facts) == answer
