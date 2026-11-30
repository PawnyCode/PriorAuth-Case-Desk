from app.llm import GroundedAnswer, apply_escalation_rules


def answer(**overrides) -> GroundedAnswer:
    fields = {"answer": "x", "citations": [1], "confidence": "high", "escalate": False, "escalation_reason": ""}
    return GroundedAnswer(**{**fields, **overrides})


def test_grounded_confident_answer_is_not_escalated():
    assert apply_escalation_rules(answer()).escalate is False


def test_low_confidence_is_escalated():
    assert apply_escalation_rules(answer(confidence="low")).escalate is True


def test_no_citations_is_escalated_even_with_high_confidence():
    # Real failure: "the evidence does not include copay amounts", rated confidence=high, no citations, escalate=False.
    fixed = apply_escalation_rules(answer(citations=[], confidence="high"))
    assert fixed.escalate is True
    assert "Ungrounded" in fixed.escalation_reason


def test_rules_never_remove_an_escalation():
    kept = apply_escalation_rules(answer(escalate=True, escalation_reason="deadline at risk"))
    assert kept.escalate is True
    assert kept.escalation_reason == "deadline at risk"
