import logging
import re
from datetime import date, timedelta

from pydantic import BaseModel
from app.search import SearchEngine

logger = logging.getLogger("opsintel.rules")

RECONSIDERATION_DAYS = 65
URGENT_WINDOW_DAYS = 10

class Case(BaseModel):

    notice_date: date
    today: date
    service: str
    denial_reason: str
    details: str = ""
    in_transition_period: bool = False   # intake checkbox: new enrollee in an active course of treatment
    health_in_jeopardy: bool = False     # intake checkbox: physician says a standard timeframe could seriously jeopardize health

class CaseFacts(BaseModel):
    deadline: date
    days_left: int
    rules_fired: list[str]

def compute_case_facts(case: Case) -> CaseFacts:
    # Deterministic rules: plain Python, 100% reliable, no LLM.
    deadline = case.notice_date + timedelta(days=RECONSIDERATION_DAYS)
    days_left = (deadline - case.today).days

    rules_fired = []
    if days_left < 0:
        rules_fired.append(f"The reconsideration filing deadline passed {-days_left} days ago; "
                           "a good-cause extension is needed.")
    elif days_left <= URGENT_WINDOW_DAYS:
        rules_fired.append(f"The reconsideration filing deadline is within {URGENT_WINDOW_DAYS} "
                           f"calendar days ({days_left} days left).")

    if case.in_transition_period:
        rules_fired.append("The case involves a new enrollee in an active course of treatment "
                           "during the 90-day transition period.")

    if case.health_in_jeopardy:
        rules_fired.append("The treating physician indicates that waiting for a standard decision "
                           "could seriously jeopardize the patient's health.")

    return CaseFacts(deadline=deadline, days_left=days_left, rules_fired=rules_fired)

def case_to_text(case: Case, facts: CaseFacts) -> str:
    # What the agent reads: the case, plus facts it must NOT recalculate.
    rules = "\n".join(f"- {r}" for r in facts.rules_fired) or "- none"
    return (
        f"Today's date: {case.today}\n"
        f"Denial notice date: {case.notice_date}\n"
        f"Service: {case.service}\n"
        f"Denial reason: {case.denial_reason}\n"
        f"Details: {case.details or 'none'}\n\n"
        "VERIFIED FACTS (computed by code; use them as given, do not recalculate):\n"
        f"- Reconsideration filing deadline: {facts.deadline} "
        f"(notice date + {RECONSIDERATION_DAYS} calendar days)\n"
        f"- Days left to file: {facts.days_left}\n"
        f"Escalation rules already triggered:\n{rules}\n\n"
        "What should staff do, what documentation should be added, and should this case be escalated?"
    )

def parse_escalate(answer: str) -> bool | None:
    match = re.search(r"ESCALATE\W*(yes|no)", answer, re.IGNORECASE)
    if not match:
        return None
    return match.group(1).lower() == "yes"

def enforce_escalation(answer: str, facts: CaseFacts) -> str:
    # Guardrail: if a code rule fired, the case escalates, no matter what the LLM wrote.
    if not facts.rules_fired or parse_escalate(answer) is True:
        return answer

    reason = " ".join(facts.rules_fired)
    logger.warning("guardrail_override", extra={"fields": {"rules_fired": len(facts.rules_fired)}})
    override = f"ESCALATE: yes [GUARDRAIL: {reason} The agent had answered:]"

    if parse_escalate(answer) is None:          # no ESCALATE line at all
        return answer + "\n\n" + override
    return re.sub(r"ESCALATE\W*(yes|no)", override + " no", answer, count=1, flags=re.IGNORECASE)

def review_case(engine: SearchEngine, case: Case, agent) -> str:
    # The full pipeline: code facts → agent → code guardrail. Works with ANY agent function.
    facts = compute_case_facts(case)
    answer = agent(engine, case_to_text(case, facts))
    return enforce_escalation(answer, facts)