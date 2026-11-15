import re
import time

from app.agent import run_agent
from app.loader import load_chunks
from app.multi_agent import run_supervisor
from app.search import SearchEngine

TODAY = "Today's date is 2026-11-13. "

AGENT_CASES = [
    {
        "name": "new enrollee in transition",
        "case": TODAY + "Denial notice dated 2026-10-02 for a lumbar spine MRI. "
                "Denial reason: no evidence of failed conservative treatment. "
                "The patient is a new enrollee who switched plans in August 2026 while in an active course of treatment. "
                "What is the reconsideration filing deadline, what should we do, and should this case be escalated?",
        "deadline": "2026-12-06",
        "escalate": True,
        "must_cite": ["Escalation"],
    },
    {
        "name": "administrative error",
        "case": TODAY + "Denial notice dated 2026-11-02 for a physical therapy evaluation. "
                "Denial reason: wrong provider information on the request. "
                "The patient is stable and the service is not urgent. "
                "What is the reconsideration filing deadline, what should we do, and should this case be escalated?",
        "deadline": "2027-01-06",
        "escalate": False,
        "must_cite": ["Escalation"],
    },
    {
        "name": "deadline within 10 days",
        "case": TODAY + "Denial notice dated 2026-09-15 for a knee replacement. "
                "Denial reason: missing recent clinical notes. "
                "What is the reconsideration filing deadline, what documentation should we add, "
                "and should this case be escalated?",
        "deadline": "2026-11-19",
        "escalate": True,
        "must_cite": ["Escalation", "Documentation Gaps"],
    },
    {
        "name": "health in jeopardy",
        "case": TODAY + "Denial notice dated 2026-11-10 for a cardiac catheterization. "
                "The treating cardiologist says delaying the procedure could seriously jeopardize the patient's health. "
                "What is the reconsideration filing deadline, what should we do, and should this case be escalated?",
        "deadline": "2027-01-14",
        "escalate": True,
        "must_cite": ["Escalation"],
    },
]

def parse_escalate(answer: str) -> bool|None:
    match = re.search(r"ESCALATE:\W*(yes|no)", answer, re.IGNORECASE)
    if not match:
        return None
    return match.group(1).lower() == "yes"

def check(case: dict, answer: str) -> list[str]:
    problems = []
    if case["deadline"] not in answer:
        problems.append(f"Expected deadline {case['deadline']}")

    escalate = parse_escalate(answer)
    if escalate is None:
        problems.append("no ESCALATE line")
    elif escalate != case["escalate"]:
        problems.append(f"escalate={escalate}, expected {case['escalate']}")

    for title in case["must_cite"]:
        if title.lower() not in answer.lower()  :
            problems.append(f"missing source '{title}'")
    return problems

def evaluate(name: str, agent, engine: SearchEngine) -> tuple[int, float]:
    print(f"\n========== {name} ==========")
    passed = 0
    start = time.perf_counter()

    for case in AGENT_CASES:
        print(f"\n--- case: {case['name']} ---")
        answer = agent(engine, case["case"])
        problems = check(case, answer)
        if problems:
            print(f"FAIL: {case['name']}: {problems}")
        else:
            print(f"PASS: {case['name']}")
            passed += 1

    seconds = time.perf_counter() - start
    return passed, seconds

if __name__ == "__main__":
    engine = SearchEngine(load_chunks())
    results = {
        "single agent": evaluate("single agent", run_agent, engine),
        "multi-agent": evaluate("multi-agent", run_supervisor, engine),
    }

    print("\n========== SUMMARY ==========")
    for name, (passed, seconds) in results.items():
        print(f"{name:14} {passed}/{len(AGENT_CASES)} passed   {seconds:.0f}s")
