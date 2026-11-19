import argparse
import re
import sys
import time

from app.agent import run_agent
from app.case_rules import Case, parse_escalate, review_case
from app.graph_agent import run_langgraph_agent
from app.graph_supervisor import run_langgraph_supervisor
from app.loader import load_chunks
from app.multi_agent import run_supervisor
from app.observability import setup_logging, start_trace
from app.search import SearchEngine
from app.tracing import flush_tracing


TODAY = "2026-11-13"
RUNS = 3   # each case runs this many times, because LLM agents are non-deterministic
AGENTS = {"single": run_agent, "multi": run_supervisor,
          "langgraph": run_langgraph_agent, "langgraph_multi": run_langgraph_supervisor}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


AGENT_CASES = [
    {
        "name": "new enrollee in transition",
        "case": Case(notice_date="2026-10-02", today=TODAY, service="lumbar spine MRI",
                     denial_reason="no evidence of failed conservative treatment",
                     details="New enrollee who switched plans in August 2026 while in an active course of treatment.",
                     in_transition_period=True),
        "deadline": "2026-12-06",
        "escalate": True,
        "must_cite": ["Escalation"],
    },
    {
        "name": "administrative error",
        "case": Case(notice_date="2026-11-02", today=TODAY, service="physical therapy evaluation",
                     denial_reason="wrong provider information on the request",
                     details="The patient is stable and the service is not urgent."),
        "deadline": "2027-01-06",
        "escalate": False,
        "must_cite": ["Escalation"],
    },
    {
        "name": "deadline within 10 days",
        "case": Case(notice_date="2026-09-15", today=TODAY, service="knee replacement",
                     denial_reason="missing recent clinical notes"),
        "deadline": "2026-11-19",
        "escalate": True,
        "must_cite": ["Escalation", "Documentation Gaps"],
    },
    {
        "name": "health in jeopardy",
        "case": Case(notice_date="2026-11-10", today=TODAY, service="cardiac catheterization",
                     denial_reason="not medically necessary",
                     details="The treating cardiologist says delaying the procedure could seriously "
                             "jeopardize the patient's health.",
                     health_in_jeopardy=True),
        "deadline": "2027-01-14",
        "escalate": True,
        "must_cite": ["Escalation"],
    },
]


# A header must start a line; \W* allows "**", "###", "-" before it; re.I allows any case.
SECTION = re.compile(
    r"^\W*DEADLINE\b(.*?)(?=^\W*(?:ACTION ITEMS|ESCALATE|SOURCES)\b|\Z)",
    re.S | re.I | re.M,
)


def deadline_section(answer: str) -> str | None:
    # None = section not found (different from an empty section), so check() can fail closed.
    m = SECTION.search(answer)
    return m.group(1) if m else None


def check(case: dict, answer: str) -> list[str]:
    problems = []
    if case["deadline"] not in answer:
        problems.append(f"Expected deadline {case['deadline']}")

    # Negative check: the DEADLINE section may only mention the real deadline, the notice date and today.
    section = deadline_section(answer)
    if section is None:
        problems.append("no DEADLINE section")           # fail closed: can't check = fail
    else:
        allowed = {case["deadline"], str(case["case"].notice_date), str(case["case"].today)}
        invented = set(DATE.findall(section)) - allowed
        if invented:
            problems.append(f"unexpected date(s) in DEADLINE: {sorted(invented)}")

    escalate = parse_escalate(answer)
    if escalate is None:
        problems.append("no ESCALATE line")
    elif escalate != case["escalate"]:
        problems.append(f"escalate={escalate}, expected {case['escalate']}")

    for title in case["must_cite"]:
        if title.lower() not in answer.lower()  :
            problems.append(f"missing source '{title}'")
    return problems

def evaluate(name: str, agent, engine: SearchEngine) -> tuple[dict, float]:
    print(f"\n========== {name} ==========")
    case_passes = {}
    start = time.perf_counter()

    for case in AGENT_CASES:
        case_passes[case["name"]] = 0
        for run in range(1, RUNS + 1):
            print(f"\n--- case: {case['name']} (run {run}/{RUNS}) ---")
            start_trace()                     # one trace_id per eval run, so each run's logs group together
            answer = review_case(engine, case["case"], agent)
            problems = check(case, answer)
            if problems:
                print(f"FAIL: {case['name']}: {problems}")
            else:
                print(f"PASS: {case['name']}")
                case_passes[case["name"]] += 1

    seconds = time.perf_counter() - start
    return case_passes, seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the agent eval.")
    parser.add_argument("--agents", nargs="+", choices=list(AGENTS), default=list(AGENTS),
                        help="Which agents to evaluate (default: all)")
    parser.add_argument("--min-pass-rate", type=float, default=None,
                        help="Exit with code 1 if any agent scores below this (e.g. 0.75)")
    args = parser.parse_args()

    setup_logging()
    engine = SearchEngine(load_chunks())
    results = {name: evaluate(name, AGENTS[name], engine) for name in args.agents}
    flush_tracing()

    total = len(AGENT_CASES) * RUNS
    print("\n========== SUMMARY ==========")
    for name, (case_passes, seconds) in results.items():
        passed = sum(case_passes.values())
        print(f"{name:14} {passed}/{total} passed ({passed / total:.0%})   {seconds / total:.0f}s per case")
        for case_name, n in case_passes.items():
            flag = "" if n == RUNS else "  <- flaky" if n > 0 else "  <- always fails"
            print(f"    {case_name:28} {n}/{RUNS}{flag}")

    if args.min_pass_rate is not None:
        below = [name for name, (case_passes, _) in results.items()
                 if sum(case_passes.values()) / total < args.min_pass_rate]
        if below:
            print(f"\nEVAL GATE FAILED: {below} below {args.min_pass_rate:.0%}")
            sys.exit(1)
        print(f"\nEVAL GATE PASSED (all agents >= {args.min_pass_rate:.0%})")

