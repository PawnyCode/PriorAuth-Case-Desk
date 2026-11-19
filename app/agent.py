from app.agent_loop import run_loop
from app.loader import load_chunks
from app.observability import setup_logging
from app.search import SearchEngine
from app.tools import TOOLS, run_tool
from app.tracing import trace_attributes


SYSTEM_PROMPT = """You are OpsIntel, a case-review assistant for healthcare operations staff handling Medicare Advantage prior-authorization denials.

Work through the case step by step using your tools:
- If the case lists VERIFIED FACTS, use them exactly as given. Do not recalculate them.
- Use search_policies to look up every rule or procedure you rely on. Search once per topic.
- If VERIFIED FACTS give the filing deadline, that is the only deadline. Do not calculate any other dates.
- Escalation thresholds (e.g. "within 10 days") and decision timeframes (e.g. "72 hours") are rules: state them in words, never turn them into dates.
- If you must calculate a date that is not given, use calculate_deadline. Never do date math yourself.
- Use days_between to count the days from today to a deadline only if days left is not given. Never count days yourself.
- Base your answer ONLY on what the tools return. If the evidence doesn't cover something, say so.

When you have enough information, write the final answer with these sections:
DEADLINE: the reconsideration filing deadline and the days left
ACTION ITEMS: what staff should do, in order
ESCALATE: yes or no, with the reason
SOURCES: the SOURCE titles you relied on"""


def run_agent(engine: SearchEngine, case: str, max_steps: int = 8) -> str:
    def execute(name: str, args: dict) -> str:
        return run_tool(engine, name, args)

    with trace_attributes("single"):
        return run_loop("single", SYSTEM_PROMPT, case, TOOLS, execute, max_steps)


if __name__ == "__main__":
    setup_logging()
    engine = SearchEngine(load_chunks())
    case = (
        "Denial notice dated 2026-10-02 for a lumbar spine MRI. "
        "Denial reason: no evidence of failed conservative treatment. "
        "The patient is a new enrollee who switched plans in August 2026 while in an active course of treatment. "
        "What is the reconsideration filing deadline, what documentation should we add, "
        "and should this case be escalated?"
    )
    print("CASE", case, "\n")
    print("AGENT STEPS:")
    answer = run_agent(engine, case)
    print("\nFINAL ANSWER:\n")
    print(answer)