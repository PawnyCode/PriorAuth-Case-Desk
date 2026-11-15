import json

from openai import OpenAI

from app.llm import MODEL               # importing app.llm also loads the API key from .env
from app.loader import load_chunks
from app.search import SearchEngine
from app.tools import TOOLS, run_tool


SYSTEM_PROMPT = """You are OpsIntel, a case-review assistant for healthcare operations staff handling Medicare Advantage prior-authorization denials.

Work through the case step by step using your tools:
- If the case lists VERIFIED FACTS, use them exactly as given. Do not recalculate them.
- Use search_policies to look up every rule or procedure you rely on. Search once per topic.
- Use calculate_deadline for every date calculation. Never do date math yourself.
- Use days_between to count the days from today to each deadline. Never count days yourself.
- Base your answer ONLY on what the tools return. If the evidence doesn't cover something, say so.

When you have enough information, write the final answer with these sections:
DEADLINE: the key date(s) and how they were calculated
ACTION ITEMS: what staff should do, in order
ESCALATE: yes or no, with the reason
SOURCES: the SOURCE titles you relied on"""


def run_agent(engine: SearchEngine, case: str, max_steps: int = 8) -> str:
    client = OpenAI()
    messages = [                                                   # PLURAL: the whole conversation
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": case},
    ]

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        message = response.choices[0].message                     # SINGULAR: the LLM's reply (was missing)
        messages.append(message)                                   # keep it in the history (was missing)

        # No tool requests means the agent is finished.
        if not message.tool_calls:
            return message.content

        # Otherwise run every tool it asked for, and add each result to the history.
        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            print(f"  step {step}: {call.function.name} {args}")  # watch the agent think (was missing)
            result = run_tool(engine, call.function.name, args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # Guardrail: never loop forever. Fail safe and hand off to a human.
    return "The agent reached its step limit without finishing. Escalate this case to a human reviewer."


if __name__ == "__main__":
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