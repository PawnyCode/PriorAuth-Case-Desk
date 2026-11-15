import json

from openai import OpenAI
from app.llm import MODEL               # importing app.llm also loads the API key from .env
from app.loader import load_chunks
from app.search import SearchEngine
from app.tools import TOOLS, calculate_deadline, AGENT_TOP_K, days_between


DEADLINE_TOOL = next(t for t in TOOLS if t["function"]["name"] == "calculate_deadline")
DAYS_TOOL = next(t for t in TOOLS if t["function"]["name"] == "days_between")



def run_loop(label: str, system_prompt: str, user_content: str,
             tools: list, execute, max_steps: int = 8) -> str:
    client = OpenAI()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
        )
        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            return message.content

        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            print(f"  step {step}: {call.function.name} {args}")
            result = execute(call.function.name, args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return f"The {label} agent reached its step limit without finishing. Escalate this case to a human reviewer."

def search_as_text(engine: SearchEngine, query: str, doc_types: list[str]) -> str:
    results = engine.search(query, top_k=AGENT_TOP_K, doc_types=doc_types)
    if not results:
        return "No matching evidence found."

    blocks = [f"SOURCE: {r.chunk.citation}\n{r.chunk.text}" for r in results]
    return "\n\n".join(blocks)

def search_tool(name: str, description: str) -> dict:
    # A search tool with only a query. The document filter is fixed in CODE, not chosen by the LLM.
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A short, single-topic search query"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }

def ask_tool(name: str, description: str) -> dict:
    # A tool that takes a question and returns an answer. The LLM can call it multiple times.
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "One focused question"}},
                "required": ["question"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }

SPECIALIST_RULES = """If the case lists VERIFIED FACTS, use them exactly as given. Do not recalculate them.
Answer ONLY from what your tools return. If the evidence doesn't answer the question, say so.
Search once per topic, with short single-topic queries.
End your answer with a line starting "SOURCES:" listing every SOURCE title you relied on."""

# ======================================================================
# 3. Specialist: policy agent (Medicare regulations only)
# ======================================================================

POLICY_PROMPT = f"""You are the policy specialist. You know Medicare Advantage regulations: deadlines, timeframes, coverage and appeal rules.
Use calculate_deadline for every date calculation; never do date math yourself.
If the case gives today's date, use days_between to report how many days remain until each deadline.
Answer only the rules-and-deadlines part of the question; procedures and escalation belong to the workflow specialist.

{SPECIALIST_RULES}"""

REGULATION_SEARCH = search_tool(
    "search_regulations",
    "Search Medicare Advantage regulation summaries. Use the documents' terms: "
    "'reconsideration' for a first-level appeal, 'prior authorization', 'expedited'.",
)

def ask_policy_agent(engine: SearchEngine, case:str, question: str) -> str:
    def execute(name: str, args: dict) -> str:
        if name == "search_regulations":
            return search_as_text(engine, args["query"], ["regulation_summary"])
        if name == "calculate_deadline":
            return calculate_deadline(args["start_date"], args["days"])
        if name == "days_between":
            return days_between(args["start_date"], args["end_date"])
        return f"Error: unknown tool '{name}'."
    
    user_content = f"CASE:\n{case}\n\nQUESTION FROM THE SUPERVISOR:\n{question}"
    return run_loop("policy", POLICY_PROMPT, user_content, [REGULATION_SEARCH, DEADLINE_TOOL, DAYS_TOOL], execute)


# ======================================================================
# 4. Specialist: workflow agent (internal SOPs + documentation guide only)
# ======================================================================

WORKFLOW_PROMPT = f"""You are the workflow specialist. You know the team's internal procedures:
how to fix documentation gaps, how to prepare appeals and peer-to-peer reviews, and when to escalate.
{SPECIALIST_RULES}"""

PROCEDURE_SEARCH = search_tool(
    "search_procedures",
    "Search the team's internal SOPs and the documentation-gaps guide.",
)


def ask_workflow_agent(engine: SearchEngine, case: str, question: str) -> str:
    def execute(name: str, args: dict) -> str:
        if name == "search_procedures":
            return search_as_text(engine, args["query"], ["sop", "operational_guide"])
        return f"Error: unknown tool '{name}'."

    user_content = f"CASE:\n{case}\n\nQUESTION FROM THE SUPERVISOR:\n{question}"
    return run_loop("workflow", WORKFLOW_PROMPT,user_content, [PROCEDURE_SEARCH], execute)

# ======================================================================
# 5. The supervisor
# ======================================================================

SUPERVISOR_PROMPT = """You are the OpsIntel supervisor for Medicare Advantage prior-authorization denial cases.
You do not search documents yourself. Instead:
1. Break the case into focused questions.
2. Ask the policy agent about Medicare rules and deadlines (one question at a time).
3. Ask the workflow agent about internal procedures, documentation fixes, and escalation criteria.
4. Combine their answers. Use only what the specialists told you.

Final answer format:
DEADLINE: the key date(s) and how they were calculated
ACTION ITEMS: what staff should do, in order
ESCALATE: yes or no, with the reason
SOURCES: every source title the specialists listed"""

SUPERVISOR_TOOLS = [
    ask_tool("ask_policy_agent",
             "Ask the policy specialist a question about Medicare Advantage rules, timeframes, or deadlines."),
    ask_tool("ask_workflow_agent",
             "Ask the workflow specialist about internal procedures, documentation fixes, or escalation criteria."),
]

def run_supervisor(engine: SearchEngine, case: str) -> str:
    def execute(name: str, args: dict) -> str:
        if name == "ask_policy_agent":
            return ask_policy_agent(engine, case, args["question"])
        if name == "ask_workflow_agent":
            return ask_workflow_agent(engine, case, args["question"])
        return f"Error: unknown tool '{name}'."

    return run_loop("supervisor", SUPERVISOR_PROMPT, case, SUPERVISOR_TOOLS, execute, max_steps=6)

if __name__ == "__main__":
    engine = SearchEngine(load_chunks())
    case = (
        "Denial notice dated 2026-10-02 for a lumbar spine MRI. "
        "Denial reason: no evidence of failed conservative treatment. "
        "The patient is a new enrollee who switched plans in August 2026 while in an active course of treatment. "
        "What is the reconsideration filing deadline, what documentation should we add, "
        "and should this case be escalated?"
    )
    print("CASE:", case, "\n")
    print("AGENT STEPS:")
    answer = run_supervisor(engine, case)
    print("\nFINAL ANSWER:\n")
    print(answer)