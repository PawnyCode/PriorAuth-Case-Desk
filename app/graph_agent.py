import logging
import time
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app import tools as t
from app.agent import SYSTEM_PROMPT
from app.config import settings
from app.llm import MODEL
from app.loader import load_chunks
from app.observability import setup_logging
from app.search import SearchEngine

logger = logging.getLogger("opsintel.agent")
LABEL = "langgraph"

def make_tools(engine: SearchEngine) -> list:
    # parse_docstring=True turns the "Args:" section into per-argument descriptions,
    # so the schema matches the hand-written one in tools.py (including "A short search query").

    @tool(parse_docstring=True)
    def search_policies(query: str,
                        doc_type: Literal["all", "regulation_summary", "sop", "operational_guide"]) -> str:
        """Search Medicare Advantage policy summaries and internal SOPs.

        Use the documents' terminology: say 'reconsideration' for a first-level appeal,
        'prior authorization' for PA, 'expedited' for urgent.
        Call it once per topic; you can call it several times.

        Args:
            query: A short search query
            doc_type: 'regulation_summary' for Medicare rules and deadlines, 'sop' for internal procedures and escalation criteria, 'operational_guide' for what documentation or clinical evidence to add to a case, or 'all' if unsure
        """
        return t.search_policies(engine, query, doc_type)

    @tool(parse_docstring=True)
    def calculate_deadline(start_date: str, days: int) -> str:
        """Add a number of calendar days to a date and return the resulting date.

        Use this for any deadline calculation; never calculate dates yourself.

        Args:
            start_date: Start date in YYYY-MM-DD format
            days: Number of calendar days to add
        """
        return t.calculate_deadline(start_date, days)

    @tool(parse_docstring=True)
    def days_between(start_date: str, end_date: str) -> str:
        """Count the calendar days from start_date to end_date.

        Use it to find how many days remain until a deadline (start_date = today).
        A negative result means the deadline has passed. Never count days yourself.

        Args:
            start_date: Earlier date, YYYY-MM-DD
            end_date: Later date, YYYY-MM-DD
        """
        return t.days_between(start_date, end_date)

    return [search_policies, calculate_deadline, days_between]


def build_graph(engine: SearchEngine):
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set. Put it in .env (local) or in the environment (Docker/Azure).")

    tools = make_tools(engine)
    llm = ChatOpenAI(model=MODEL, api_key=settings.openai_api_key.get_secret_value()).bind_tools(tools, strict=True)


    def call_model(state: MessagesState) -> dict:
        step = sum(isinstance(m, AIMessage) for m in state["messages"]) + 1
        start = time.perf_counter()
        response = llm.invoke(state["messages"])
        usage = response.usage_metadata or {}
        # Same log events as agent_loop.py, so trace_report.py works unchanged.
        logger.info("llm_call", extra={"fields": {
            "agent": LABEL, "step": step,
            "latency_ms": round((time.perf_counter() - start) * 1000),
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
        }})
        for call in response.tool_calls:
            logger.info("tool_call", extra={"fields": {
                "agent": LABEL, "step": step, "tool": call["name"], "args": call["args"],
            }})
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)     # → "tools" or END
    graph.add_edge("tools", "agent")
    return graph.compile()

def run_langgraph_agent(engine: SearchEngine, case: str, max_steps: int = 8) -> str:
    # Same signature as run_agent, so review_case / process_case / the eval accept it unchanged (DI!).
    app = build_graph(engine)
    try:
        result = app.invoke(
            {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(case)]},
            config={"recursion_limit": 2 * max_steps + 1},
        )
    except GraphRecursionError:
        logger.warning("step_limit_reached", extra={"fields": {"agent": LABEL, "max_steps": max_steps}})
        return f"The {LABEL} agent reached its step limit without finishing. Escalate this case to a human reviewer."
    return result["messages"][-1].content

if __name__ == "__main__":
    setup_logging()
    engine = SearchEngine(load_chunks())
    print(build_graph(engine).get_graph().draw_ascii())       # see your graph!
    case = ("Denial notice dated 2026-10-02 for a lumbar spine MRI. "
            "Denial reason: no evidence of failed conservative treatment. "
            "What is the reconsideration filing deadline, and should this case be escalated?")
    print(run_langgraph_agent(engine, case))