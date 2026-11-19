"""The supervisor + 2 specialists, rebuilt in LangGraph (agents-as-tools).

Same architecture and the SAME prompts as multi_agent.py, so the eval compares frameworks, not prompts:

    lg_supervisor ──ask_policy_agent──► lg_policy    (regulations + date tools)
                  └─ask_workflow_agent─► lg_workflow (SOPs + documentation guide)

Each box is a graph built by build_agent_graph. A specialist graph runs INSIDE a supervisor tool.
"""
from langchain_core.tools import tool

from app.graph_agent import build_agent_graph, calculate_deadline, days_between, run_graph
from app.loader import load_chunks
from app.multi_agent import POLICY_PROMPT, SUPERVISOR_PROMPT, WORKFLOW_PROMPT, search_as_text
from app.observability import setup_logging
from app.search import SearchEngine
from app.tracing import langgraph_callbacks, trace_attributes


# Distinct labels: "supervisor"/"policy"/"workflow" are the plain version's labels,
# and trace_report.py groups traces by the first agent label it sees.
SUPERVISOR_LABEL = "lg_supervisor"
POLICY_LABEL = "lg_policy"
WORKFLOW_LABEL = "lg_workflow"


def build_policy_graph(engine: SearchEngine):
    @tool(parse_docstring=True)
    def search_regulations(query: str) -> str:
        """Search Medicare Advantage regulation summaries.

        Use the documents' terms: 'reconsideration' for a first-level appeal, 'prior authorization', 'expedited'.

        Args:
            query: A short, single-topic search query
        """
        return search_as_text(engine, query, ["regulation_summary"])     # filter fixed in CODE

    return build_agent_graph(POLICY_LABEL, [search_regulations, calculate_deadline, days_between])


def build_workflow_graph(engine: SearchEngine):
    @tool(parse_docstring=True)
    def search_procedures(query: str) -> str:
        """Search the team's internal SOPs and the documentation-gaps guide.

        Args:
            query: A short, single-topic search query
        """
        return search_as_text(engine, query, ["sop", "operational_guide"])   # filter fixed in CODE

    return build_agent_graph(WORKFLOW_LABEL, [search_procedures])


def build_supervisor_graph(engine: SearchEngine, case: str):
    # Built per case: the ask-tools close over `case`, so each specialist sees the full case + one question.
    policy_app = build_policy_graph(engine)
    workflow_app = build_workflow_graph(engine)

    def specialist_input(question: str) -> str:
        return f"CASE:\n{case}\n\nQUESTION FROM THE SUPERVISOR:\n{question}"

    @tool(parse_docstring=True)
    def ask_policy_agent(question: str) -> str:
        """Ask the policy specialist a question about Medicare Advantage rules, timeframes, or deadlines.

        Args:
            question: One focused question
        """
        return run_graph(policy_app, POLICY_LABEL, POLICY_PROMPT, specialist_input(question))

    @tool(parse_docstring=True)
    def ask_workflow_agent(question: str) -> str:
        """Ask the workflow specialist about internal procedures, documentation fixes, or escalation criteria.

        Args:
            question: One focused question
        """
        return run_graph(workflow_app, WORKFLOW_LABEL, WORKFLOW_PROMPT, specialist_input(question))

    return build_agent_graph(SUPERVISOR_LABEL, [ask_policy_agent, ask_workflow_agent])


def run_langgraph_supervisor(engine: SearchEngine, case: str) -> str:
    # Same signature as run_supervisor → plugs into review_case / the eval unchanged.
    app = build_supervisor_graph(engine, case)
    with trace_attributes(SUPERVISOR_LABEL):
        return run_graph(app, SUPERVISOR_LABEL, SUPERVISOR_PROMPT, case, max_steps=6,
                         callbacks=langgraph_callbacks())


if __name__ == "__main__":
    setup_logging()
    engine = SearchEngine(load_chunks())
    case = ("Denial notice dated 2026-10-02 for a lumbar spine MRI. "
            "Denial reason: no evidence of failed conservative treatment. "
            "What is the reconsideration filing deadline, and should this case be escalated?")
    print(build_supervisor_graph(engine, case).get_graph().draw_ascii())
    print(run_langgraph_supervisor(engine, case))
