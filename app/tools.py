from datetime import date, timedelta
from app.search import SearchEngine

AGENT_TOP_K = 5

def calculate_deadline(start_date: str, days: int) -> str:
    deadline = date.fromisoformat(start_date) + timedelta(days=days)
    return deadline.isoformat()

def search_policies(engine: SearchEngine, query: str, doc_type: str) -> str:
    # Runs OpsIntel's search and returns the evidence as plain text the LLM can read.
    doc_types = None if doc_type == "all" else [doc_type]
    results = engine.search(query, top_k=AGENT_TOP_K, doc_types=doc_types)
    if not results:
        return "No matching evidence found."

    blocks = []
    for r in results:
        blocks.append(f"SOURCE: {r.chunk.citation}\n{r.chunk.text}")
    return "\n\n".join(blocks)



TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_policies",
            "description": "Search Medicare Advantage policy summaries and internal SOPs. "
                           "Use the documents' terminology: say 'reconsideration' for a first-level appeal, "
                           "'prior authorization' for PA, 'expedited' for urgent. "
                           "Call it once per topic; you can call it several times.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A short search query"},
                    "doc_type": {
                        "type": "string",
                        "enum": ["all","regulation_summary", "sop", "operational_guide"],
                         "description": "'regulation_summary' for Medicare rules, 'sop' for internal procedures, "
                                       "'operational_guide' for documentation tips, or 'all'",
                    },
                },
                "required": ["query", "doc_type"],
                "additionalProperties": False,
        },
        "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_deadline",
            "description": "Add a number of calendar days to a date and return the resulting date. "
                           "Use this for any deadline calculation; never calculate dates yourself.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD format"},
                    "days": {"type": "integer", "description": "Number of calendar days to add"},
                },
                "required": ["start_date", "days"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    }
]

#dispatcher: only run tools we defined

def run_tool(engine: SearchEngine, name: str, args: dict) -> str:
    if name == "search_policies":
        return search_policies(engine, args["query"], args["doc_type"])
    if name == "calculate_deadline":
        return calculate_deadline(args["start_date"], args["days"])
    return f"Error: unknown tool {name}"

