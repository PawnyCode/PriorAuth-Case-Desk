import json
from collections import Counter, defaultdict
from statistics import mean

from app.observability import LOG_DIR

# Fill these in from the official OpenAI pricing page for your model (USD per 1 million tokens).
# Never hard-code prices from memory: they change.
PRICE_PER_1M_INPUT = 0.0
PRICE_PER_1M_OUTPUT = 0.0


def load_events(path=LOG_DIR / "opsintel.jsonl") -> list[dict]:
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def group_by_trace(events: list[dict]) -> dict[str, list[dict]]:
    traces = defaultdict(list)
    for e in events:
        if e["trace_id"] != "-":          # "-" = logged outside any case
            traces[e["trace_id"]].append(e)
    return traces


def summarize_trace(events: list[dict]) -> dict:
    llm_calls = [e for e in events if e["event"] == "llm_call"]
    return {
        "llm_calls": len(llm_calls),
        "prompt_tokens": sum(e["prompt_tokens"] for e in llm_calls),
        "completion_tokens": sum(e["completion_tokens"] for e in llm_calls),
        "llm_ms": sum(e["latency_ms"] for e in llm_calls),
        "tool_calls": sum(1 for e in events if e["event"] == "tool_call"),
        "guardrail": any(e["event"] == "guardrail_override" for e in events),
        "system": "multi" if any(e.get("agent") == "supervisor" for e in events) else "single",

    }


def main() -> None:
    events = load_events()
    traces = group_by_trace(events)
    if not traces:
        print("No traces yet. Review a case in the app or run the agent eval first.")
        return

    summaries = [summarize_trace(evs) for evs in traces.values()]
    n = len(summaries)

    avg_in = mean(s["prompt_tokens"] for s in summaries)
    avg_out = mean(s["completion_tokens"] for s in summaries)
    avg_cost = (avg_in * PRICE_PER_1M_INPUT + avg_out * PRICE_PER_1M_OUTPUT) / 1_000_000
    overrides = sum(s["guardrail"] for s in summaries)

    print("========== OPSINTEL TRACE REPORT ==========")
    print(f"Cases traced:            {n}")
    print(f"Avg LLM calls per case:  {mean(s['llm_calls'] for s in summaries):.1f}")
    print(f"Avg tool calls per case: {mean(s['tool_calls'] for s in summaries):.1f}")
    print(f"Avg tokens per case:     {avg_in:,.0f} in + {avg_out:,.0f} out")
    print(f"Avg cost per case:       ${avg_cost:.4f}" if PRICE_PER_1M_INPUT else
          "Avg cost per case:       (set PRICE_PER_1M_INPUT/OUTPUT to see this)")
    print(f"Avg LLM time per case:   {mean(s['llm_ms'] for s in summaries) / 1000:.1f}s")
    print(f"Guardrail overrides:     {overrides}/{n} ({overrides / n:.0%})")

    step_latency = defaultdict(list)
    for e in events:
        if e["event"] == "llm_call":
            step_latency[(e["agent"], e["step"])].append(e["latency_ms"])

    print("\nSlowest LLM steps (average):")
    ranked = sorted(step_latency.items(), key=lambda kv: mean(kv[1]), reverse=True)
    for (agent, step), times in ranked[:5]:
        print(f"  {agent:10} step {step}:  {mean(times):6.0f} ms   (n={len(times)})")

    tools = Counter(e["tool"] for e in events if e["event"] == "tool_call")
    print("\nTool usage:")
    for tool, count in tools.most_common():
        print(f"  {tool:22} {count}")
    print("\nBy system:")
    for system in ("single", "multi"):
        group = [s for s in summaries if s["system"] == system]
        if not group:
            continue
        print(f"  {system:7} n={len(group):2}   "
              f"{mean(s['prompt_tokens'] for s in group):,.0f} in + "
              f"{mean(s['completion_tokens'] for s in group):,.0f} out   "
              f"{mean(s['llm_calls'] for s in group):.1f} LLM calls   "
              f"{mean(s['llm_ms'] for s in group) / 1000:.1f}s")



if __name__ == "__main__":
    main()
