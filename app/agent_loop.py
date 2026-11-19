import json
import logging
import time

from app.llm import MODEL, get_client
from app.tracing import traced, update_generation, update_span

logger = logging.getLogger("opsintel.agent")


@traced(as_type="generation", capture_input=False, capture_output=False)
def call_llm(client, messages: list, tools: list, label: str, step: int):
    start = time.perf_counter()
    response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    usage = response.usage
    logger.info("llm_call", extra={"fields": {
        "agent": label, "step": step,
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
    }})
    message = response.choices[0].message
    update_generation(
        name=f"{label} step {step}", model=MODEL, input=messages,
        output=message.content or [{"tool": c.function.name, "args": c.function.arguments}
                                   for c in message.tool_calls],
        usage_details={"input": usage.prompt_tokens, "output": usage.completion_tokens},
    )
    return message


@traced(as_type="tool", capture_input=False, capture_output=False)
def call_tool(execute, name: str, args: dict) -> str:
    update_span(name=name, input=args)
    result = execute(name, args)      # for the supervisor, this runs a WHOLE specialist run_loop → nested span
    update_span(output=result)
    return result


@traced(as_type="agent", capture_input=False, capture_output=False)
def run_loop(label: str, system_prompt: str, user_content: str,
             tools: list, execute, max_steps: int = 8) -> str:
    update_span(name=label, input=user_content)
    client = get_client()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    for step in range(1, max_steps + 1):
        message = call_llm(client, messages, tools, label, step)
        messages.append(message)
        if not message.tool_calls:
            update_span(output=message.content)
            return message.content

        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            logger.info("tool_call", extra={"fields": {
                "agent": label, "step": step, "tool": call.function.name, "args": args,
            }})
            result = call_tool(execute, call.function.name, args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    logger.warning("step_limit_reached", extra={"fields": {"agent": label, "max_steps": max_steps}})
    answer = f"The {label} agent reached its step limit without finishing. Escalate this case to a human reviewer."
    update_span(output=answer, level="WARNING")
    return answer
