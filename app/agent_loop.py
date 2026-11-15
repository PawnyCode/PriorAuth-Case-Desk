import json
import logging
import time

from openai import OpenAI

from app.llm import MODEL

logger = logging.getLogger("opsintel.agent")


def run_loop(label: str, system_prompt: str, user_content: str,
             tools: list, execute, max_steps: int = 8) -> str:
    client = OpenAI()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    for step in range(1, max_steps + 1):
        start = time.perf_counter()
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
        logger.info("llm_call", extra={"fields": {
            "agent": label,
            "step": step,
            "latency_ms": round((time.perf_counter() - start) * 1000),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }})

        message = response.choices[0].message
        messages.append(message)
        if not message.tool_calls:
            return message.content

        for call in message.tool_calls:
            args = json.loads(call.function.arguments)
            logger.info("tool_call", extra={"fields": {
                "agent": label, "step": step, "tool": call.function.name, "args": args,
            }})
            result = execute(call.function.name, args)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    logger.warning("step_limit_reached", extra={"fields": {"agent": label, "max_steps": max_steps}})
    return f"The {label} agent reached its step limit without finishing. Escalate this case to a human reviewer."
