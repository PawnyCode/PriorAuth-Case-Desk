import json
from datetime import date, timedelta

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # load environment variables from .env file
client = OpenAI()  # create an OpenAI client using the API key from the environment
MODEL = 'gpt-4.1-mini'  # specify the model to use


def calculate_deadline(start_date: str, days: int) -> str:
    deadline = date.fromisoformat(start_date) + timedelta(days=days)
    return deadline.isoformat()

TOOLS = [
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
        },
    }
]

messages = [
    {"role": "user", "content": "A denial notice is dated 2026-10-02. The member has 65 calendar days "
                                "to file a reconsideration. What is the last day to file?"},
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=TOOLS,
)
message = response.choices[0].message

print("STEP 1: the LLM replied")
print(" text:     ", message.content)
print(" tool calls", message.tool_calls)

messages.append(message)

for call in message.tool_calls or []:
    args = json.loads(call.function.arguments)    # JSON string → dict
    result = calculate_deadline(**args)           # run the REAL function
    print("\nSTEP 2: we ran", call.function.name, args, "→", result)

    messages.append({
        "role": "tool",
        "tool_call_id": call.id,                  # which request this result answers
        "content": result,
    })

final = client.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
print("\nSTEP 3: final answer")
print("  ", final.choices[0].message.content)