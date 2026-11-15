from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from app.search import SearchResult

MODEL = "gpt-4.1-mini"

# Load the API key from OpsIntel/.env, found relative to THIS file
# (same idea as CORPUS_DIR), so it works no matter where you run from.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[int]                          # evidence numbers used, e.g. [1, 3]
    confidence: Literal["high", "medium", "low"]
    escalate: bool                                # send to a human reviewer?
    escalation_reason: str


SYSTEM_PROMPT = """You are OpsIntel, an assistant for healthcare operations staff who handle Medicare Advantage prior-authorization denials.

Answer the question using ONLY the numbered evidence provided. Rules:
- Every factual statement in your answer must be supported by the evidence. Cite it with its number, like [1] or [2].
- Do not use outside knowledge, even if you believe it is correct. The evidence may reflect newer rules than you know.
- If the evidence does not answer the question, say so plainly and do not guess.
- Keep the answer short and practical for operations staff.

Set the other fields like this:
- citations: the evidence numbers you actually used.
- confidence: "high" if the evidence states the answer directly; "medium" if the answer needs some interpretation or combining; "low" if the evidence only partly answers it or does not answer it.
- escalate: true if confidence is low, or if the question involves a specific patient's case, a possible compliance violation, or a deadline at risk. Otherwise false.
- escalation_reason: one short sentence if escalate is true, otherwise an empty string."""


def build_prompt(question: str, results: list[SearchResult]) -> str:
    parts = []
    for n, r in enumerate(results, start=1):
        parts.append(f"[{n}] {r.chunk.citation}\n{r.chunk.text}")
    return "EVIDENCE:\n\n" + "\n\n".join(parts) + f"\n\nQUESTION: {question}"


def generate_answer(question: str, results: list[SearchResult]) -> GroundedAnswer:
    # No evidence at all: don't call the LLM. It could only guess.
    if not results:
        return GroundedAnswer(
            answer="I couldn't find any evidence in the policy documents for this question.",
            citations=[],
            confidence="low",
            escalate=True,
            escalation_reason="No relevant evidence was found.",
        )

    client = OpenAI()
    response = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, results)},
        ],
        response_format=GroundedAnswer,
    )

    parsed = response.choices[0].message.parsed
    if parsed is None:          # the model refused or returned nothing usable
        return GroundedAnswer(
            answer="The assistant could not produce an answer for this question.",
            citations=[],
            confidence="low",
            escalate=True,
            escalation_reason="The model did not return a valid answer.",
        )
    return parsed
    