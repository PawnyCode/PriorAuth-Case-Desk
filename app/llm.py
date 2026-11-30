from pathlib import Path
from typing import Literal
import openai
from app.config import settings
from openai import OpenAI
from pydantic import BaseModel

from app.search import SearchResult

MODEL = settings.llm_model

def get_client() -> OpenAI:
    # The ONE place an OpenAI client is created. Fails with a clear message if the key is missing.
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set. Put it in .env (local) or in the environment (Docker/Azure).")
    return OpenAI(api_key=settings.openai_api_key.get_secret_value())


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

    client = get_client()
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
    return apply_escalation_rules(parsed)


def apply_escalation_rules(parsed: GroundedAnswer) -> GroundedAnswer:
    # Code guardrails on top of the model's own judgment. They can only ADD an escalation, never remove one.
    if parsed.confidence == "low" and not parsed.escalate:
        parsed.escalate = True
        parsed.escalation_reason = "Low confidence: the evidence does not clearly answer the question."
    # Grounding rule: the prompt requires a citation for every fact, so an answer that cites no evidence is not
    # grounded. Self-rated confidence can't be trusted here (the model sometimes rates "high" while saying the
    # evidence doesn't answer the question), so this check doesn't depend on it.
    if not parsed.citations and not parsed.escalate:
        parsed.escalate = True
        parsed.escalation_reason = "Ungrounded: the answer cites no evidence."
    return parsed

class SearchQueries(BaseModel):
    queries: list[str]


REWRITE_PROMPT = """You turn questions from healthcare operations staff into search queries for a library of Medicare Advantage policy documents and internal SOPs.

Write 1 to 3 short search queries that use the terminology these documents use. Staff often use everyday words; translate them, for example:
- an "appeal" of a plan's denial -> "reconsideration" (the first level of appeal)
- "prior auth" or "PA" -> "prior authorization"
- "fast-track" or "urgent" -> "expedited"
- "the doctor" -> "treating physician"
Keep the original meaning. Do not answer the question."""


def rewrite_query(question: str) -> list[str]:
    # Returns extra search queries in the documents' vocabulary.
    # If anything goes wrong, return [] so search still runs with the original question.
    try:
        client = get_client()
        response = client.chat.completions.parse(
            model=MODEL,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": question},
            ],
            response_format=SearchQueries,
        )
    except openai.APIError:
        return []

    parsed = response.choices[0].message.parsed
    if parsed is None:
        return []
    return parsed.queries[:3]          # never more than 3, even if the model writes more
