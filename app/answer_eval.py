from app.llm import generate_answer, rewrite_query
from app.loader import load_chunks
from app.search import SearchEngine

# (question, facts the answer must contain, chunk it must cite (or None), should it escalate?)
ANSWER_CASES = [
    ("How long does the plan have to decide a Part B drug request?",
     ["72", "24"], "ma_organization_determinations#medicare-part-b-drug-requests", False),
    ("How many days does a member have to file an appeal?",
     ["65"], "ma_reconsiderations_and_appeals#level-1-filing-a-reconsideration-request", False),
    ("What is the standard decision timeframe for a prior authorization request?",
     ["7 calendar days"], "ma_organization_determinations#standard-prior-authorization-decision-timeframe", False),
    ("How long does the plan have to decide a standard pre-service reconsideration?",
     ["30"], "ma_reconsiderations_and_appeals#level-1-reconsideration-decision-timeframes", False),
    ("How long is the transition period for a new member in an active course of treatment?",
     ["90"], "ma_utilization_management_rules#continuity-of-care-for-new-enrollees", False),
    ("Our patient's reconsideration deadline is in 3 days and the plan has not responded. What should I do?",
     [], "denial_review_escalation_sop#when-to-escalate-to-a-human-reviewer", True),
    # Negative cases: the documents can't answer these, so the system must escalate, not guess.
    ("What is the copay for an MRI under a Humana Gold Plus plan?",
     [], None, True),
    ("What is the weather in Paris?",
     [], None, True),
]


def check_case(engine, question, must_contain, must_cite, should_escalate):
    # Run the full pipeline, exactly as app.main does.
    results = engine.search(question, top_k=5, extra_queries=rewrite_query(question))
    answer = generate_answer(question, results)

    cited_ids = []
    for n in answer.citations:
        if 1 <= n <= len(results):
            cited_ids.append(results[n - 1].chunk.chunk_id)

    problems = []
    for fact in must_contain:
        if fact.lower() not in answer.answer.lower():
            problems.append(f"missing fact '{fact}'")
    if must_cite is not None and must_cite not in cited_ids:
        problems.append(f"did not cite {must_cite}")
    if answer.escalate != should_escalate:
        problems.append(f"escalate was {answer.escalate}, expected {should_escalate}")

    return answer, problems


def main():
    engine = SearchEngine(load_chunks())
    passed = 0

    for question, must_contain, must_cite, should_escalate in ANSWER_CASES:
        answer, problems = check_case(engine, question, must_contain, must_cite, should_escalate)
        if problems:
            print(f"FAIL  {question}")
            for p in problems:
                print(f"        - {p}")
            print(f"        answer: {answer.answer}")
        else:
            passed = passed + 1
            print(f"PASS  {question}")

    print(f"\n{passed}/{len(ANSWER_CASES)} passed")


if __name__ == "__main__":
    main()
