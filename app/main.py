from app.llm import generate_answer, rewrite_query
from app.loader import load_chunks
from app.search import SearchEngine


def main():
    engine = SearchEngine(load_chunks())
    print(f"OpsIntel: {len(engine.chunks)} chunks indexed. Press Enter on an empty line to quit.")

    while True:
        question = input("\nquestion> ").strip()
        if not question:
            break

        rewrites = rewrite_query(question)
        print(f"(searching also for: {rewrites})")
        results = engine.search(question, top_k=5, extra_queries=rewrites)
        answer = generate_answer(question, results)

        print(f"\nANSWER: {answer.answer}")
        print(f"CONFIDENCE: {answer.confidence}")
        if answer.escalate:
            print(f"ESCALATE TO HUMAN: {answer.escalation_reason}")

        print("\nSOURCES:")
        for n in answer.citations:
            if 1 <= n <= len(results):                 # never trust the LLM's numbers blindly
                r = results[n - 1]
                print(f"  [{n}] {r.chunk.citation}")
                for sentence in r.evidence:
                    print(f"      > {sentence}")


if __name__ == "__main__":
    main()
