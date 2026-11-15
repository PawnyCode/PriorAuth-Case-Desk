from app.llm import generate_answer
from app.loader import load_chunks
from app.search import SearchEngine


def main():
    engine = SearchEngine(load_chunks())
    print(f"OpsIntel: {len(engine.chunks)} chunks indexed. Press Enter on an empty line to quit.")

    while True:
        question = input("\nquestion> ").strip()
        if not question:
            break

        results = engine.search(question)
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
