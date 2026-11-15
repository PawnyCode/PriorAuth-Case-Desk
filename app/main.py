from app.loader import load_chunks
from app.search import SearchEngine


def main():
    engine = SearchEngine(load_chunks())
    print(f"OpsIntel search: {len(engine.chunks)} chunks indexed. Press Enter on an empty line to quit.")

    while True:
        query = input("\nquestion> ").strip()
        if not query:
            break                                  # blank 1: leave the loop

        results = engine.search(query)              # blank 2: run the search

        if not results:
            print("No matching evidence found.")
            continue

        for r in results:
            print(f"[{r.rank}] {r.chunk.citation}  (score {r.score:.2f})")   # blank 3: 2 decimals
            for sentence in r.evidence:
                print("    > " + sentence)

if __name__ == "__main__":
    main()
