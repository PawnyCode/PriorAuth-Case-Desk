from app.loader import load_chunks

chunks = load_chunks()
print(len(chunks))

for chunk in chunks:
    if "72 hours" in chunk.text:
        print(chunk.citation)
