import re
from pathlib import Path

from app.document import Chunk, Document

# The corpus folder, found relative to THIS file (app/loader.py -> app -> OpsIntel),
# so it works no matter which folder you run Python from.
CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


def parse_front_matter(raw: str) -> tuple[dict, str]:
    lines = raw.splitlines()

    # No header: the whole text is body.
    if not lines or lines[0].strip() != "---":
        return {}, raw

    meta = {}
    # Start at line 1 (skip the opening "---"). start=1 keeps i equal to the
    # real position in `lines`, so lines[i + 1:] below is correct.
    for i, line in enumerate(lines[1:], start=1):
        # Closing "---": everything after it is the body.
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).strip()
            return meta, body

        # "key: value" line. Split at the first colon only, so values that
        # contain colons (e.g. "source: 42 CFR 422.566: section") stay whole.
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()

    # Loop ended without finding the closing "---".
    raise ValueError("Front matter starts with '---' but is never closed")


def load_document(path: Path) -> Document:
    text = path.read_text(encoding='utf-8')
    meta, body = parse_front_matter(text)
    return Document(
        doc_id=path.stem,
        title=meta.get("title"),
        doc_type=meta.get("doc_type"),
        source=meta.get("source"),
        content=body,
    )


def make_slug(text: str) -> str:
    # "Level 1: Filing a request" -> "level-1-filing-a-request"
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_document(doc: Document) -> list[Chunk]:
    # Step 1: group the lines under their "## " heading.
    sections = []                       # list of (heading, lines) pairs
    current_heading = "Introduction"    # for any text before the first heading
    current_lines = []

    for line in doc.content.splitlines():
        if line.startswith("## "):
            # A new heading: save the section we were building, start a new one.
            sections.append((current_heading, current_lines))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    sections.append((current_heading, current_lines))   # don't forget the last one

    # Step 2: turn each section into a Chunk.
    chunks = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue    # skip empty sections (e.g. no text before the first heading)

        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{make_slug(heading)}",
                doc_id=doc.doc_id,
                doc_title=doc.title,
                doc_type=doc.doc_type, 
                section=heading,
                text=text,
            )
        )
    return chunks


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Document]:
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {corpus_dir}")

    documents = []
    for path in sorted(corpus_dir.glob("*.md")):    # every .md file, in a fixed order
        documents.append(load_document(path))
    return documents


def load_chunks(corpus_dir: Path = CORPUS_DIR) -> list[Chunk]:
    chunks = []
    for doc in load_corpus(corpus_dir):
        chunks.extend(chunk_document(doc))    # extend: add every chunk from this doc
    return chunks
