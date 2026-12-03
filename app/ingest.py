"""DocuAgent AI — document ingestion.

Extract plain text from an uploaded file, split it into overlapping
chunks, embed the chunks, and store them. Supported formats: .pdf
(pypdf), .txt and .md (plain text). Anything else is rejected before
it reaches this module.
"""

from pathlib import Path

import numpy as np

from app import embeddings, store

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def extract_text(path: Path) -> str:
    """Return the plain text of a file, or raise ValueError if empty."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        text = "\n".join(parts)
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    text = " ".join(text.split())
    if not text.strip():
        raise ValueError(f"No readable text found in {path.name}")
    return text


def chunk_text(text: str, size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks of about `size` characters.

    Chunks break on word boundaries so words are never cut in half.
    Overlap keeps a sentence that straddles a boundary searchable in
    both neighbouring chunks.
    """
    text = " ".join(text.split())
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        if end >= len(text):
            chunks.append(text[start:])
            break
        # Break at the last space inside the window so words stay whole.
        cut = text.rfind(" ", start, end)
        if cut <= start:
            cut = end
        chunks.append(text[start:cut])
        # Next window starts `overlap` chars before this cut, but always
        # moves forward so the loop can never stall.
        start = max(cut + 1 - overlap, start + 1)
    return [c for c in chunks if c.strip()]


def ingest_file(path: Path, filename: str) -> dict:
    """Extract, chunk, embed and store one file already on disk.

    Returns {"doc_id", "filename", "chunks"}. Raises ValueError on
    empty or unreadable files.
    """
    text = extract_text(path)
    chunks = chunk_text(text)
    vectors = embeddings.embed_texts(chunks)
    doc = store.add_document(
        filename, str(path), path.stat().st_size
    )
    store.add_chunks(doc["id"], chunks, list(vectors))
    return {"doc_id": doc["id"], "filename": filename, "chunks": len(chunks)}


def ingest_samples() -> dict:
    """Ingest the 5 sample clinic documents from docs-samples/.

    Idempotent: a document whose filename is already in the database
    is skipped, so re-running this never duplicates the corpus.
    """
    from app import config

    ingested: list[str] = []
    skipped: list[str] = []
    for path in sorted(config.samples_dir().glob("*.md")):
        if path.name == "README.md":
            continue  # documentation, not corpus
        if store.get_document_by_filename(path.name):
            skipped.append(path.name)
            continue
        ingest_file(path, path.name)
        ingested.append(path.name)
    return {"ingested": ingested, "skipped": skipped}
