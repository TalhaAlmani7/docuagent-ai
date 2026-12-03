"""Ingestion tests: text extraction and chunking rules."""

import pytest

from app import ingest
from tests.conftest import make_pdf_bytes


def test_chunk_text_short_text_is_one_chunk():
    assert ingest.chunk_text("hello world") == ["hello world"]


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(200))  # ~1400 chars
    chunks = ingest.chunk_text(text, size=500, overlap=100)
    assert len(chunks) >= 3
    assert all(len(c) <= 500 for c in chunks)
    # Overlap: the tail of one chunk reappears at the start of the next.
    assert chunks[0][-20:] in chunks[1][:120]
    # No word is cut in half at a chunk boundary.
    for chunk in chunks:
        assert not chunk.startswith(" ") and not chunk.endswith(" ")


def test_chunk_text_never_loops_on_long_words():
    text = "x" * 2000  # one giant word, no spaces at all
    chunks = ingest.chunk_text(text, size=500, overlap=100)
    assert chunks
    # Every chunk is a slice of the original, none is empty, the first
    # starts at the beginning and the last ends at the end.
    for chunk in chunks:
        assert chunk and chunk in text
    assert chunks[0] == text[:500]
    assert text.endswith(chunks[-1])
    assert len(chunks) >= 4  # 2000 chars in ~500-char windows


def test_extract_text_txt_and_md(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("  Hello   clinic\n", encoding="utf-8")
    assert ingest.extract_text(path) == "Hello clinic"
    md = tmp_path / "note.md"
    md.write_text("# Title\nSome text.", encoding="utf-8")
    assert "Some text." in ingest.extract_text(md)


def test_extract_text_pdf(tmp_path):
    path = tmp_path / "price.pdf"
    path.write_bytes(make_pdf_bytes("Root canal costs 20000 PKR."))
    assert "Root canal costs 20000 PKR." in ingest.extract_text(path)


def test_extract_text_empty_file_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No readable text"):
        ingest.extract_text(path)


def test_ingest_samples_loads_five_documents(samples_ingested):
    assert len(samples_ingested["ingested"]) == 5
    assert samples_ingested["skipped"] == []
    # Second run is idempotent.
    again = ingest.ingest_samples()
    assert again["ingested"] == []
    assert len(again["skipped"]) == 5
