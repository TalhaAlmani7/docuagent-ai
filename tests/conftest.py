"""Pytest fixtures for DocuAgent AI.

Every test runs against a fresh temporary data directory and the
fake (hash-based) embedding model, so the suite never downloads or
loads sentence-transformers and never touches the real database.
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolated_data(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DOCUAGENT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("DOCUAGENT_FAKE_EMBEDDINGS", "1")
    # Drop any cached BM25 index and eval result from a previous test.
    from app import eval as evalmod
    from app import retrieval

    retrieval.reset_cache()
    evalmod._CACHE["result"] = None
    evalmod._CACHE["at"] = 0.0
    return data_dir


@pytest.fixture()
def samples_ingested(_isolated_data):
    """Ingest the 5 sample clinic documents. Returns the report."""
    from app import ingest

    return ingest.ingest_samples()


def make_pdf_bytes(text: str) -> bytes:
    """Build a minimal valid PDF containing one line of text.

    Hand-crafted so the PDF tests do not need reportlab.
    """
    content = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = []
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    objects.append(
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"
    )
    objects.append(
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
        + content + b"\nendstream"
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(out)
