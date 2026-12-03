"""Upload endpoint tests: happy path, bad types, empty files."""

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import make_pdf_bytes

client = TestClient(app)


def test_upload_txt_document():
    resp = client.post(
        "/documents",
        files={"file": ("notes.txt", b"Tooth pain help. Call the clinic.", "text/plain")},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["filename"] == "notes.txt"
    assert body["chunks"] >= 1

    listed = client.get("/documents").json()["documents"]
    assert any(d["filename"] == "notes.txt" for d in listed)


def test_upload_pdf_document():
    pdf = make_pdf_bytes("Root canal costs 20000 PKR for a back tooth.")
    resp = client.post(
        "/documents",
        files={"file": ("price.pdf", pdf, "application/pdf")},
    )
    assert resp.status_code == 201
    assert resp.json()["chunks"] >= 1


def test_upload_unsupported_type_is_rejected():
    resp = client.post(
        "/documents",
        files={"file": ("photo.png", b"\x89PNG fake", "image/png")},
    )
    assert resp.status_code == 400
    assert "pdf" in resp.json()["detail"].lower()


def test_upload_empty_file_is_rejected():
    resp = client.post(
        "/documents",
        files={"file": ("empty.txt", b"   \n  ", "text/plain")},
    )
    assert resp.status_code == 400


def test_upload_twice_renames_instead_of_overwriting():
    for _ in range(2):
        resp = client.post(
            "/documents",
            files={"file": ("dup.txt", b"Clinic hours are 9 to 8.", "text/plain")},
        )
        assert resp.status_code == 201
    names = [d["filename"] for d in client.get("/documents").json()["documents"]]
    assert "dup.txt" in names
    assert any(n.startswith("dup-") for n in names)


def test_ingest_samples_endpoint(samples_ingested):
    # The fixture already ingested them, so the endpoint must skip all 5.
    resp = client.post("/documents/ingest-samples")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ingested"] == []
    assert len(body["skipped"]) == 5
