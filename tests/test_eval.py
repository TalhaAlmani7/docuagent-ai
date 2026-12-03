"""Evaluation tests: the golden set scores honestly, end to end."""

from fastapi.testclient import TestClient

from app import eval as evalmod
from app.main import app

client = TestClient(app)


def test_eval_runs_over_all_golden_questions(samples_ingested, monkeypatch):
    # No LLM: eval uses the chunk fallback, exactly like the live API.
    from app import llm

    monkeypatch.setattr(llm, "generate", lambda prompt: (None, "none"))
    result = evalmod.run_eval()
    assert result["total"] == 18
    assert result["answered_from_docs"] == 18
    assert result["citation_hit_rate"] >= 0.8
    assert len(result["per_question"]) == 18
    for item in result["per_question"]:
        assert item["hit"] == (
            item["expected_document"] in item["retrieved_documents"]
        )


def test_eval_endpoint_returns_summary(samples_ingested, monkeypatch):
    from app import llm

    monkeypatch.setattr(llm, "generate", lambda prompt: (None, "none"))
    resp = client.get("/eval")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 18
    assert body["citation_hit_rate"] >= 0.8


def test_dashboard_renders(samples_ingested, monkeypatch):
    from app import llm

    monkeypatch.setattr(llm, "generate", lambda prompt: (None, "none"))
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "DocuAgent AI" in resp.text
    assert "citation hit rate" in resp.text
    assert "services-and-prices.md" in resp.text
