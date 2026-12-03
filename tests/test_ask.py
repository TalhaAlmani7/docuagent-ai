"""Ask endpoint tests: LLM answer, no-LLM fallback, not-found.

The real LLM is never called here — `llm.generate` is monkeypatched
to a stub, exactly as the design intends.
"""

from fastapi.testclient import TestClient

from app import llm
from app.main import app

client = TestClient(app)


def test_ask_with_llm_returns_answer_and_citations(samples_ingested, monkeypatch):
    def fake_generate(prompt):
        assert "check-up" in prompt.lower() or "passages" in prompt.lower()
        return "A check-up costs 2,000 PKR.", "ollama"

    monkeypatch.setattr(llm, "generate", fake_generate)
    resp = client.post("/ask", json={"question": "How much is a check-up?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "A check-up costs 2,000 PKR."
    assert body["llm_used"] == "ollama"
    assert body["citations"]
    # The price document must be among the citations (rank order of the
    # top 5 may vary; membership is what the eval scores).
    assert "services-and-prices.md" in [
        c["document"] for c in body["citations"]
    ]
    assert "services-and-prices.md" in body["sources_used"]


def test_ask_without_llm_returns_passages_with_note(samples_ingested, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda prompt: (None, "none"))
    resp = client.post("/ask", json={"question": "How much is a root canal?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["llm_used"] == "none"
    assert "No LLM is connected" in body["answer"]
    assert "20,000 PKR" in body["answer"]  # the passage itself is shown
    assert body["citations"]


def test_ask_unknown_topic_is_not_found(samples_ingested):
    resp = client.post("/ask", json={"question": "quantum flux capacitor"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "I couldn't find this in the clinic documents."
    assert body["citations"] == []
    assert body["sources_used"] == []


def test_ask_empty_question_is_rejected(samples_ingested):
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400
