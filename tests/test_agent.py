"""Agent tests: draft -> approval gate -> final answer (or rejection)."""

from fastapi.testclient import TestClient

from app import llm
from app.main import app

client = TestClient(app)


def _start_run(question):
    resp = client.post("/ask-agent", json={"question": question})
    assert resp.status_code == 201
    return resp.json()


def test_agent_approve_flow(samples_ingested, monkeypatch):
    monkeypatch.setattr(
        llm, "generate", lambda prompt: ("A check-up costs 2,000 PKR.", "ollama")
    )
    run = _start_run("How much is a check-up?")
    assert run["status"] == "awaiting_approval"
    assert "2,000 PKR" in run["draft"]
    assert run["citations"]

    approved = client.post(
        "/approve", json={"run_id": run["run_id"], "approved": True}
    )
    assert approved.status_code == 200
    body = approved.json()
    assert body["status"] == "completed"
    assert body["final_answer"] == "A check-up costs 2,000 PKR."


def test_agent_reject_flow(samples_ingested, monkeypatch):
    monkeypatch.setattr(
        llm, "generate", lambda prompt: ("A check-up costs 2,000 PKR.", "ollama")
    )
    run = _start_run("How much is a check-up?")
    rejected = client.post(
        "/approve", json={"run_id": run["run_id"], "approved": False}
    )
    assert rejected.status_code == 200
    body = rejected.json()
    assert body["status"] == "rejected"
    assert "rejected" in body["final_answer"].lower()
    assert body["final_answer"] != run["draft"]


def test_agent_double_approve_is_rejected(samples_ingested, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda prompt: ("draft", "ollama"))
    run = _start_run("How much is a check-up?")
    client.post("/approve", json={"run_id": run["run_id"], "approved": True})
    second = client.post(
        "/approve", json={"run_id": run["run_id"], "approved": True}
    )
    assert second.status_code == 400


def test_agent_unknown_run_is_404():
    resp = client.post("/approve", json={"run_id": "nope123", "approved": True})
    assert resp.status_code == 404


def test_agent_no_llm_still_drafts_from_passages(samples_ingested, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda prompt: (None, "none"))
    run = _start_run("How much is whitening?")
    assert run["status"] == "awaiting_approval"
    assert "No LLM is connected" in run["draft"]
    assert "18,000 PKR" in run["draft"]


def test_agent_unknown_topic_drafts_not_found(samples_ingested):
    run = _start_run("quantum flux capacitor")
    assert run["status"] == "awaiting_approval"
    assert run["draft"] == "I couldn't find this in the clinic documents."


def test_get_run_by_id(samples_ingested, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda prompt: ("draft", "ollama"))
    run = _start_run("How much is a check-up?")
    fetched = client.get(f"/runs/{run['run_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["question"] == "How much is a check-up?"
