"""Hybrid retrieval tests: the right document wins, nonsense finds nothing."""

from app import retrieval


def test_retrieval_finds_price_document(samples_ingested):
    results = retrieval.retrieve("How much does a root canal cost?")
    assert results
    assert results[0]["document"] == "services-and-prices.md"
    assert "root canal" in results[0]["text"].lower()


def test_retrieval_finds_hours_document(samples_ingested):
    results = retrieval.retrieve("What time does the clinic open on Saturday?")
    assert results
    docs = [r["document"] for r in results]
    assert "hours-and-location.md" in docs


def test_retrieval_finds_insurance_document(samples_ingested):
    results = retrieval.retrieve("Does insurance cover fillings?")
    assert results
    assert results[0]["document"] == "insurance.md"


def test_retrieval_returns_top_five_with_citation_fields(samples_ingested):
    results = retrieval.retrieve("appointment cancellation policy")
    assert 1 <= len(results) <= 5
    for r in results:
        assert {"chunk_id", "document", "text", "rrf_score"} <= set(r)
        assert r["text"]


def test_retrieval_nothing_relevant_returns_empty(samples_ingested):
    assert retrieval.retrieve("quantum flux capacitor warp drive") == []
    assert retrieval.retrieve("what is the capital of France") == []


def test_retrieval_empty_corpus_returns_empty():
    assert retrieval.retrieve("anything at all") == []
