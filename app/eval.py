"""DocuAgent AI — evaluation against the golden dataset.

`docs-samples/golden.jsonl` holds question / expected_document /
expected_answer triples, each grounded in one of the five sample
documents. Evaluation runs the real ask path for every question and
scores it:

  * hit — the expected document appears among the returned citations.
  * citation_hit_rate — hits / total.
  * answered_from_docs — questions that got an answer grounded in the
    documents (a hit, or an answer that is not the not-found message).

The evaluation uses whatever LLM is configured; with no LLM it uses
the same chunk-fallback the API uses, so the numbers are always the
numbers the live system would give.
"""

import json
import time

from app import config, qa

_CACHE: dict = {"at": 0.0, "result": None}
CACHE_SECONDS = 300  # the dashboard reuses a recent eval; /eval forces fresh


def load_golden() -> list[dict]:
    path = config.samples_dir() / "golden.jsonl"
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def run_eval(force: bool = False) -> dict:
    now = time.monotonic()
    if (
        not force
        and _CACHE["result"] is not None
        and now - _CACHE["at"] < CACHE_SECONDS
    ):
        return _CACHE["result"]
    golden = load_golden()
    per_question = []
    hits = 0
    answered = 0
    for item in golden:
        # log=False: evaluation must not flood the dashboard's question log.
        result = qa.answer_question(item["question"], log=False)
        retrieved_docs = [c["document"] for c in result["citations"]]
        hit = item["expected_document"] in retrieved_docs
        if hit:
            hits += 1
        if result["answer"] != qa.NOT_FOUND:
            answered += 1
        per_question.append(
            {
                "question": item["question"],
                "expected_document": item["expected_document"],
                "expected_answer": item["expected_answer"],
                "retrieved_documents": retrieved_docs,
                "hit": hit,
                "answer": result["answer"][:500],
                "llm_used": result["llm_used"],
            }
        )
    total = len(golden)
    result = {
        "total": total,
        "answered_from_docs": answered,
        "hits": hits,
        "citation_hit_rate": round(hits / total, 3) if total else 0.0,
        "per_question": per_question,
    }
    _CACHE["result"] = result
    _CACHE["at"] = time.monotonic()
    return result
