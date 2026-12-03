"""DocuAgent AI — grounded question answering.

One function, `answer_question()`, is the single path every surface
uses: POST /ask, the agent's draft step, and the evaluation. That way
the numbers on the dashboard are the numbers the API actually gives.

Rules enforced here:
  * No retrieved chunks  -> "I couldn't find this in the clinic
    documents." Never hallucinate.
  * No LLM reachable     -> return the top passages with a clear note
    that no LLM is connected. Never invent an answer.
  * LLM answer           -> built only from the retrieved passages.
"""

from app import llm, retrieval, store

NOT_FOUND = "I couldn't find this in the clinic documents."
NO_LLM_NOTE = (
    "No LLM is connected, so I cannot write a summary answer. "
    "Here are the most relevant passages from the clinic documents:"
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    passages = "\n\n".join(
        f"[{i + 1}] ({c['document']}) {c['text']}"
        for i, c in enumerate(chunks)
    )
    return (
        "Answer the question using ONLY the passages below. "
        "After the answer, list the passage numbers you used.\n\n"
        f"Passages:\n{passages}\n\nQuestion: {question}"
    )


def citations_for(chunks: list[dict]) -> list[dict]:
    return [
        {
            "document": c["document"],
            "chunk_id": c["chunk_id"],
            "snippet": c["text"][:200],
        }
        for c in chunks
    ]


def answer_question(question: str, top_k: int = 5, log: bool = True) -> dict:
    """Answer one question. Returns {answer, citations, sources_used,
    llm_used} and logs the question for the dashboard (unless this
    call is part of an evaluation run, which must not flood the log)."""
    chunks = retrieval.retrieve(question, top_k=top_k)
    if not chunks:
        result = {
            "answer": NOT_FOUND,
            "citations": [],
            "sources_used": [],
            "llm_used": "none",
        }
        if log:
            store.log_ask(question, result["answer"], [])
        return result

    citations = citations_for(chunks)
    sources_used = sorted({c["document"] for c in chunks})

    text, backend = llm.generate(build_prompt(question, chunks))
    if text:
        result = {
            "answer": text,
            "citations": citations,
            "sources_used": sources_used,
            "llm_used": backend,
        }
    else:
        passages = "\n\n".join(
            f"[{i + 1}] ({c['document']}) {c['text']}"
            for i, c in enumerate(chunks)
        )
        result = {
            "answer": f"{NO_LLM_NOTE}\n\n{passages}",
            "citations": citations,
            "sources_used": sources_used,
            "llm_used": "none",
        }
    if log:
        store.log_ask(question, result["answer"], sources_used)
    return result
