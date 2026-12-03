"""DocuAgent AI — LangGraph agent with a human-approval gate.

The graph is small and real:

    plan -> retrieve -> draft -> (END, waits for a human)

`start_run()` runs plan/retrieve/draft and parks the run in the
`awaiting_approval` state. A human then calls POST /approve:
  * approved=True  -> the graph resumes at `finalize` and the draft
    becomes the final answer.
  * approved=False -> the run is marked `rejected` and the draft is
    never sent.

Runs are stored in SQLite, so the approval step can happen minutes
or hours after the draft was written. If the LLM fails, the draft
step retries once and then falls back to the retrieved passages with
a clear note — a failed LLM never kills the run.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import llm, qa, retrieval, store
from app.textutil import tokenize


class AgentState(TypedDict, total=False):
    question: str
    plan: str
    chunks: list
    draft: str
    citations: list
    approved: bool | None
    final_answer: str
    error: str | None
    stage: str


def _keywords(question: str) -> list[str]:
    return tokenize(question)


def node_plan(state: AgentState) -> AgentState:
    keywords = _keywords(state["question"])
    plan = (
        "Search the clinic documents for: "
        + (", ".join(keywords) if keywords else "the question as written")
        + ". Use only passages that match the question; if none match, "
        "say the documents do not cover it."
    )
    return {"plan": plan, "stage": "planned"}


def node_retrieve(state: AgentState) -> AgentState:
    chunks = retrieval.retrieve(state["question"])
    return {"chunks": chunks, "stage": "retrieved"}


def node_draft(state: AgentState) -> AgentState:
    chunks = state.get("chunks") or []
    if not chunks:
        return {
            "draft": qa.NOT_FOUND,
            "citations": [],
            "stage": "drafted",
        }
    prompt = qa.build_prompt(state["question"], chunks)
    text, backend = None, "none"
    for _attempt in range(2):  # one retry on LLM failure
        text, backend = llm.generate(prompt)
        if text:
            break
    if text:
        draft = text
    else:
        passages = "\n\n".join(
            f"[{i + 1}] ({c['document']}) {c['text']}"
            for i, c in enumerate(chunks)
        )
        draft = (
            f"{qa.NO_LLM_NOTE}\n\n{passages}"
        )
    return {
        "draft": draft,
        "citations": qa.citations_for(chunks),
        "stage": "drafted",
    }


def node_finalize(state: AgentState) -> AgentState:
    if state.get("approved") is True:
        return {
            "final_answer": state.get("draft", ""),
            "stage": "done",
        }
    return {
        "final_answer": (
            "This draft was reviewed by a human and rejected, "
            "so no answer was sent."
        ),
        "stage": "done",
    }


def _route_start(state: AgentState) -> str:
    # A run resumed for approval jumps straight to finalize.
    if state.get("stage") == "finalize":
        return "finalize_node"
    return "plan_node"


def _build_graph():
    # Node names must NOT collide with state keys ("plan", "draft"),
    # or LangGraph refuses to build the graph.
    graph = StateGraph(AgentState)
    graph.add_node("plan_node", node_plan)
    graph.add_node("retrieve_node", node_retrieve)
    graph.add_node("draft_node", node_draft)
    graph.add_node("finalize_node", node_finalize)
    graph.add_conditional_edges(START, _route_start)
    graph.add_edge("plan_node", "retrieve_node")
    graph.add_edge("retrieve_node", "draft_node")
    graph.add_edge("draft_node", END)
    graph.add_edge("finalize_node", END)
    return graph.compile()


_GRAPH = None


def _graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = _build_graph()
    return _GRAPH


def start_run(question: str) -> dict:
    """Run plan -> retrieve -> draft. Returns the stored run in
    `awaiting_approval` state."""
    run = store.create_run(question)
    try:
        result = _graph().invoke(
            {"question": question, "stage": "start", "approved": None}
        )
        return store.update_run(
            run["id"],
            status="awaiting_approval",
            plan=result.get("plan"),
            draft=result.get("draft"),
            citations=result.get("citations") or [],
        )
    except Exception as exc:  # graph failure is a run failure, not a crash
        return store.update_run(
            run["id"], status="failed", error=f"Agent failed: {exc}"
        )


def approve_run(run_id: str, approved: bool) -> dict | None:
    """Resume a run awaiting approval. Returns None if the run does
    not exist; the stored run otherwise."""
    run = store.get_run(run_id)
    if run is None:
        return None
    if run["status"] != "awaiting_approval":
        return run  # already decided; approving twice changes nothing
    try:
        result = _graph().invoke(
            {
                "question": run["question"],
                "plan": run.get("plan"),
                "chunks": [],
                "draft": run.get("draft"),
                "citations": run.get("citations") or [],
                "approved": approved,
                "stage": "finalize",
            }
        )
        return store.update_run(
            run_id,
            status="completed" if approved else "rejected",
            final_answer=result.get("final_answer"),
        )
    except Exception as exc:
        return store.update_run(
            run_id, status="failed", error=f"Approval failed: {exc}"
        )
