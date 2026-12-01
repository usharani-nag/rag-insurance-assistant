"""
LangGraph version of the policy RAG.

Flow:
    START -> retrieve -> generate -> check --(ok)--> END
                ^                       |
                +------(retry)----------+   (max MAX_ATTEMPTS)

Install:
    pip install langgraph

Save in the same folder as main.py (it reuses main.py's stages).
"""

from typing import List, TypedDict
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from main import (
    build_vectorstore,
    generate_answer,
    get_llm,
    load_embedding_model,
    load_pdf,
    split_documents,
)

MAX_ATTEMPTS = 3
BASE_K = 6
K_STEP = 4  # each retry retrieves more chunks

GRADER_PROMPT = """You are checking an answer about an insurance policy.
Context:
{context}

Answer:
{answer}

Is every claim in the answer supported by the context?
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""


# ---------------------------------------------------------------- STATE
class RAGState(TypedDict, total=False):
    question: str
    docs: List[Document]
    answer: str
    attempts: int
    verdict: str  # "done" or "retry"


# -------------------------------------------------------------- BUILDER
def build_graph(vectorstore):
    # ---- Node 1: retrieve (retrieves more chunks on each retry)
    def retrieve_node(state: RAGState) -> RAGState:
        attempts = state.get("attempts", 0) + 1
        k = BASE_K + K_STEP * (attempts - 1)
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 3, "lambda_mult": 0.5},
        )
        docs = retriever.invoke(state["question"])
        pages = sorted({d.metadata.get("page", 0) + 1 for d in docs})
        print(f"[retrieve] attempt {attempts}, k={k}, pages={pages}")
        return {"docs": docs, "attempts": attempts}

    # ---- Node 2: generate
    def generate_node(state: RAGState) -> RAGState:
        answer = generate_answer(state["question"], state["docs"])
        print("[generate] answer produced")
        return {"answer": answer}

    # ---- Node 3: check (decides whether to accept or retry)
    def check_node(state: RAGState) -> RAGState:
        answer = state["answer"]
        context = "\n\n".join(d.page_content for d in state["docs"])

        not_found = "not found in the policy documents" in answer.lower()
        if not_found:
            verdict_text = "NOT_FOUND"
        else:
            grade = get_llm().invoke(
                GRADER_PROMPT.format(context=context, answer=answer)
            ).content.strip().upper()
            verdict_text = "UNSUPPORTED" if "UNSUPPORTED" in grade else "SUPPORTED"

        needs_retry = verdict_text in ("NOT_FOUND", "UNSUPPORTED")
        verdict = (
            "retry"
            if needs_retry and state["attempts"] < MAX_ATTEMPTS
            else "done"
        )
        print(f"[check] {verdict_text} -> {verdict}")
        return {"verdict": verdict}

    # ---- Routing function for the conditional edge
    def route_after_check(state: RAGState) -> str:
        return state["verdict"]

    # ---- Wire the graph
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("check", check_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges(
        "check",
        route_after_check,
        {"retry": "retrieve", "done": END},
    )
    return graph.compile()


# ------------------------------------------------------------------ MAIN
def main():
    documents = load_pdf()
    chunks = split_documents(documents)
    embedding_model = load_embedding_model()
    vectorstore = build_vectorstore(chunks, embedding_model)

    app = build_graph(vectorstore)

    print("\nAsk about the policy (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        result = app.invoke({"question": question, "attempts": 0})
        print("\n================ ANSWER ================")
        print(result["answer"])
        print(f"\n(attempts used: {result['attempts']})")


if __name__ == "__main__":
    main()