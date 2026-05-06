"""
LangGraph corrective RAG graph.

Topology
--------

          ┌──────────────┐
  START ──▶   retrieve   │
          └──────┬───────┘
                 │
          ┌──────▼───────┐
          │    grade     │
          └──────┬───────┘
                 │
         ┌───────▼────────────┐
         │  is_relevant?      │
         │  yes ──▶ generate  │──▶ END
         │  no  ──▶ retry?    │
         └────────────────────┘
                 │ (retry_count < MAX_RETRIES)
          ┌──────▼───────┐
          │   retrieve   │  (loop back)
          └──────────────┘
                 │ (retry_count >= MAX_RETRIES)
                 ▼
              generate   ──▶ END  (best-effort answer with empty context)

The retry loop protects against degenerate cases (all chunks graded irrelevant)
while the MAX_RETRIES cap prevents infinite looping.  On the final retry we
fall through to generate anyway — better to produce an "I couldn't find
relevant context" answer than to silently fail.

Usage
-----
    from backend.graph import build_graph
    from backend.embeddings import EmbeddingManager
    from backend.vector_store import VectorStore
    from backend.llm_provider import LLMProvider

    graph = build_graph(
        vector_store=VectorStore(),
        embedding_manager=EmbeddingManager(),
        llm=LLMProvider(provider="ollama", model="mistral").get_llm(),
    )

    result = graph.invoke({"question": "What is the refund policy?"})
    print(result["generation"])
    print(result["citations"])
"""

from __future__ import annotations

import functools
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, StateGraph

from backend.embeddings import EmbeddingManager
from backend.nodes import generate_node, grade_documents_node, retrieve_node
from backend.state import GraphState
from backend.vector_store import VectorStore

# Maximum retrieve→grade cycles before forcing a generate pass.
MAX_RETRIES = 2


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------


def _route_after_grading(state: GraphState) -> Literal["generate", "retrieve", "generate_fallback"]:
    """
    Decide what to do after the grading node runs.

    Returns:
        "generate"         — at least one relevant doc, proceed normally.
        "retrieve"         — no relevant docs yet, retry retrieval.
        "generate_fallback"— no relevant docs and retries exhausted; generate
                             a best-effort "not enough context" answer.
    """
    if state["is_relevant"]:
        return "generate"

    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retrieve"

    return "generate_fallback"


def _increment_retry(state: GraphState) -> dict:
    """
    Tiny pass-through node that bumps retry_count before looping back to retrieve.

    Kept separate from retrieve_node so retry accounting stays out of the
    retrieval logic.
    """
    return {"retry_count": state.get("retry_count", 0) + 1}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph(
    vector_store: VectorStore,
    embedding_manager: EmbeddingManager,
    llm: BaseChatModel,
) -> StateGraph:
    """
    Construct and compile the corrective RAG StateGraph.

    Dependencies (vector_store, embedding_manager, llm) are injected here via
    functools.partial so the node functions themselves remain pure and testable.

    Args:
        vector_store:      Populated VectorStore instance.
        embedding_manager: Loaded (or lazy) EmbeddingManager instance.
        llm:               Any BaseChatModel — Ollama, OpenAI, or Anthropic.

    Returns:
        A compiled LangGraph runnable.  Call .invoke({"question": "..."}) or
        .stream({"question": "..."}) on it.
    """
    # Bind dependencies into each node function via partial.
    # The resulting callables have signature (state: GraphState) -> dict,
    # which is what LangGraph expects.
    bound_retrieve = functools.partial(
        retrieve_node,
        vector_store=vector_store,
        embedding_manager=embedding_manager,
    )
    bound_grade = functools.partial(grade_documents_node, llm=llm)
    bound_generate = functools.partial(generate_node, llm=llm)

    # ------------------------------------------------------------------
    # Graph definition
    # ------------------------------------------------------------------
    workflow = StateGraph(GraphState)

    # Nodes
    workflow.add_node("retrieve", bound_retrieve)
    workflow.add_node("grade", bound_grade)
    workflow.add_node("increment_retry", _increment_retry)
    workflow.add_node("generate", bound_generate)
    # Fallback generate is the same function — routing label differs only for
    # clarity; both land at the same node implementation.
    workflow.add_node("generate_fallback", bound_generate)

    # Edges — deterministic
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_edge("increment_retry", "retrieve")
    workflow.add_edge("generate", END)
    workflow.add_edge("generate_fallback", END)

    # Conditional edge after grading
    workflow.add_conditional_edges(
        "grade",
        _route_after_grading,
        {
            "generate": "generate",
            "retrieve": "increment_retry",
            "generate_fallback": "generate_fallback",
        },
    )

    return workflow.compile()


# ---------------------------------------------------------------------------
# Convenience factory — reads provider / model from environment
# ---------------------------------------------------------------------------


def build_graph_from_env() -> StateGraph:
    """
    Convenience wrapper that reads provider / model from environment variables
    and builds the graph with default VectorStore and EmbeddingManager.

    Environment variables used:
        DEFAULT_PROVIDER  (default: "ollama")
        DEFAULT_MODEL     (default: "mistral")

    Returns:
        Compiled graph, ready to invoke.
    """
    import os

    from backend.llm_provider import LLMProvider

    provider = os.getenv("DEFAULT_PROVIDER", "ollama")
    model = os.getenv("DEFAULT_MODEL", "mistral")

    llm = LLMProvider(provider=provider, model=model).get_llm()

    return build_graph(
        vector_store=VectorStore(),
        embedding_manager=EmbeddingManager(),
        llm=llm,
    )
