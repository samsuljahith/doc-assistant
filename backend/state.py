"""
LangGraph state schema.

GraphState is the single shared dict that every node reads from and writes
partial updates to.  LangGraph merges each node's return dict into the
accumulated state automatically — nodes only need to return the keys they
changed.

Field lifecycle:
  question        set by caller → read by retrieve_node
  retrieved_docs  set by retrieve_node → read by grade_documents_node
  relevant_docs   set by grade_documents_node → read by generate_node
  is_relevant     set by grade_documents_node → read by the routing edge
  retry_count     incremented by the retry edge → prevents infinite loops
  generation      set by generate_node → returned to caller
  citations       set by generate_node → returned to caller
"""

from __future__ import annotations

from typing import TypedDict


class GraphState(TypedDict):
    """Shared state passed between all nodes in the corrective RAG graph."""

    # The user's question — set once by the caller, never mutated.
    question: str

    # Raw results from the vector store (list of {"text", "metadata", "distance"}).
    retrieved_docs: list[dict]

    # Subset of retrieved_docs that the grader LLM judged relevant.
    relevant_docs: list[dict]

    # The final answer string produced by the generator node.
    generation: str

    # Structured citation objects: [{"source": str, "page_number": int|str}]
    citations: list[dict]

    # How many retrieval+grade cycles have run — guards against infinite loops.
    retry_count: int

    # True if at least one relevant doc survived grading; drives routing logic.
    is_relevant: bool
