"""
LangGraph node functions for the corrective RAG pipeline.

Each function accepts a GraphState snapshot and returns a *partial* state dict
containing only the keys it modified.  LangGraph merges this into the
accumulated state automatically.

Node dependency graph:
  retrieve_node → grade_documents_node → generate_node
                         ↑                      |
                         └──── retry edge ───────┘  (if not is_relevant)

All nodes are plain functions (not methods) so they can be passed directly to
StateGraph.add_node().  Dependencies (vector_store, embedding_manager, llm)
are injected via functools.partial in graph.py — keeping this module free of
global state.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage

from backend.state import GraphState

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from backend.embeddings import EmbeddingManager
    from backend.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------


def retrieve_node(
    state: GraphState,
    *,
    vector_store: "VectorStore",
    embedding_manager: "EmbeddingManager",
) -> dict:
    """
    Embed the question and retrieve the top-k most similar document chunks.

    Args:
        state:             Current graph state — reads "question".
        vector_store:      Injected VectorStore instance.
        embedding_manager: Injected EmbeddingManager instance.

    Returns:
        {"retrieved_docs": list[dict]}
        Each dict has: "text", "metadata" (source, page_number, …), "distance".
    """
    question_vector = embedding_manager.embed_query(state["question"])
    results = vector_store.query(question_vector)
    return {"retrieved_docs": results}


# ---------------------------------------------------------------------------
# Node: grade_documents
# ---------------------------------------------------------------------------

# System prompt kept deliberately short — we only need a binary yes/no signal.
_GRADE_SYSTEM = (
    "You are a relevance grader. "
    "Decide whether a document chunk is useful for answering a question. "
    "Reply with exactly one word: yes or no."
)


def _is_chunk_relevant(llm: "BaseChatModel", question: str, chunk_text: str) -> bool:
    """
    Ask the LLM whether *chunk_text* helps answer *question*.

    Returns True when the model responds with a string starting with 'yes'
    (case-insensitive).  Any other response — including errors — is treated
    as not relevant so the pipeline degrades gracefully.
    """
    human_msg = (
        f"Question: {question}\n\n"
        f"Document chunk:\n{chunk_text}\n\n"
        "Is this chunk relevant to the question? (yes / no)"
    )
    try:
        response = llm.invoke(
            [
                SystemMessage(content=_GRADE_SYSTEM),
                HumanMessage(content=human_msg),
            ]
        )
        answer = response.content.strip().lower()
        return answer.startswith("yes")
    except Exception:  # noqa: BLE001 — degrade gracefully on LLM errors
        return False


def grade_documents_node(
    state: GraphState,
    *,
    llm: "BaseChatModel",
) -> dict:
    """
    Grade each retrieved chunk for relevance and filter down to useful ones.

    Calls the LLM once per chunk with a minimal yes/no prompt.  This is the
    "corrective" step in corrective RAG — it prevents the generator from
    being fed noisy or off-topic context.

    Args:
        state: Reads "question" and "retrieved_docs".
        llm:   Injected chat model (any BaseChatModel provider).

    Returns:
        {
            "relevant_docs": list[dict],   # filtered subset
            "is_relevant":   bool,          # True if any doc survived grading
        }
    """
    question = state["question"]
    relevant: list[dict] = []

    for doc in state["retrieved_docs"]:
        if _is_chunk_relevant(llm, question, doc["text"]):
            relevant.append(doc)

    return {
        "relevant_docs": relevant,
        "is_relevant": len(relevant) > 0,
    }


# ---------------------------------------------------------------------------
# Node: generate
# ---------------------------------------------------------------------------

_GENERATE_SYSTEM = """\
You are a document assistant. Answer the question using ONLY the provided context.
For each factual claim, cite the source using the format [Source: filename, page N].
If the context does not contain enough information to answer, say so clearly.
Do not fabricate information that is not in the context."""


def _build_context_block(relevant_docs: list[dict]) -> str:
    """
    Serialise relevant docs into a single numbered context block for the prompt.

    Each chunk is prefixed with its source and page so the model can produce
    accurate inline citations.
    """
    lines: list[str] = []
    for i, doc in enumerate(relevant_docs, start=1):
        meta = doc.get("metadata", {})
        source = meta.get("source", "unknown")
        page = meta.get("page_number", "N/A")
        page_label = "" if page == "null" else f", page {page}"
        lines.append(f"[{i}] Source: {source}{page_label}")
        lines.append(doc["text"].strip())
        lines.append("")   # blank line between chunks
    return "\n".join(lines)


def _extract_citations(relevant_docs: list[dict]) -> list[dict]:
    """
    Build a deduplicated list of citation objects from the docs that were used.

    Returns a list of {"source": str, "page_number": int | str} dicts,
    unique by (source, page_number) pair, sorted by source then page.
    """
    seen: set[tuple] = set()
    citations: list[dict] = []

    for doc in relevant_docs:
        meta = doc.get("metadata", {})
        source = meta.get("source", "unknown")
        page = meta.get("page_number", "N/A")
        # Normalise ChromaDB's "null" string back to a readable label.
        if page == "null":
            page = "N/A"

        key = (source, str(page))
        if key not in seen:
            seen.add(key)
            citations.append({"source": source, "page_number": page})

    return sorted(citations, key=lambda c: (c["source"], str(c["page_number"])))


def generate_node(
    state: GraphState,
    *,
    llm: "BaseChatModel",
) -> dict:
    """
    Generate a cited answer from the relevant document chunks.

    Builds a structured prompt with a numbered context block, then invokes
    the LLM.  Source citations are extracted from the metadata of the docs
    that were passed in — they don't depend on the model reliably including
    them in the output.

    Args:
        state: Reads "question" and "relevant_docs".
        llm:   Injected chat model (any BaseChatModel provider).

    Returns:
        {
            "generation": str,          # full answer text
            "citations":  list[dict],   # [{"source": str, "page_number": ...}]
        }
    """
    question = state["question"]
    relevant_docs = state["relevant_docs"]

    context_block = _build_context_block(relevant_docs)

    human_msg = (
        f"Context:\n{context_block}\n"
        f"Question: {question}"
    )

    response = llm.invoke(
        [
            SystemMessage(content=_GENERATE_SYSTEM),
            HumanMessage(content=human_msg),
        ]
    )

    return {
        "generation": response.content,
        "citations": _extract_citations(relevant_docs),
    }
