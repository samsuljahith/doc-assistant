"""
Interactive CLI for doc-assistant.

Starts a REPL that accepts natural-language questions, runs them through the
corrective RAG pipeline, and prints cited answers with Rich formatting.

Usage:
    python main.py
    python main.py --provider ollama --model mistral
    python main.py --provider openai  --model gpt-4o
    python main.py --provider anthropic --model claude-opus-4-7-20251101
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

load_dotenv()

console = Console()

# Questions the REPL treats as exit commands.
_EXIT_COMMANDS = {"quit", "exit", "q", "/quit", "/exit"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main",
        description="Ask questions about your ingested documents.",
    )
    parser.add_argument(
        "--provider",
        default=os.getenv("DEFAULT_PROVIDER", "ollama"),
        choices=["ollama", "openai", "anthropic"],
        help="LLM backend to use (default: $DEFAULT_PROVIDER or 'ollama')",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("DEFAULT_MODEL", "mistral"),
        help="Model name for the chosen provider (default: $DEFAULT_MODEL or 'mistral')",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Startup checks
# ---------------------------------------------------------------------------


def _check_vector_store() -> None:
    """Exit with a friendly message if no documents have been ingested yet."""
    from backend.vector_store import VectorStore

    store = VectorStore()
    if not store.has_documents():
        console.print(
            Panel(
                "[yellow]No documents found in the vector store.[/yellow]\n\n"
                "Run the ingestion script first:\n"
                "[bold cyan]  python ingest.py --docs ./docs[/bold cyan]",
                title="[bold red]Vector store is empty[/bold red]",
                border_style="red",
                expand=False,
            )
        )
        sys.exit(1)

    stats = store.get_collection_stats()
    console.print(
        f"[dim]Vector store:[/dim] "
        f"[bold]{stats['document_count']}[/bold] chunks from "
        f"[bold]{len(stats['unique_sources'])}[/bold] source(s) — "
        + ", ".join(f"[cyan]{s}[/cyan]" for s in stats["unique_sources"])
    )


def _validate_llm(provider: str, model: str) -> object:
    """
    Instantiate the LLM and send a probe request.

    Exits with a clear error if the backend is unreachable (e.g. Ollama not
    running, missing API key).

    Returns:
        The validated BaseChatModel instance.
    """
    from backend.llm_provider import LLMProvider

    lp = LLMProvider(provider=provider, model=model)

    console.print(f"[dim]Connecting to[/dim] [bold]{provider}[/bold] / [bold]{model}[/bold]…", end=" ")

    ok, msg = lp.validate_connection()
    if ok:
        console.print("[green]✓[/green]")
    else:
        console.print("[red]✗[/red]")
        console.print(
            Panel(
                f"[red]{msg}[/red]\n\n"
                + _provider_hint(provider),
                title="[bold red]Connection failed[/bold red]",
                border_style="red",
                expand=False,
            )
        )
        sys.exit(1)

    return lp.get_llm()


def _provider_hint(provider: str) -> str:
    if provider == "ollama":
        return (
            "Make sure Ollama is running:\n"
            "  [bold cyan]ollama serve[/bold cyan]\n\n"
            "And the model is pulled:\n"
            "  [bold cyan]ollama pull mistral[/bold cyan]"
        )
    if provider == "openai":
        return "Check that [bold]OPENAI_API_KEY[/bold] is set in your [cyan].env[/cyan] file."
    if provider == "anthropic":
        return "Check that [bold]ANTHROPIC_API_KEY[/bold] is set in your [cyan].env[/cyan] file."
    return ""


# ---------------------------------------------------------------------------
# Graph runner
# ---------------------------------------------------------------------------


def _run_query(graph: object, question: str) -> dict:
    """
    Stream the graph and print live node-by-node status, then return the
    final accumulated state.

    LangGraph's .stream() yields one dict per node as it completes:
        {"retrieve":  {...partial state...}}
        {"grade":     {...partial state...}}
        {"generate":  {...partial state...}}

    We read the node name from the dict key to show which pipeline stage
    just finished.
    """
    initial_state = {
        "question": question,
        "retrieved_docs": [],
        "relevant_docs": [],
        "generation": "",
        "citations": [],
        "retry_count": 0,
        "is_relevant": False,
    }

    # Accumulate state across all node outputs.
    final_state: dict = dict(initial_state)

    node_labels = {
        "retrieve":          ("cyan",   "Retrieving chunks…"),
        "grade":             ("yellow", "Grading relevance…"),
        "increment_retry":   ("yellow", "No relevant docs — retrying…"),
        "generate":          ("green",  "Generating answer…"),
        "generate_fallback": ("red",    "Generating fallback answer (no relevant context)…"),
    }

    t0 = time.perf_counter()

    for chunk in graph.stream(initial_state):  # type: ignore[union-attr]
        for node_name, node_state in chunk.items():
            colour, label = node_labels.get(node_name, ("dim", f"{node_name}…"))
            elapsed = time.perf_counter() - t0

            # Print live status line for each node completion.
            console.print(f"  [{colour}]▸ {label}[/{colour}]  [dim]{elapsed:.1f}s[/dim]")

            # Merge this node's output into our accumulated state.
            final_state.update(node_state)

            # Print grading detail right after the grade node.
            if node_name == "grade":
                total = len(final_state.get("retrieved_docs", []))
                kept = len(final_state.get("relevant_docs", []))
                console.print(
                    f"    [dim]{kept}/{total} chunks passed relevance grading[/dim]"
                )

    return final_state


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------


def _render_answer(state: dict) -> None:
    """Render the LLM answer and citations to the terminal with Rich."""
    generation: str = state.get("generation", "")
    citations: list[dict] = state.get("citations", [])
    is_relevant: bool = state.get("is_relevant", False)
    retry_count: int = state.get("retry_count", 0)

    # ---- Answer panel ----
    border = "green" if is_relevant else "yellow"
    title = "[bold green] Answer [/bold green]" if is_relevant else "[bold yellow] Answer (fallback) [/bold yellow]"

    if retry_count > 0 and not is_relevant:
        subtitle = f"[dim]No relevant chunks found after {retry_count} retrie(s)[/dim]"
    elif retry_count > 0:
        subtitle = f"[dim]Found relevant context on retry {retry_count}[/dim]"
    else:
        subtitle = None

    console.print()
    console.print(
        Panel(
            Markdown(generation),
            title=title,
            subtitle=subtitle,
            border_style=border,
            padding=(1, 2),
        )
    )

    # ---- Citations table (only when we have them) ----
    if citations:
        table = Table(
            show_header=True,
            header_style="bold dim",
            border_style="dim",
            box=None,
            padding=(0, 2),
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Source", style="cyan")
        table.add_column("Page", style="dim")

        for i, cite in enumerate(citations, start=1):
            page = str(cite.get("page_number", "N/A"))
            if page == "null":
                page = "N/A"
            table.add_row(str(i), cite.get("source", "unknown"), page)

        console.print()
        console.print("  [bold dim]Sources[/bold dim]")
        console.print(table)

    console.print()


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------


def _print_welcome(provider: str, model: str) -> None:
    console.print()
    console.print(
        Panel(
            f"[bold]Document Assistant[/bold]  ·  "
            f"[cyan]{provider}[/cyan] / [cyan]{model}[/cyan]\n\n"
            "Ask questions about your ingested documents.\n"
            "[dim]Type 'quit' or press Ctrl+C to exit.[/dim]",
            border_style="cyan",
            expand=False,
        )
    )
    console.print()


def main() -> None:
    args = _parse_args()

    # ---- Startup ----
    console.print()
    _check_vector_store()
    llm = _validate_llm(args.provider, args.model)

    # Build the graph — imports are deferred so startup errors are visible
    # before any heavy imports happen.
    from backend.embeddings import EmbeddingManager
    from backend.graph import build_graph
    from backend.vector_store import VectorStore

    graph = build_graph(
        vector_store=VectorStore(),
        embedding_manager=EmbeddingManager(),
        llm=llm,
    )

    _print_welcome(args.provider, args.model)

    # ---- REPL ----
    while True:
        try:
            question = console.input("[bold cyan]Question:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not question:
            continue

        if question.lower() in _EXIT_COMMANDS:
            console.print("[dim]Goodbye.[/dim]")
            break

        console.print()
        console.print(Rule(style="dim"))

        t0 = time.perf_counter()
        final_state = _run_query(graph, question)
        elapsed = time.perf_counter() - t0

        _render_answer(final_state)
        console.print(f"[dim]  Total time: {elapsed:.1f}s[/dim]")
        console.print()


if __name__ == "__main__":
    main()
