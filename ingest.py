"""
One-shot ingestion CLI — process documents, embed them, and persist to ChromaDB.

Usage:
    python ingest.py --docs ./docs
    python ingest.py --docs ./docs/report.pdf
    python ingest.py --docs ./docs --reset
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

console = Console()


def _parse_args() -> argparse.Namespace:
    """Configure and parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="ingest",
        description="Ingest documents into the doc-assistant vector store.",
    )
    parser.add_argument(
        "--docs",
        required=True,
        metavar="PATH",
        help="Path to a document file (.pdf / .txt) or a directory of documents.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        default=False,
        help="Clear the existing vector store before ingesting (fresh start).",
    )
    return parser.parse_args()


def _collect_chunks(docs_path: str) -> tuple[list[dict], list[str]]:
    """
    Extract and chunk all documents at *docs_path*.

    Processes files one-by-one so a single bad file doesn't abort the whole
    run — errors are logged and skipped.

    Args:
        docs_path: Path to a file or directory.

    Returns:
        Tuple of (all_chunks, failed_paths).
            - all_chunks:   Flat list of chunk dicts from every successful file.
            - failed_paths: Paths of files that raised an exception.
    """
    # Import here so startup (--help) stays fast.
    from backend.document_processor import (
        process_directory,
        process_document,
    )
    from config import SUPPORTED_EXTENSIONS

    path = Path(docs_path)
    all_chunks: list[dict] = []
    failed_paths: list[str] = []

    if path.is_file():
        # Single-file mode.
        files_to_process = [path]
    elif path.is_dir():
        files_to_process = sorted(
            p for p in path.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        console.print(f"[bold red]Error:[/bold red] '{docs_path}' is not a file or directory.")
        sys.exit(1)

    if not files_to_process:
        console.print(
            f"[yellow]No supported files found in '{docs_path}'.[/yellow]\n"
            "Supported extensions: .pdf, .txt"
        )
        sys.exit(0)

    console.print(
        f"\n[bold cyan]Found {len(files_to_process)} file(s) to process.[/bold cyan]"
    )

    for file_path in files_to_process:
        try:
            console.print(f"  [dim]Processing[/dim] {file_path.name}…", end="")
            chunks = process_document(str(file_path))
            all_chunks.extend(chunks)
            console.print(f" [green]✓[/green] {len(chunks)} chunks")
        except Exception as exc:  # noqa: BLE001 — intentional broad catch per spec
            console.print(f" [bold red]✗ failed[/bold red]")
            console.print(f"    [red]{type(exc).__name__}: {exc}[/red]")
            failed_paths.append(str(file_path))

    return all_chunks, failed_paths


def main() -> None:
    """
    Ingestion pipeline:

      1. Parse CLI args.
      2. Optionally wipe the vector store (--reset).
      3. Extract + chunk all documents, skipping failures.
      4. Embed all chunks with EmbeddingManager.
      5. Upsert into VectorStore.
      6. Print a Rich summary panel.
    """
    args = _parse_args()

    # Lazy imports keep startup snappy and allow dotenv to run first.
    from backend.embeddings import EmbeddingManager
    from backend.vector_store import VectorStore

    store = VectorStore()
    embedder = EmbeddingManager()

    start_time = time.perf_counter()

    # ------------------------------------------------------------------
    # Optional reset
    # ------------------------------------------------------------------
    if args.reset:
        console.print("\n[yellow]--reset flag set — clearing existing vector store…[/yellow]")
        store.delete_collection()
        console.print("[green]Vector store cleared.[/green]")

    # ------------------------------------------------------------------
    # Extract + chunk
    # ------------------------------------------------------------------
    console.rule("[bold]Step 1 of 3 — Document Processing[/bold]")
    all_chunks, failed_paths = _collect_chunks(args.docs)

    if not all_chunks:
        console.print("[bold red]No chunks produced. Exiting.[/bold red]")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Embed
    # ------------------------------------------------------------------
    console.rule("[bold]Step 2 of 3 — Embedding[/bold]")
    console.print(f"Embedding [bold]{len(all_chunks)}[/bold] chunks with [cyan]{embedder.model_name}[/cyan]…\n")

    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = embedder.embed_texts(texts)

    console.print(
        f"[green]✓[/green] Produced [bold]{len(embeddings)}[/bold] vectors "
        f"(dim={embedder.dimension})"
    )

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------
    console.rule("[bold]Step 3 of 3 — Storing in ChromaDB[/bold]")
    added = store.add_documents(all_chunks, embeddings)
    stats = store.get_collection_stats()

    elapsed = time.perf_counter() - start_time

    # ------------------------------------------------------------------
    # Summary panel
    # ------------------------------------------------------------------
    files_ok = len(set(c["source"] for c in all_chunks))
    files_failed = len(failed_paths)

    # Build summary table inside the panel.
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="right")
    table.add_column()

    table.add_row("Files processed:", str(files_ok))
    if files_failed:
        table.add_row("[red]Files failed:[/red]", f"[red]{files_failed}[/red]")
    table.add_row("Total chunks:", str(added))
    table.add_row("Chunks in store:", str(stats["document_count"]))
    table.add_row("Unique sources:", str(len(stats["unique_sources"])))
    table.add_row("Time taken:", f"{elapsed:.1f}s")

    console.print()
    console.print(
        Panel(
            table,
            title="[bold green] Document Ingestion Complete [/bold green]",
            border_style="green",
            expand=False,
        )
    )

    # Print any failures at the end so they're not buried.
    if failed_paths:
        console.print("\n[bold red]Failed files:[/bold red]")
        for p in failed_paths:
            console.print(f"  [red]• {p}[/red]")


if __name__ == "__main__":
    main()
