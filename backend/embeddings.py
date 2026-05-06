"""
Embedding layer — converts text chunks into dense vectors using SentenceTransformers.

Design decisions:
  - Lazy loading: the model is heavy (~90 MB). We delay the download/load until
    the first actual embed call so importing this module has zero cost.
  - Single instance: the loaded model is stored on self._model and reused for
    every subsequent call — no repeated disk I/O.
  - Rich progress: large batches (> 50 texts) show a progress bar so the user
    can see the pipeline is alive during slow encoding passes.
"""

from __future__ import annotations

from typing import Optional

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

import config

console = Console()

# Batch size for encoding — SentenceTransformers handles its own GPU batching
# internally, but we chunk here to drive the Rich progress bar per-segment.
_PROGRESS_BATCH_SIZE = 50


class EmbeddingManager:
    """
    Thin wrapper around a SentenceTransformer model.

    Attributes:
        model_name: HuggingFace model ID passed to SentenceTransformer.
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        """
        Store the model name but do NOT load the model yet (lazy init).

        Args:
            model_name: Any model ID supported by sentence-transformers,
                        e.g. "all-MiniLM-L6-v2".
        """
        self.model_name = model_name
        self._model: Optional[object] = None   # populated on first use

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the SentenceTransformer model on first call and cache it.

        Separated from __init__ so importing EmbeddingManager is cheap and
        so unit tests can monkey-patch _model without triggering a download.
        """
        if self._model is None:
            # Import here to keep the lazy guarantee — no top-level import.
            from sentence_transformers import SentenceTransformer  # type: ignore

            console.print(f"[dim]Loading embedding model [bold]{self.model_name}[/bold]…[/dim]")
            self._model = SentenceTransformer(self.model_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Encode a list of strings into embedding vectors.

        For batches larger than _PROGRESS_BATCH_SIZE a Rich progress bar is
        shown so the user can see activity during large ingestion runs.

        Args:
            texts: Arbitrary list of strings to encode.

        Returns:
            Parallel list of float vectors, one per input string.
            Order is guaranteed to match the input order.
        """
        self._load_model()

        total = len(texts)

        if total == 0:
            return []

        if total <= _PROGRESS_BATCH_SIZE:
            # Small batch — encode in one shot without a progress bar.
            vectors = self._model.encode(texts, show_progress_bar=False)  # type: ignore[union-attr]
            return [v.tolist() for v in vectors]

        # Large batch — chunk into segments and show Rich progress.
        all_vectors: list[list[float]] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task(
                f"Embedding {total} chunks…", total=total
            )
            for start in range(0, total, _PROGRESS_BATCH_SIZE):
                batch = texts[start : start + _PROGRESS_BATCH_SIZE]
                vectors = self._model.encode(batch, show_progress_bar=False)  # type: ignore[union-attr]
                all_vectors.extend(v.tolist() for v in vectors)
                progress.advance(task, len(batch))

        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """
        Encode a single query string for similarity search at inference time.

        Args:
            query: The user's question or search string.

        Returns:
            A single float vector with length == self.dimension.
        """
        self._load_model()
        vector = self._model.encode([query], show_progress_bar=False)[0]  # type: ignore[union-attr]
        return vector.tolist()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def dimension(self) -> int:
        """
        Return the vector dimension produced by this model.

        Triggers a model load on first access (same lazy guarantee as embed_*).
        ChromaDB doesn't require the dimension upfront, but it's useful for
        validation and for other vector DB backends that do require it.

        Returns:
            Integer embedding dimension (e.g. 384 for all-MiniLM-L6-v2).
        """
        self._load_model()
        # get_sentence_embedding_dimension was renamed in sentence-transformers 3+
        getter = getattr(self._model, "get_embedding_dimension", None) or \
                 getattr(self._model, "get_sentence_embedding_dimension")
        return getter()  # type: ignore[union-attr]
