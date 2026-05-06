"""
Vector store abstraction backed by ChromaDB (persistent on-disk mode).

Design decisions:
  - Deterministic IDs: each document ID is "<basename>__chunk_<chunk_id>" so
    re-ingesting the same file performs an upsert rather than creating
    duplicates.  ChromaDB's upsert semantics handle this transparently.
  - Batch upserts: large document sets are split into batches of 100 to avoid
    hitting ChromaDB's in-memory limits for a single request.
  - Minimal coupling: this class only knows about chunk dicts and raw float
    vectors.  It has no dependency on EmbeddingManager.
"""

from __future__ import annotations

import os
from typing import Any

import chromadb
from chromadb.config import Settings

import config


# Maximum documents per ChromaDB upsert call.
_UPSERT_BATCH_SIZE = 100


class VectorStore:
    """
    Persistent ChromaDB-backed vector store for document chunks.

    Attributes:
        persist_dir:     Directory where ChromaDB writes its SQLite DB.
        collection_name: Name of the ChromaDB collection used.
    """

    def __init__(
        self,
        persist_dir: str = config.CHROMA_PERSIST_DIR,
        collection_name: str = "documents",
    ) -> None:
        """
        Initialise a persistent ChromaDB client and open (or create) the
        named collection.

        The collection is created with cosine distance so that similarity
        scores are in [0, 1] and higher == more similar (ChromaDB returns
        distance, so lower == more similar — we surface both for clarity).

        Args:
            persist_dir:     Path to the directory ChromaDB persists to.
            collection_name: Collection to use; created if it doesn't exist.
        """
        os.makedirs(persist_dir, exist_ok=True)

        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_id(source: str, chunk_id: int) -> str:
        """
        Build a deterministic, stable document ID for a chunk.

        Format: "<basename>__chunk_<chunk_id>"
        Example: "report.pdf__chunk_42"

        Using basename + chunk_id means the same file ingested twice produces
        the same IDs → ChromaDB upsert overwrites rather than duplicates.
        """
        basename = os.path.basename(source)
        return f"{basename}__chunk_{chunk_id}"

    @staticmethod
    def _sanitize_metadata(raw: dict) -> dict[str, Any]:
        """
        ChromaDB metadata values must be str | int | float | bool.

        None values (e.g. page_number for .txt files) are converted to the
        string "null" so they round-trip safely.
        """
        sanitized: dict[str, Any] = {}
        for key, value in raw.items():
            if value is None:
                sanitized[key] = "null"
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> int:
        """
        Upsert chunks and their embeddings into the ChromaDB collection.

        Uses deterministic IDs (see _make_id) so re-ingesting the same file
        is idempotent — existing chunks are overwritten, not duplicated.

        Processes in batches of _UPSERT_BATCH_SIZE to keep memory usage
        flat for very large document sets.

        Args:
            chunks:     List of chunk dicts from document_processor.
                        Each must contain: "text", "source", "chunk_id",
                        "page_number", "char_start", "char_end".
            embeddings: Parallel list of float vectors (same length as chunks).

        Returns:
            Number of chunks actually submitted to ChromaDB.

        Raises:
            ValueError: If len(chunks) != len(embeddings).
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )

        if not chunks:
            return 0

        total_added = 0

        for batch_start in range(0, len(chunks), _UPSERT_BATCH_SIZE):
            batch_chunks = chunks[batch_start : batch_start + _UPSERT_BATCH_SIZE]
            batch_embeds = embeddings[batch_start : batch_start + _UPSERT_BATCH_SIZE]

            ids: list[str] = []
            documents: list[str] = []
            metadatas: list[dict] = []
            vectors: list[list[float]] = []

            for chunk, embedding in zip(batch_chunks, batch_embeds):
                ids.append(self._make_id(chunk["source"], chunk["chunk_id"]))
                documents.append(chunk["text"])
                metadatas.append(
                    self._sanitize_metadata(
                        {
                            "source": chunk["source"],
                            "page_number": chunk.get("page_number"),
                            "chunk_id": chunk["chunk_id"],
                            "char_start": chunk["char_start"],
                            "char_end": chunk["char_end"],
                        }
                    )
                )
                vectors.append(embedding)

            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=vectors,
            )
            total_added += len(batch_chunks)

        return total_added

    def query(
        self,
        query_embedding: list[float],
        top_k: int = config.TOP_K,
    ) -> list[dict]:
        """
        Retrieve the most similar chunks for a query vector.

        ChromaDB returns results ordered by ascending distance (closer = more
        similar under cosine space).  We preserve that order so index 0 is
        always the best match.

        Args:
            query_embedding: Float vector produced by EmbeddingManager.embed_query().
            top_k:           Number of results to return.

        Returns:
            List of dicts, each containing:
                - "text"     (str):   The chunk text.
                - "metadata" (dict):  source, page_number, chunk_id, char offsets.
                - "distance" (float): Cosine distance in [0, 2]; lower = more similar.
        """
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict] = []
        # ChromaDB wraps results in an extra list (one per query).
        for text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(
                {
                    "text": text,
                    "metadata": metadata,
                    "distance": distance,
                }
            )

        # Already sorted ascending by distance, but be explicit.
        hits.sort(key=lambda h: h["distance"])
        return hits

    def get_collection_stats(self) -> dict:
        """
        Return a summary of what is currently stored in the collection.

        Returns:
            Dict with:
                - "document_count" (int):    Total chunks stored.
                - "unique_sources" (list[str]): Deduplicated source filenames.
        """
        count = self._collection.count()

        unique_sources: list[str] = []
        if count > 0:
            # Fetch all metadata (no embeddings needed) to extract sources.
            all_meta = self._collection.get(include=["metadatas"])
            sources = {
                m.get("source", "unknown")
                for m in all_meta["metadatas"]
                if m
            }
            unique_sources = sorted(sources)

        return {
            "document_count": count,
            "unique_sources": unique_sources,
        }

    def delete_collection(self) -> None:
        """
        Drop and recreate the collection, effectively wiping all stored chunks.

        Safe to call before re-ingesting an entire document set from scratch.
        After this call the collection exists but is empty.
        """
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def has_documents(self) -> bool:
        """
        Return True if at least one chunk is stored in the collection.

        Useful as a cheap pre-flight check before running a query.
        """
        return self._collection.count() > 0
