"""
Document processing pipeline: extract → chunk → return structured metadata.

Supports PDF (via PyMuPDF) and plain-text files. The chunking implementation
is a hand-rolled recursive character splitter — no LangChain splitter used —
so every decision in the algorithm is explicit and explainable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from config import CHUNK_SIZE, CHUNK_OVERLAP, SUPPORTED_EXTENSIONS


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def extract_text_from_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF file, one dict per page.

    Uses PyMuPDF (fitz) to open the file and pull plain text from each page.
    Pages with no extractable text (e.g. scanned images without OCR) are
    included as empty strings so page numbering stays consistent.

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        A list of dicts, one per page, each with:
            - "page_number" (int): 1-based page index.
            - "text" (str): Raw text extracted from that page.

    Raises:
        FileNotFoundError: If *file_path* does not exist.
        fitz.FileDataError: If the file cannot be opened as a PDF.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    pages: list[dict] = []
    with fitz.open(file_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            text = page.get_text()          # returns "" for image-only pages
            pages.append({"page_number": page_index, "text": text})

    return pages


def extract_text_from_txt(file_path: str) -> str:
    """
    Read a plain-text file and return its full contents as a single string.

    Args:
        file_path: Absolute or relative path to the .txt file.

    Returns:
        The entire file content as a string.

    Raises:
        FileNotFoundError: If *file_path* does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Text file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_text(
    pages: list[dict],
    source: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split a document (represented as a list of page dicts) into overlapping
    fixed-size character chunks, preserving source and page metadata.

    Algorithm — recursive character splitting
    -----------------------------------------
    Rather than blindly slicing every *chunk_size* characters, the splitter
    tries to find a "natural" break point near the desired boundary.  It
    checks candidate separators in priority order:

        1. Double newline  ("\\n\\n") — paragraph boundary
        2. Single newline  ("\\n")    — line boundary
        3. Period + space  (". ")    — sentence boundary
        4. Single space    (" ")     — word boundary
        5. Hard cut                  — no separator found; slice exactly

    For each window of text [start : start + chunk_size]:
      • We look *backwards* from position `start + chunk_size` for the
        highest-priority separator that lies within the window.
      • The chunk ends just *after* that separator so the separator stays
        with the chunk that introduced the context, not the next one.
      • The next chunk starts at (end_pos - chunk_overlap), ensuring the
        overlap window contains the tail of the previous chunk.

    Why overlap?
        Answers that span a chunk boundary would be missed if we used hard
        non-overlapping cuts.  Overlap gives the retriever a second chance
        to surface that content.

    Args:
        pages:        Output of extract_text_from_pdf() or a synthetic list
                      built from plain-text (see _txt_to_pages()).
        source:       Original filename — stored in every chunk for citation.
        chunk_size:   Maximum number of characters per chunk.
        chunk_overlap: Number of characters the next chunk re-reads from the
                      tail of the previous chunk.

    Returns:
        A list of chunk dicts, each containing:
            - "text"        (str):          The chunk's text content.
            - "source"      (str):          Original filename (basename).
            - "chunk_id"    (int):          0-based sequential index.
            - "page_number" (int | None):   Page the chunk *started* on;
                                            None for plain-text sources.
            - "char_start"  (int):          Start offset in the *full*
                                            concatenated document string.
            - "char_end"    (int):          End offset (exclusive) in the
                                            full document string.
    """
    # Separators tried in priority order (highest fidelity break first).
    SEPARATORS: list[str] = ["\n\n", "\n", ". ", " "]

    # ---- Step 1: flatten all pages into one string, track page boundaries ----
    # We work on a single character stream so char_start / char_end are
    # meaningful across the whole document, not just within a page.

    full_text: str = ""
    # Maps each character offset to the page number it belongs to.
    # Stored as a list of (end_offset, page_number) sorted by end_offset.
    page_offsets: list[tuple[int, Optional[int]]] = []

    for page in pages:
        page_text: str = page.get("text", "")
        page_num: Optional[int] = page.get("page_number")   # None for .txt
        start = len(full_text)
        full_text += page_text
        end = len(full_text)
        page_offsets.append((end, page_num))

    doc_length = len(full_text)

    # ---- Step 2: slide a window through the full text ----------------------

    def _page_at_offset(offset: int) -> Optional[int]:
        """Return the page number that contains *offset*."""
        for end_off, page_num in page_offsets:
            if offset < end_off:
                return page_num
        return page_offsets[-1][1] if page_offsets else None

    def _find_split_point(text_window: str, size: int) -> int:
        """
        Return the index *within text_window* at which to end a chunk.

        Searches backwards from `size` for the best separator.  Falls back
        to a hard cut at `size` if none is found.
        """
        # Try each separator from highest to lowest priority.
        for sep in SEPARATORS:
            # rfind searches right-to-left; we cap the search region at `size`
            # so we never exceed the desired chunk length.
            idx = text_window[:size].rfind(sep)
            if idx != -1:
                # End *after* the separator so it stays with this chunk.
                return idx + len(sep)

        # No separator found — hard cut at the size boundary.
        return size

    chunks: list[dict] = []
    chunk_id: int = 0
    pos: int = 0   # current read position in full_text

    while pos < doc_length:
        # How many characters are left?
        remaining = doc_length - pos

        if remaining <= chunk_size:
            # Last (possibly short) chunk — take everything that remains.
            end_pos = doc_length
        else:
            # Find the best split point within the next `chunk_size` chars.
            window = full_text[pos: pos + chunk_size]
            split_offset = _find_split_point(window, chunk_size)
            end_pos = pos + split_offset

        chunk_text_str = full_text[pos:end_pos]

        # Only emit non-empty chunks (blank pages can produce empty windows).
        if chunk_text_str.strip():
            chunks.append(
                {
                    "text": chunk_text_str,
                    "source": os.path.basename(source),
                    "chunk_id": chunk_id,
                    "page_number": _page_at_offset(pos),
                    "char_start": pos,
                    "char_end": end_pos,
                }
            )
            chunk_id += 1

        if end_pos >= doc_length:
            break   # finished the document

        # Advance by (chunk length - overlap) so the next window re-reads
        # the last `chunk_overlap` characters of this chunk.
        advance = (end_pos - pos) - chunk_overlap
        # Guard: always move forward by at least 1 character to avoid an
        # infinite loop when overlap >= chunk length (misconfiguration).
        pos += max(advance, 1)

    return chunks


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _txt_to_pages(text: str) -> list[dict]:
    """
    Wrap a plain-text string in the same page-dict format used by PDFs.

    Plain-text files have no concept of pages, so we use a single "page"
    with page_number=None, which propagates through to chunk metadata.
    """
    return [{"page_number": None, "text": text}]


def process_document(file_path: str) -> list[dict]:
    """
    Extract and chunk a single document, auto-detecting its type by extension.

    Args:
        file_path: Path to a .pdf or .txt file.

    Returns:
        List of chunk dicts (see chunk_text for schema).

    Raises:
        ValueError: If the file extension is not in SUPPORTED_EXTENSIONS.
        FileNotFoundError: If the file does not exist.
    """
    ext = Path(file_path).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {SUPPORTED_EXTENSIONS}"
        )

    if ext == ".pdf":
        pages = extract_text_from_pdf(file_path)
    elif ext == ".txt":
        raw_text = extract_text_from_txt(file_path)
        pages = _txt_to_pages(raw_text)
    else:
        # Should be unreachable given the guard above, but keeps mypy happy.
        raise ValueError(f"Unhandled extension: {ext}")

    return chunk_text(pages, source=file_path)


def process_directory(dir_path: str) -> list[dict]:
    """
    Process every supported document in *dir_path* and return all chunks.

    Files with unsupported extensions are silently skipped.  Processing
    errors for individual files are re-raised immediately (fail-fast) so
    the caller knows which file caused the problem.

    Args:
        dir_path: Path to a directory containing documents.

    Returns:
        Combined list of chunk dicts from all processed files, in the order
        the files are discovered (os.listdir order, typically alphabetical).

    Raises:
        NotADirectoryError: If *dir_path* is not a directory.
        Any exception raised by process_document for a specific file.
    """
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    all_chunks: list[dict] = []

    for filename in sorted(os.listdir(dir_path)):
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        full_path = os.path.join(dir_path, filename)
        chunks = process_document(full_path)
        all_chunks.extend(chunks)

    return all_chunks
