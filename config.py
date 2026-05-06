"""
Global configuration constants for doc-assistant.

All tuneable knobs live here so every module imports from one place.
"""

# --- Chunking ---
CHUNK_SIZE: int = 512        # Maximum characters per chunk
CHUNK_OVERLAP: int = 50      # Characters of overlap between consecutive chunks

# --- Retrieval ---
TOP_K: int = 5               # Number of chunks to retrieve per query

# --- Embedding ---
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"   # SentenceTransformers model name

# --- Vector store ---
CHROMA_PERSIST_DIR: str = "./chroma_db"      # Directory ChromaDB writes to disk

# --- Document ingestion ---
SUPPORTED_EXTENSIONS: list[str] = [".pdf", ".txt"]
