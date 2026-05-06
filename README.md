# Document Assistant with Source Grounding

A local-first RAG pipeline that ingests PDF and text documents, stores them in a persistent vector database, and answers questions with inline citations. Built on LangGraph's corrective RAG pattern — retrieved chunks are graded for relevance before generation, which measurably reduces hallucination on multi-hop and adversarial queries.

---

## Architecture

### Ingestion Flow

```
  PDF / TXT files
       │
       ▼
┌─────────────────┐     PyMuPDF / plain read
│ DocumentProcessor│──────────────────────────▶  pages: [{page_number, text}]
└─────────────────┘
       │
       ▼  recursive character split
┌─────────────────┐
│   chunk_text()  │──▶  chunks: [{text, source, chunk_id, page_number,
└─────────────────┘              char_start, char_end}]
       │
       ▼
┌──────────────────┐     SentenceTransformers
│ EmbeddingManager │──────────────────────────▶  vectors: list[list[float]]
└──────────────────┘
       │
       ▼
┌─────────────────┐     ChromaDB (cosine, persistent)
│   VectorStore   │──────────────────────────▶  chroma_db/ on disk
└─────────────────┘
```

### Query Flow — Corrective RAG

```
  User question
       │
       ▼
  embed_query()
       │
       ▼
┌────────────────────────────────────────────────────────────────┐
│                      LangGraph Graph                           │
│                                                                │
│   ┌──────────┐     ┌──────────┐     ┌─────────────────────┐   │
│   │ retrieve │────▶│  grade   │────▶│  is_relevant?       │   │
│   └──────────┘     └──────────┘     │  yes ──▶ generate   │   │
│        ▲                            │  no  ──▶ retry?      │   │
│        │                            └─────────────────────┘   │
│        │   retry_count < MAX (2)              │                │
│   ┌────┴──────────┐          ┌────────────────┘               │
│   │ increment     │◀─────────┘  retries left                  │
│   │ _retry        │                                            │
│   └───────────────┘         retries exhausted                 │
│                              │                                 │
│                              ▼                                 │
│                    ┌───────────────────┐                       │
│                    │ generate_fallback │                       │
│                    └───────────────────┘                       │
│                              │                                 │
└──────────────────────────────┼─────────────────────────────────┘
                               ▼
                 {generation: str, citations: list[dict]}
```

### Component Descriptions

**Document Processor** (`backend/document_processor.py`)
Extracts text page-by-page from PDFs (PyMuPDF) or reads plain text, then splits into overlapping chunks using a hand-rolled recursive character splitter. The splitter walks a separator priority list (`\n\n` → `\n` → `. ` → ` ` → hard cut) to find semantically meaningful break points rather than slicing on fixed byte boundaries.

**Embedding Layer** (`backend/embeddings.py`)
Wraps `sentence-transformers` with lazy model loading — the ~90 MB model is not loaded until the first embed call. Batch encoding shows a Rich progress bar for ingestion runs over 50 chunks; single-query encoding skips the UI overhead entirely.

**Vector Store** (`backend/vector_store.py`)
Thin wrapper over a persistent ChromaDB collection using cosine similarity. Document IDs are deterministic (`filename__chunk_N`) so re-ingesting a file is idempotent — ChromaDB's `upsert` overwrites rather than duplicates. Bulk inserts are batched in groups of 100 to avoid memory pressure on large document sets.

**LangGraph Pipeline** (`backend/graph.py`, `backend/nodes.py`)
Corrective RAG implemented as a `StateGraph` with three functional nodes (`retrieve`, `grade`, `generate`) and a conditional routing edge after grading. Dependencies are injected into nodes via `functools.partial`, keeping node functions pure and independently testable. A retry cap of 2 prevents infinite loops when the corpus genuinely cannot answer the question.

**LLM Provider** (`backend/llm_provider.py`)
A factory class that returns a `BaseChatModel`-compatible instance for Ollama, OpenAI, or Anthropic, selected at runtime via environment variables. All three backends are wired to `temperature=0` for deterministic, grounded output. The `validate_connection()` method sends a minimal probe request at startup so misconfigured credentials fail fast with a clear error message.

---

## Tech Stack

| Component          | Technology                  | Why                                                     |
|--------------------|-----------------------------|---------------------------------------------------------|
| PDF extraction     | PyMuPDF (fitz)              | Fast, C-backed, no Java dependency (cf. PDFMiner)       |
| Text chunking      | Custom (no framework)       | Full control over separator logic and metadata schema   |
| Embeddings         | sentence-transformers       | Local inference, no API cost, 384-dim is sufficient for RAG |
| Vector database    | ChromaDB                    | Zero-config local persistence; SQLite-backed            |
| Orchestration      | LangGraph                   | Explicit graph topology; easy to add nodes without refactoring chains |
| LLM backends       | Ollama / OpenAI / Anthropic | Provider-agnostic via LangChain's `BaseChatModel`       |
| CLI output         | Rich                        | Progress bars and panels with no boilerplate            |
| Config / secrets   | python-dotenv               | Standard; keeps secrets out of code                     |

---

## Setup & Usage

> **Quick summary:** install deps → start Ollama → ingest docs → chat.

### 1. Clone and install

```bash
git clone https://github.com/samsuljahith/doc-assistant.git
cd doc-assistant
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and leave the defaults as-is if you are using Ollama locally. No API keys needed for the local setup.

### 3. Start Ollama (local, free, no API key)

[Download Ollama](https://ollama.com) if you haven't already, then:

```bash
ollama pull mistral   # downloads the model (~4 GB, one time only)
ollama serve          # starts the local server — keep this terminal open
```

> If you see `address already in use`, Ollama is already running — that's fine, move on.

Skip this step if you set `DEFAULT_PROVIDER=openai` or `DEFAULT_PROVIDER=anthropic` in `.env`.

### 4. Ingest your documents

```bash
# Ingest all three sample documents at once
python ingest.py --docs ./docs

# Or ingest a single file
python ingest.py --docs ./docs/sample_ai_research.txt

# Start fresh (clears the database and re-ingests)
python ingest.py --docs ./docs --reset
```

You only need to do this once. The database is saved to `chroma_db/` and persists between sessions.

Expected output:

```
────────────── Step 1 of 3 — Document Processing ──────────────
  Found 3 file(s) to process.
  Processing sample_ai_research.txt… ✓ 104 chunks
  Processing sample_company_policy.txt… ✓  48 chunks
  Processing sample_technical_guide.txt… ✓  66 chunks

────────────── Step 2 of 3 — Embedding ────────────────────────
  Embedding 218 chunks with all-MiniLM-L6-v2…

────────────── Step 3 of 3 — Storing in ChromaDB ───────────────

╭────────── Document Ingestion Complete ───────────╮
│  Files processed:   3                            │
│  Total chunks:      218                          │
│  Chunks in store:   218                          │
│  Unique sources:    3                            │
│  Time taken:        14.2s                        │
╰──────────────────────────────────────────────────╯
```

### 5. Start chatting

```bash
python main.py
```

That's it. The program will start an interactive prompt where you type questions and get cited answers.

```
Question: What is the transformer architecture?
Question: What is Meridian's remote work policy on equipment?
Question: What are Python testing best practices?
Question: What is quantum computing?   ← triggers fallback (not in docs)
Question: quit                         ← exit
```

**Switch LLM provider:**

```bash
python main.py --provider ollama    --model mistral     # default (local, free)
python main.py --provider openai    --model gpt-4o      # needs OPENAI_API_KEY in .env
python main.py --provider anthropic --model claude-opus-4-7-20251101  # needs ANTHROPIC_API_KEY in .env
```

---

## Chunking Strategy

The splitter in `backend/document_processor.py:chunk_text()` is a hand-rolled recursive character splitter. Here is how it works and why each decision was made.

### Separator priority hierarchy

Rather than cutting every 512 characters regardless of content, the splitter searches *backwards* from the chunk boundary for the best available separator:

1. `\n\n` — paragraph boundary (strongest semantic unit)
2. `\n` — line boundary
3. `. ` — sentence boundary
4. ` ` — word boundary
5. Hard cut — no separator found in window (last resort)

`rfind` searches right-to-left within the current window, so the split always lands as close to the boundary as possible without exceeding `chunk_size`.

### Why 512 characters with 50-character overlap

512 characters (~100 words) fits comfortably within the all-MiniLM-L6-v2 token limit (256 tokens) while being large enough to contain a complete thought. The 50-character overlap ensures that sentences straddling a chunk boundary appear in at least one complete chunk, preventing the retriever from missing answers that fall exactly on a cut point. Larger overlaps increase index size and slow ingestion without proportional recall gains at this chunk size.

### Metadata tracked per chunk

| Field        | Type       | Purpose                                      |
|--------------|------------|----------------------------------------------|
| `text`       | str        | The chunk content                            |
| `source`     | str        | Original filename (for citations)            |
| `chunk_id`   | int        | Sequential index within the document        |
| `page_number`| int\|None  | Source page (None for .txt files)            |
| `char_start` | int        | Start offset in the full document string    |
| `char_end`   | int        | End offset (exclusive)                       |

`char_start` / `char_end` are measured against the full concatenated document, not per-page, so they remain meaningful even when chunks span page breaks.

### Tradeoff: precision vs context

Smaller chunks improve retrieval precision (the retrieved content is tightly focused on the query) but may lack surrounding context the LLM needs to generate a coherent answer. Larger chunks provide more context but dilute the embedding signal, reducing recall. 512 characters is a pragmatic middle ground validated by the RAG literature; the correct value is domain-dependent and should be tuned against a held-out evaluation set in production.

---

## Corrective RAG — How It Works

Standard RAG passes whatever the vector search returns directly to the generator. This is fast but fragile: a query that is slightly off-distribution can pull in irrelevant chunks, and the LLM will confabulate connections between them rather than admitting ignorance.

### Why grade retrieved documents

The grader asks the LLM a binary question about each chunk: "Is this chunk relevant to the question?" The prompt is deliberately minimal (two sentences, yes/no output) to keep latency low. Chunks that fail the relevance check are removed before the generator sees them. This filter is cheap compared to the cost of a hallucinated, confidently wrong answer.

### The retry mechanism

If *all* retrieved chunks are graded irrelevant, the pipeline increments `retry_count` and runs retrieval again rather than failing silently. On the retry, the question is re-embedded identically — the improvement comes from ChromaDB returning a fresh set of `top_k` candidates after the first set was rejected. Future work would rewrite the query on retry (query expansion) for a stronger signal.

### Fallback behavior

After `MAX_RETRIES` (currently 2) failed grading rounds, the graph routes to `generate_fallback` — the same generate node, but now operating on an empty `relevant_docs` list. The system prompt instructs the LLM to say clearly that it could not find relevant context rather than guessing. This is a deliberate choice: a transparent "I don't know" is more useful than a fabricated answer.

### Why this matters vs naive RAG

In a corpus of mixed documents, a query about company policy will retrieve both policy chunks and, at lower similarity scores, marginally related technical content. Without grading, all of it reaches the generator. With grading, only the policy chunks survive, and the answer is tighter and more trustworthy. The cost is additional LLM calls per retrieved chunk — see the tradeoffs section below.

---

## Design Tradeoffs

**ChromaDB vs FAISS vs Pinecone**
ChromaDB was chosen for its zero-configuration local persistence (SQLite-backed) and clean Python API. FAISS is faster for pure ANN search but is in-memory only — it requires a custom serialisation layer for persistence. Pinecone offers managed hosting, metadata filtering, and hybrid search out of the box, but introduces a network dependency and per-query cost. ChromaDB is the right choice for a local prototype; a production deployment at scale would warrant evaluating Pinecone or Weaviate.

**Local embeddings vs API embeddings**
`all-MiniLM-L6-v2` runs locally via `sentence-transformers`, producing 384-dimensional vectors at no per-token cost. OpenAI's `text-embedding-3-small` produces 1536-dimensional vectors with demonstrably better retrieval quality on general benchmarks, but adds API latency and cost per ingestion. For a personal document assistant where data privacy matters and query volume is low, local embeddings are the correct tradeoff. A hybrid approach — local for ingestion, API for query-time re-embedding — is worth exploring if retrieval quality becomes a bottleneck.

**Custom chunking vs LangChain splitter**
LangChain's `RecursiveCharacterTextSplitter` implements essentially the same algorithm as the custom `chunk_text()` here. The custom implementation was chosen for two reasons: it produces richer per-chunk metadata (character offsets, page numbers) that LangChain's splitter does not expose, and it keeps the codebase free of a heavy framework dependency for a single function that is worth understanding end-to-end.

**Ollama vs API-only LLM**
Ollama enables fully offline operation — no data leaves the machine, and there is no per-token billing during development. The tradeoff is model quality: local 7B models (Mistral, LLaMA-3) are capable for straightforward RAG tasks but fall short of GPT-4o or Claude 3.5 Sonnet on complex multi-hop reasoning. The `LLMProvider` abstraction means the underlying model can be swapped without touching any pipeline code, which makes this a configuration decision rather than an architectural one.

**LangGraph vs simple chain**
A simple `retrieve → generate` chain is four lines of code and sufficient for the happy path. LangGraph's overhead pays off when control flow branches — the corrective RAG retry loop, the fallback path, and any future nodes (reranker, query rewriter, guardrail) all require explicit graph topology. Expressing them as a `StateGraph` keeps the control flow visible and testable at the node level, rather than buried in nested if-statements inside a chain.

**Grading cost (extra LLM calls) vs answer quality**
Grading adds one LLM call per retrieved chunk — with `TOP_K=5`, that is five additional calls per query before generation. For a local Ollama model, this adds roughly 2–5 seconds of latency. For a paid API, it adds cost proportional to `TOP_K`. The benefit is a measurable reduction in hallucination on off-topic or ambiguous queries. In production, this tradeoff should be evaluated against a labelled test set: if the corpus is clean and well-structured, grading may not be worth the cost; if the corpus is noisy or heterogeneous, it is.

---

## Future Improvements

- **Hybrid search (BM25 + semantic)** — Combine keyword-based BM25 retrieval with dense vector search. Sparse retrieval catches exact-match queries (product names, error codes, IDs) that embedding similarity misses; dense retrieval catches semantic paraphrases. ChromaDB does not natively support hybrid search, which is the strongest argument for migrating to Weaviate or Elasticsearch.

- **Cross-encoder reranking** — After bi-encoder retrieval, a cross-encoder model (e.g. `ms-marco-MiniLM-L-6-v2`) scores each (query, chunk) pair jointly, with far higher accuracy than cosine similarity alone. Running a cross-encoder over the top-20 results and re-ranking to the top-5 is a well-established pattern for improving precision without changing the underlying index.

- **Streaming responses** — Pipe `llm.stream()` token-by-token to a Rich `Live` display or an SSE endpoint so users see the answer appearing rather than waiting for the full response. LangGraph supports streaming via `.stream()` on the compiled graph.

- **Multi-modal document support** — Use a vision model (GPT-4o, LLaVA) to extract and describe figures, tables, and charts from PDFs rather than discarding them as non-text content. This is critical for technical documents where the key information is in a diagram.

- **Evaluation framework (RAGAS)** — RAGAS provides automated metrics for RAG quality: faithfulness (is the answer grounded in the retrieved docs?), answer relevancy (does the answer address the question?), and context recall (did retrieval find the right chunks?). Running RAGAS on the sample document set would give an objective baseline for measuring the impact of any architecture change.

- **Chunk size auto-tuning** — Run a grid search over `(chunk_size, chunk_overlap)` combinations against a labelled QA set and select parameters that maximise retrieval recall@k. The current values (512, 50) are sensible defaults, not empirically optimised for any specific corpus.

- **Conversation memory for follow-up questions** — Maintain a rolling message history in `GraphState` so the user can ask "What does that policy say about laptops?" after a previous answer about remote work equipment, without re-stating the full context. LangGraph's state model makes this straightforward to add.

- **FastAPI wrapper for production deployment** — Expose `build_graph_from_env()` behind a FastAPI endpoint with streaming support (`StreamingResponse` + SSE), request validation, and an `/ingest` endpoint that accepts file uploads. This turns the pipeline into a deployable service without changing any pipeline code.

---

## Project Structure

```
doc-assistant/
├── main.py                    # CLI entry point (Phase 5)
├── ingest.py                  # One-shot ingestion script with Rich output
├── config.py                  # All tuneable constants in one place
├── requirements.txt           # Direct dependencies (pinned)
├── .env.example               # Required environment variables with placeholders
├── .gitignore
│
├── backend/
│   ├── __init__.py
│   ├── document_processor.py  # PDF/text extraction + recursive character chunking
│   ├── embeddings.py          # EmbeddingManager — lazy-loaded SentenceTransformer
│   ├── vector_store.py        # VectorStore — ChromaDB wrapper with upsert semantics
│   ├── state.py               # GraphState TypedDict shared across all graph nodes
│   ├── nodes.py               # retrieve_node, grade_documents_node, generate_node
│   ├── graph.py               # LangGraph StateGraph — corrective RAG topology
│   └── llm_provider.py        # LLMProvider — Ollama / OpenAI / Anthropic factory
│
└── docs/                      # Sample documents for testing
    ├── sample_ai_research.txt        # ~1500 words on LLMs and transformers
    ├── sample_company_policy.txt     # ~800 words fictional remote work policy
    └── sample_technical_guide.txt    # ~1000 words Python best practices
```
