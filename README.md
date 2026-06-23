# Techvision Internal Knowledge Base Assistant

A RAG chatbot that answers questions about Techvision Consulting using its public profile and internal procedure documents — built with LangChain + LangGraph, with full transparency into tokens and prompts.

## Tech Stack
- Python + uv (dependency management)
- LangChain — document loaders, splitters, prompts
- LangGraph — orchestrates the retrieve/generate logic
- Sentence-Transformers — local, free embeddings
- ChromaDB — vector store
- Groq — the LLM
- Streamlit — chat UI

## Phase Plan
- [x] Phase 1 — Project Setup
- [x] Phase 2 — Data Loading & Chunking
- [x] Phase 3 — Embeddings & Vector Store
- [x] Phase 4 — The Agentic RAG Graph
- [x] Phase 5 — Token & Prompt Transparency
- [x] Phase 6 — Streamlit UI
- [x] Phase 7 — Demo & Wrap-Up

## Phase 1 — Project Setup
Set up the project folder, installed dependencies with `uv`
(see `pyproject.toml` / `uv.lock`), and created a `.env` for the Groq API key. Folder structure:

\```
techvision_knowledge_assistant/
├── data/
│   ├── public_data/
│   └── mock_internal_docs/
├── src/
├── pyproject.toml
├── uv.lock
├── .env          (not committed)
└── .gitignore
\```

## Phase 2 — Data Loading & Chunking

**File created:** `src/ingest.py`

Two functions:
- `load_documents()` — uses `DirectoryLoader` with `TextLoader` to read all `.md` files from `data/` recursively. Returns a list of LangChain `Document` objects (each with `page_content` + `metadata`).
- `chunk_documents(docs)` — uses `RecursiveCharacterTextSplitter` with `chunk_size=500`, `chunk_overlap=100` to split documents into smaller pieces. Separators tried in order: paragraph → newline → period → space.

**Result:** 4 documents → 44 chunks, each carrying the source file path in its metadata.

**Run it:**
```bash
uv run python src/ingest.py
```

## Phase 3 — Embeddings & Vector Store

**File modified:** `src/ingest.py`

One new function added:
- `build_vector_store(chunks)` — loads `all-MiniLM-L6-v2` from SentenceTransformers, embeds all 44 chunks into 384-dimensional vectors, and stores them in ChromaDB at `chroma_store/`.

ChromaDB stores three things per chunk:
- The vector (for similarity search)
- The original text (to send to the LLM as context)
- The metadata (to tell the user which file it came from)

**Result:** `chroma_store/` folder created on disk. 44 chunks embedded
and stored. Ready for retrieval.

**Run it:**
\```bash
uv run python src/ingest.py
\```

## Phase 4 — The Agentic RAG Graph

**File created:** `src/rag_graph.py`

Three components:

**State** — a TypedDict with five fields that flow through the graph:
- `question` — the user's question
- `context` — retrieved chunks (filled by retrieve node)
- `sources` — source file paths (filled by retrieve node)
- `answer` — the LLM's response (filled by generate node)
- `messages` — conversation history (grows with every turn)

**`retrieve` node** — embeds the question with `all-MiniLM-L6-v2`,
queries ChromaDB for top 3 matching chunks, extracts text and source paths.

**`generate` node** — joins retrieved chunks into a context block,
builds a grounded prompt ("answer ONLY from context"), calls the LLM
via `init_chat_model()`, updates conversation history.

**Graph structure:**
START → retrieve → generate → END

**Result:** Asked "What services does Techvision Consulting offer?" —
got a grounded answer citing public_data and Digital Transformation
Framework documents.

**Run it:**
\```bash
uv run python src/rag_graph.py
\```

## Phase 5 — Token & Prompt Transparency

**File created:** `src/token_tools.py`
**File modified:** `src/rag_graph.py`

Two functions in `token_tools.py`:
- `count_tokens(text)` — counts tokens using tiktoken (GPT tokenizer
  as approximation — close enough for display purposes).
- `build_transparency_info(question, context, sources, answer)` — 
  reconstructs the exact prompt sent to the model, counts tokens,
  deduplicates and cleans source filenames.

`State` updated with a `transparency: dict` field.
`generate` node now populates it after every LLM call.

**Result:** Every answer now shows token usage and clean source filenames.

**Run it:**
\```bash
uv run python src/rag_graph.py
\```

## Phase 6 — Streamlit UI

**File created:** `app.py`
**File created:** `.streamlit/config.toml`

`app.py` wraps the RAG graph in a Streamlit interface:
- Two-column layout: chat on the left (2/3), transparency on the right (1/3)
- `st.session_state` keeps the graph loaded between reruns — not rebuilt on every message
- `clean_answer()` strips `<think>...</think>` blocks from Qwen's responses
- Transparency panel shows deduplicated source filenames, prompt/answer/total token counts, and an expandable full prompt viewer

`.streamlit/config.toml` disables the file watcher to suppress harmless `torchvision` warnings from the `transformers` package.

**Run it:**
\```bash
uv run streamlit run app.py
\```

## Phase 7 — Demo & Wrap-Up

Project complete. No new code.

**Good test questions:**
- "What are the phases of a cybersecurity assessment?" (internal doc)
- "What is Techvision's mission?" (public data)
- "What is Techvision's annual revenue?" (should say: I don't know)

**Possible extensions:**
- Add a decide node to skip retrieval for greetings (full Agentic RAG)
- Add MemorySaver checkpointing for persistent memory across refreshes
- Add LangSmith tracing for graph visualization
- Swap ChromaDB for Typesense for hybrid search
- Add score threshold to skip LLM call when no good match exists