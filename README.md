# RAG Pipeline — Step by Step Guide

## What You're Building
A complete Retrieval-Augmented Generation (RAG) system that:
1. Takes any document as input
2. Breaks it into chunks and stores them in ChromaDB
3. When you ask a question, finds the most relevant chunks
4. Sends those chunks to Claude and gets a precise answer

---

## Setup (Do This Once)

```bash
# 1. Create a project folder and go into it
mkdir rag_project
cd rag_project

# 2. Copy all the step files into this folder

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Set your Anthropic API key (get it from console.anthropic.com)
export ANTHROPIC_API_KEY=sk-ant-your-key-here
```

---

## Run Each Step in Order

### Step 1 — Understand Chunking
```bash
python step1_chunk.py
```
**What you'll see:** The document broken into small overlapping pieces.
**What to understand:** Why chunk_overlap exists — context isn't lost at boundaries.

---

### Step 2 — Understand Embeddings
```bash
python step2_embed.py
```
**What you'll see:** Each chunk converted into a list of 384 numbers.
**What to understand:** Similar text → similar numbers. This is how semantic search works.
**Note:** Downloads ~80MB model on first run. Normal.

---

### Step 3 — Build the Vector Store
```bash
python step3_vectorstore.py
```
**What you'll see:** ChromaDB created, similarity search results for test queries.
**What to understand:** ChromaDB finds chunks by meaning, not exact keywords.
**Note:** Creates a `chroma_db/` folder — this is your vector database on disk.

---

### Step 4 — Call Claude with Context
```bash
python step4_claude.py
```
**What you'll see:** Claude answering questions using only the document's content.
**What to understand:** Questions the doc answers → correct answer. Questions it doesn't → "I don't know."
**Requires:** ANTHROPIC_API_KEY set.

---

### Step 5 — Full Pipeline + Chatbot
```bash
python step5_full_pipeline.py
```
**What you'll see:** End-to-end RAG, plus a multi-turn chatbot demo.
**What to understand:** Multi-turn = full conversation history passed every time (Claude has no memory).

---

### Step 6 — REST API
```bash
uvicorn step6_api:app --reload --port 8000
```
Then open: http://localhost:8000/docs

**Test it:**
```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"text": "Anthropic was founded in 2021 by Dario Amodei and Daniela Amodei."}'

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Who founded Anthropic?"}'
```

---

## The Full Flow (Memorize This)

```
YOUR DOCUMENT
     ↓
[Step 1] CHUNK — break into 300-char pieces with 50-char overlap
     ↓
[Step 2] EMBED — convert each chunk to 384-dimensional vector
     ↓
[Step 3] STORE — save vectors in ChromaDB (local folder)

──── Above runs once. Below runs for every query. ────

USER QUESTION
     ↓
[Step 3] EMBED the question too
     ↓
[Step 3] SEARCH — find top 3 chunks closest to question
     ↓
[Step 4] PROMPT — inject chunks into Claude's system prompt
     ↓
[Step 4] GENERATE — Claude reads chunks, answers question
     ↓
ANSWER
```

---

## Common Errors and Fixes

| Error | Fix |
|-------|-----|
| `anthropic.AuthenticationError` | Check your API key is set correctly |
| `No module named 'langchain'` | Run `pip install -r requirements.txt` |
| `chroma_db not found` | Run step3 before step4 (build the store first) |
| Model downloads slowly | Normal on first run, cached after |

---

## Interview Questions You Can Now Answer

After running all 6 steps, you can answer these from real experience:

- "Walk me through your RAG pipeline" → describe the 6 steps above
- "How did you handle chunking?" → RecursiveCharacterTextSplitter, 300 chars, 50 overlap
- "What embedding model?" → all-MiniLM-L6-v2, 384 dimensions, local, free
- "Why ChromaDB?" → local, no API key, air-gapped friendly, easy setup
- "How do you handle context window limits?" → RAG itself — only send relevant chunks, not full doc
- "How does multi-turn work?" → pass full conversation history every API call, Claude has no memory
