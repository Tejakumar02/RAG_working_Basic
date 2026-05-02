# step6_api.py
# PURPOSE: Wrap the RAG pipeline in a FastAPI REST endpoint
# This is what you'd deploy — what you did in your internship

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from step5_full_pipeline import RAGPipeline

# -------------------------------------------------------
# WHY FASTAPI?
# - Your RAG pipeline is just Python right now
# - To make it usable by other apps/teams, wrap it in an API
# - FastAPI gives you automatic docs at /docs
# -------------------------------------------------------

app = FastAPI(title="RAG Document Q&A API")

# Initialize pipeline on startup
API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-api-key-here")
rag = RAGPipeline(API_KEY)


# -------------------------------------------------------
# REQUEST/RESPONSE MODELS
# -------------------------------------------------------
class IngestRequest(BaseModel):
    text: str                    # raw document text
    chunk_size: int = 300        # optional, defaults to 300
    chunk_overlap: int = 50      # optional, defaults to 50

class QueryRequest(BaseModel):
    question: str                # user's question
    k: int = 3                   # number of chunks to retrieve

class QueryResponse(BaseModel):
    question: str
    answer: str
    chunks_retrieved: int


# -------------------------------------------------------
# ENDPOINTS
# -------------------------------------------------------

@app.get("/health")
def health_check():
    """Check if the API is running"""
    return {"status": "ok", "model": "claude-haiku-4-5-20251001"}


@app.post("/ingest")
def ingest_document(request: IngestRequest):
    """
    Feed a document into the RAG pipeline
    Call this first before querying
    """
    try:
        num_chunks = rag.ingest(
            text=request.text,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        return {
            "status": "success",
            "chunks_created": num_chunks,
            "message": "Document ingested. You can now query it."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest):
    """
    Ask a question about the ingested document
    Returns Claude's answer based on retrieved context
    """
    try:
        # Retrieve relevant chunks
        chunks = rag.retrieve(request.question, k=request.k)

        # Generate answer
        answer = rag.generate(request.question, chunks)

        return QueryResponse(
            question=request.question,
            answer=answer,
            chunks_retrieved=len(chunks)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------------------------------------
# HOW TO RUN:
#   export ANTHROPIC_API_KEY=sk-ant-your-key
#   uvicorn step6_api:app --reload --port 8000
#
# HOW TO TEST (in browser):
#   http://localhost:8000/docs  ← auto-generated docs
#
# HOW TO TEST (with curl):
#   curl -X POST http://localhost:8000/ingest \
#     -H "Content-Type: application/json" \
#     -d '{"text": "Anthropic was founded in 2021 by Dario Amodei."}'
#
#   curl -X POST http://localhost:8000/query \
#     -H "Content-Type: application/json" \
#     -d '{"question": "Who founded Anthropic?"}'
# -------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
