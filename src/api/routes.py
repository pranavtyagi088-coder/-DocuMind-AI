# src/api/routes.py
# Author: Pranav Tyagi
# REST API layer built with FastAPI for the RAG pipeline

import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

from src.chains.rag_chain import RAGChain
from src.utils.logger import app_logger

# Create FastAPI app instance
app = FastAPI(
    title="DocuMind AI API",
    description="Intelligent Document Q&A System by Pranav Tyagi",
    version="1.0.0"
)

# Allow all origins for local dev (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Single shared RAG chain instance across requests
rag = RAGChain()


# --- Request/Response Models ---

class QuestionRequest(BaseModel):
    question: str
    top_k: Optional[int] = None


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]
    chunks_found: int


# --- API Endpoints ---

@app.get("/")
def root():
    """Health check - confirms API is alive."""
    return {
        "message": "DocuMind AI is running!",
        "author": "Pranav Tyagi",
        "github": "https://github.com/pranavtyagi088-coder"
    }


@app.get("/health")
def health_check():
    """Detailed system health status."""
    return rag.get_system_status()


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF/TXT/MD file.
    File is temporarily saved, processed, then temp file deleted.
    """
    allowed = [".pdf", ".txt", ".md"]
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}"
        )

    # Save to temp file for processing
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = rag.ingest_document(tmp_path)
        result["original_filename"] = file.filename
        app_logger.info(f"Uploaded: {file.filename}")
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Always cleanup temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """
    Ask a question about uploaded documents.
    Returns answer with source citations.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = rag.ask(request.question)
    return AnswerResponse(
        answer=result["answer"],
        sources=result["sources"],
        chunks_found=result["chunks_found"]
    )


@app.post("/clear-history")
def clear_chat_history():
    """Reset conversation history without removing documents."""
    rag.clear_history()
    return {"message": "Chat history cleared successfully"}


@app.get("/status")
def get_status():
    """Returns document stats and system info."""
    return rag.get_system_status()
