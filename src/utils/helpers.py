# src/utils/helpers.py
# Author: Pranav Tyagi
# Small helper functions - used everywhere in the pipeline

import time
import hashlib
import functools
from pathlib import Path
from src.utils.logger import app_logger

# Allowed document types
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


def timer_decorator(func):
    """Measures and logs how long a function takes to run."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        app_logger.debug(f"{func.__name__} ran in {elapsed:.2f}s")
        return result
    return wrapper


def generate_document_id(content: str, filename: str = "") -> str:
    """
    Creates a unique 16-char ID for each document.
    Same document always gets same ID (SHA-256 based).
    """
    raw = f"{filename}_{content[:500]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def validate_file_type(filepath: str) -> bool:
    """Returns True if file extension is allowed, False otherwise."""
    ext = Path(filepath).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def format_file_size(size_bytes: int) -> str:
    """Converts bytes to human-readable format like 2.5 MB."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / (1024 ** 2):.1f} MB"
    return f"{size_bytes / (1024 ** 3):.1f} GB"


def chunk_text_by_sentences(text: str, max_size: int = 1000) -> list:
    """
    Fallback chunker when LangChain splitter fails.
    Splits by sentence endings into manageable chunks.
    """
    sentences = text.replace("!", ".").replace("?", ".").split(".")
    chunks, current = [], ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) < max_size:
            current += sentence + ". "
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + ". "

    if current:
        chunks.append(current.strip())

    return chunks
