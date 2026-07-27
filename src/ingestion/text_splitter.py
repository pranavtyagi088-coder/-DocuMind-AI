# src/ingestion/text_splitter.py
# Author: Pranav Tyagi
# Splits large documents into overlapping chunks for RAG pipeline

from dataclasses import dataclass
from typing import List
from src.utils.logger import app_logger
from src.ingestion.document_loader import Document


@dataclass
class TextChunk:
    """A single chunk of text with its source metadata."""
    content: str
    chunk_index: int
    metadata: dict


class RecursiveTextSplitter:
    """
    Wraps LangChain's RecursiveCharacterTextSplitter.
    Splits by paragraphs first, then sentences, then words.
    Overlap ensures context isn't lost between chunks.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Priority order for splitting points
        self.separators = ["\n\n", "\n", ".", "?", "!", " ", ""]

    def split_document(self, document: Document) -> List[TextChunk]:
        """Split a Document object into list of TextChunks."""
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=self.separators,
                length_function=len
            )

            raw_chunks = splitter.split_text(document.content)

            chunks = []
            for i, chunk_text in enumerate(raw_chunks):
                chunk = TextChunk(
                    content=chunk_text,
                    chunk_index=i,
                    metadata={
                        **document.metadata,
                        "chunk_index": i,
                        "total_chunks": len(raw_chunks),
                        "doc_id": document.doc_id
                    }
                )
                chunks.append(chunk)

            app_logger.info(
                f"Split '{document.metadata.get('filename', 'unknown')}' "
                f"into {len(chunks)} chunks"
            )
            return chunks

        except Exception as e:
            app_logger.error(f"Splitting failed: {e}")
            raise

    def get_splitter_stats(self, chunks: List[TextChunk]) -> dict:
        """Returns useful stats about the chunks produced."""
        if not chunks:
            return {}

        sizes = [len(c.content) for c in chunks]
        return {
            "total_chunks": len(chunks),
            "avg_chunk_size": sum(sizes) // len(sizes),
            "min_chunk_size": min(sizes),
            "max_chunk_size": max(sizes)
        }
