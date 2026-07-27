# src/retriever/retriever.py
# Author: Pranav Tyagi
# Semantic search layer - query -> embed -> search -> filter

from typing import List, Optional
from configs.settings import get_settings
from src.embeddings.embedding_service import EmbeddingService
from src.vectorstore.chroma_store import ChromaVectorStore
from src.utils.logger import app_logger


class DocumentRetriever:
    """
    Connects embedding + vector store for intelligent retrieval.
    Filters by similarity threshold to avoid hallucination.
    """

    def __init__(self):
        settings = get_settings()
        self.top_k = settings.top_k_results
        self.threshold = settings.similarity_threshold
        self.embedder = EmbeddingService()
        self.store = ChromaVectorStore()

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[dict]:
        """
        Main retrieval function.
        Returns chunks that are semantically similar to the query.
        """
        try:
            k = top_k or self.top_k

            # Step 1: Convert query text to vector
            query_vector = self.embedder.embed_text(query)

            # Step 2: Find similar chunks in ChromaDB
            raw_results = self.store.similarity_search(query_vector, top_k=k)

            # Step 3: Filter out low-confidence results
            filtered = [
                r for r in raw_results
                if r["similarity_score"] >= self.threshold
            ]

            app_logger.info(
                f"Retrieved {len(filtered)}/{len(raw_results)} chunks "
                f"(threshold: {self.threshold})"
            )

            return filtered

        except Exception as e:
            app_logger.error(f"Retrieval failed: {e}")
            raise

    def format_context(self, retrieved_chunks: List[dict]) -> str:
        """
        Formats retrieved chunks into a single context string
        for the LLM prompt. Includes source info for citations.
        """
        if not retrieved_chunks:
            return "No relevant context found in the document."

        parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            filename = chunk["metadata"].get("filename", "Unknown")
            score = chunk["similarity_score"]
            parts.append(
                f"[Source {i}: {filename} | Relevance: {score:.2%}]\n"
                f"{chunk['content']}\n"
            )

        return "\n---\n".join(parts)

    def get_source_documents(self, retrieved_chunks: List[dict]) -> List[str]:
        """Returns unique list of source filenames from retrieved chunks."""
        seen = set()
        sources = []
        for chunk in retrieved_chunks:
            name = chunk["metadata"].get("filename", "Unknown")
            if name not in seen:
                seen.add(name)
                sources.append(name)
        return sources
