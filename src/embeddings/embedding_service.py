# src/embeddings/embedding_service.py
# Author: Pranav Tyagi
# Wraps OpenAI embeddings API for document and query vectorization

from typing import List
from configs.settings import get_settings
from src.utils.logger import app_logger
from src.utils.helpers import timer_decorator


class EmbeddingService:
    """
    Converts text -> 1536-dim vectors using OpenAI's ada-002.
    These vectors capture semantic meaning, not just keywords.
    """

    def __init__(self):
        settings = get_settings()
        self.model = settings.embedding_model
        self._client = None

    def _get_client(self):
        """Lazy initialization - only connects when needed."""
        if self._client is None:
            from langchain_openai import OpenAIEmbeddings
            settings = get_settings()
            self._client = OpenAIEmbeddings(
                openai_api_key=settings.openai_api_key,
                model=self.model
            )
        return self._client

    @timer_decorator
    def embed_text(self, text: str) -> List[float]:
        """Embeds a single text string - used for user queries."""
        try:
            client = self._get_client()
            vector = client.embed_query(text)
            app_logger.debug(f"Embedded query: {len(text)} chars -> {len(vector)}d vector")
            return vector
        except Exception as e:
            app_logger.error(f"Embedding failed: {e}")
            raise

    @timer_decorator
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Batch embeds multiple texts - used for document chunks."""
        try:
            client = self._get_client()
            vectors = client.embed_documents(texts)
            app_logger.info(f"Batch embedded {len(texts)} texts")
            return vectors
        except Exception as e:
            app_logger.error(f"Batch embedding failed: {e}")
            raise

    def embed_chunks(self, chunks: list) -> List[dict]:
        """
        Takes TextChunk objects, adds embeddings to each.
        Returns list of dicts ready for ChromaDB insertion.
        """
        texts = [chunk.content for chunk in chunks]
        vectors = self.embed_texts(texts)

        result = []
        for chunk, vector in zip(chunks, vectors):
            result.append({
                "content": chunk.content,
                "embedding": vector,
                "metadata": chunk.metadata,
                "chunk_index": chunk.chunk_index
            })

        return result
