# src/vectorstore/chroma_store.py
# Author: Pranav Tyagi
# Manages vector storage and similarity search via ChromaDB

from typing import List, Optional
from configs.settings import get_settings
from src.utils.logger import app_logger


class ChromaVectorStore:
    """
    Persistent vector database using ChromaDB.
    Cosine similarity finds semantically similar chunks.
    Data survives application restarts.
    """

    def __init__(self):
        settings = get_settings()
        self.persist_dir = settings.chroma_persist_dir
        self.collection_name = settings.collection_name
        self._collection = None
        self._client = None

    def _get_collection(self):
        """Initialize ChromaDB client and collection lazily."""
        if self._collection is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False)
            )

            # Get or create collection with cosine similarity
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            app_logger.info(f"ChromaDB ready: {self.collection_name}")

        return self._collection

    def _clean_metadata(self, metadata: dict) -> dict:
        """ChromaDB only allows str/int/float/bool values in metadata."""
        clean = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            else:
                clean[key] = str(value)
        return clean

    def add_documents(self, embedded_chunks: List[dict]) -> int:
        """
        Stores embedded chunks in ChromaDB.
        Processes in batches of 100 to avoid memory issues.
        """
        collection = self._get_collection()
        batch_size = 100
        total_added = 0

        for i in range(0, len(embedded_chunks), batch_size):
            batch = embedded_chunks[i:i + batch_size]

            ids = [f"chunk_{i+j}_{hash(b['content'])}" for j, b in enumerate(batch)]
            embeddings = [b["embedding"] for b in batch]
            documents = [b["content"] for b in batch]
            metadatas = [self._clean_metadata(b["metadata"]) for b in batch]

            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            total_added += len(batch)

        app_logger.info(f"Stored {total_added} chunks in ChromaDB")
        return total_added

    def similarity_search(self, query_embedding: List[float], top_k: int = 5) -> List[dict]:
        """
        Finds top_k most similar chunks to the query vector.
        Returns results with similarity scores (0=different, 1=identical).
        """
        collection = self._get_collection()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count() or 1)
        )

        if not results["documents"] or not results["documents"][0]:
            return []

        # Convert cosine distance (0-2) to similarity score (0-1)
        output = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            similarity = 1 - (distance / 2)
            output.append({
                "content": doc,
                "metadata": meta,
                "similarity_score": round(similarity, 4)
            })

        return output

    def get_collection_stats(self) -> dict:
        """Returns info about stored documents."""
        try:
            collection = self._get_collection()
            return {
                "total_chunks": collection.count(),
                "collection_name": self.collection_name,
                "persist_dir": self.persist_dir
            }
        except Exception:
            return {"total_chunks": 0}

    def clear_collection(self) -> bool:
        """Deletes all vectors - use with caution."""
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
            client.delete_collection(self.collection_name)
            self._collection = None
            app_logger.warning("Collection cleared!")
            return True
        except Exception as e:
            app_logger.error(f"Clear failed: {e}")
            return False
