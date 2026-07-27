# src/chains/rag_chain.py
# Author: Pranav Tyagi
# Master pipeline: connects loader -> splitter -> embedder -> store -> LLM

from typing import Optional
from configs.settings import get_settings
from src.ingestion.document_loader import DocumentLoaderFactory
from src.ingestion.text_splitter import RecursiveTextSplitter
from src.embeddings.embedding_service import EmbeddingService
from src.vectorstore.chroma_store import ChromaVectorStore
from src.retriever.retriever import DocumentRetriever
from src.llm.llm_service import LLMService
from src.utils.logger import app_logger
from src.utils.helpers import timer_decorator


class RAGChain:
    """
    The complete RAG pipeline in one class.
    Phase 1 (ingest): Load -> Split -> Embed -> Store
    Phase 2 (ask): Retrieve -> Format -> Generate -> Return
    """

    def __init__(self):
        settings = get_settings()
        self.splitter = RecursiveTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        self.embedder = EmbeddingService()
        self.store = ChromaVectorStore()
        self.retriever = DocumentRetriever()
        self.llm = LLMService()
        self.chat_history = []
        self.loaded_documents = []

    @timer_decorator
    def ingest_document(self, filepath: str) -> dict:
        """
        Phase 1: Process and store a document.
        Returns stats about what was processed.
        """
        try:
            app_logger.info(f"Ingesting: {filepath}")

            # Step 1: Load the document
            document = DocumentLoaderFactory.load(filepath)
            app_logger.info(f"Loaded: {document.metadata.get('filename')}")

            # Step 2: Split into chunks
            chunks = self.splitter.split_document(document)
            stats = self.splitter.get_splitter_stats(chunks)

            # Step 3: Create embeddings
            embedded = self.embedder.embed_chunks(chunks)

            # Step 4: Store in ChromaDB
            stored_count = self.store.add_documents(embedded)

            # Track loaded docs
            filename = document.metadata.get("filename", "unknown")
            if filename not in self.loaded_documents:
                self.loaded_documents.append(filename)

            result = {
                "status": "success",
                "filename": filename,
                "chunks_created": len(chunks),
                "chunks_stored": stored_count,
                "doc_id": document.doc_id,
                **stats
            }

            app_logger.info(f"Ingestion complete: {result}")
            return result

        except Exception as e:
            app_logger.error(f"Ingestion failed: {e}")
            return {"status": "error", "message": str(e)}

    @timer_decorator
    def ask(self, question: str) -> dict:
        """
        Phase 2: Answer a question using the stored documents.
        Returns answer + sources + confidence info.
        """
        try:
            app_logger.info(f"Question: {question[:80]}...")

            # Step 1: Find relevant chunks
            chunks = self.retriever.retrieve(question)

            if not chunks:
                return {
                    "answer": "I couldn't find relevant information in the uploaded documents. "
                              "Please make sure a document is uploaded and try rephrasing your question.",
                    "sources": [],
                    "chunks_found": 0
                }

            # Step 2: Build context string
            context = self.retriever.format_context(chunks)
            sources = self.retriever.get_source_documents(chunks)

            # Step 3: Generate answer from LLM
            answer = self.llm.generate_response(
                question=question,
                context=context,
                chat_history=self.chat_history
            )

            # Step 4: Update chat history (keep last 20 messages)
            self.chat_history.append({"role": "user", "content": question})
            self.chat_history.append({"role": "assistant", "content": answer})
            if len(self.chat_history) > 20:
                self.chat_history = self.chat_history[-20:]

            return {
                "answer": answer,
                "sources": sources,
                "chunks_found": len(chunks),
                "top_similarity": chunks[0]["similarity_score"] if chunks else 0
            }

        except Exception as e:
            app_logger.error(f"Ask failed: {e}")
            return {"answer": f"Error: {str(e)}", "sources": [], "chunks_found": 0}

    def clear_history(self):
        """Reset conversation history while keeping documents."""
        self.chat_history = []
        app_logger.info("Chat history cleared")

    def get_system_status(self) -> dict:
        """Returns current system health and stats."""
        stats = self.store.get_collection_stats()
        return {
            "status": "ready",
            "loaded_documents": self.loaded_documents,
            "total_chunks": stats.get("total_chunks", 0),
            "history_length": len(self.chat_history)
        }
