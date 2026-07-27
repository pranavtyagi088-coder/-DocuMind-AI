# src/ingestion/document_loader.py
# Author: Pranav Tyagi
# Loads different file types and converts them to Document objects

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from src.utils.logger import app_logger
from src.utils.helpers import generate_document_id, validate_file_type


@dataclass
class Document:
    """Represents a loaded document with content and metadata."""
    content: str
    metadata: dict = field(default_factory=dict)
    doc_id: str = ""

    def __post_init__(self):
        # Auto-generate ID if not provided
        if not self.doc_id:
            self.doc_id = generate_document_id(
                self.content,
                self.metadata.get("filename", "")
            )


class PDFLoader:
    """Loads PDF files using pypdf library."""

    def load(self, filepath: str) -> Document:
        try:
            import pypdf
            reader = pypdf.PdfReader(filepath)

            # Extract text from all pages
            pages_text = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                pages_text.append(text)

            content = "\n\n".join(pages_text)

            if not content.strip():
                raise ValueError("PDF has no extractable text")

            app_logger.info(f"PDF loaded: {Path(filepath).name} | {len(reader.pages)} pages")

            return Document(
                content=content,
                metadata={
                    "filename": Path(filepath).name,
                    "filepath": str(filepath),
                    "file_type": "pdf",
                    "page_count": len(reader.pages)
                }
            )
        except Exception as e:
            app_logger.error(f"PDF load failed: {e}")
            raise


class TextLoader:
    """Loads plain text and markdown files."""

    def load(self, filepath: str) -> Document:
        try:
            path = Path(filepath)
            content = path.read_text(encoding="utf-8")

            if not content.strip():
                raise ValueError("File is empty")

            file_type = "markdown" if path.suffix == ".md" else "text"
            app_logger.info(f"Text file loaded: {path.name} | {len(content)} chars")

            return Document(
                content=content,
                metadata={
                    "filename": path.name,
                    "filepath": str(filepath),
                    "file_type": file_type,
                    "char_count": len(content)
                }
            )
        except Exception as e:
            app_logger.error(f"Text load failed: {e}")
            raise


class DocumentLoaderFactory:
    """
    Factory class - automatically picks the right loader
    based on file extension. Add new loaders here easily.
    """

    _loaders = {
        ".pdf": PDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader,
    }

    @classmethod
    def load(cls, filepath: str) -> Document:
        """Main entry point - pass any supported file path."""
        if not validate_file_type(filepath):
            raise ValueError(f"Unsupported file type: {Path(filepath).suffix}")

        ext = Path(filepath).suffix.lower()
        loader_class = cls._loaders.get(ext)

        if not loader_class:
            raise ValueError(f"No loader found for: {ext}")

        return loader_class().load(filepath)
