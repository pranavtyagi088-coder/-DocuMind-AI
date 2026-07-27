# tests/unit/test_document_loader.py
# Author: Pranav Tyagi
# Tests for document loading functionality

import pytest
import tempfile
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.ingestion.document_loader import Document, TextLoader, DocumentLoaderFactory


class TestDocument:
    def test_doc_gets_auto_id(self):
        """Document should auto-generate an ID if none provided."""
        doc = Document(content="Hello world", metadata={"filename": "test.txt"})
        assert doc.doc_id != ""
        assert len(doc.doc_id) == 16

    def test_manual_id_preserved(self):
        doc = Document(content="content", metadata={}, doc_id="myid123")
        assert doc.doc_id == "myid123"


class TestTextLoader:
    def test_loads_txt_file(self):
        """TextLoader should correctly read a temp text file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt',
                                         delete=False, encoding='utf-8') as f:
            f.write("This is test content for DocuMind AI by Pranav Tyagi.")
            tmp_path = f.name

        try:
            loader = TextLoader()
            doc = loader.load(tmp_path)
            assert "Pranav Tyagi" in doc.content
            assert doc.metadata["file_type"] == "text"
        finally:
            os.unlink(tmp_path)


class TestDocumentLoaderFactory:
    def test_txt_routes_to_text_loader(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt',
                                         delete=False, encoding='utf-8') as f:
            f.write("Factory pattern test content here.")
            tmp_path = f.name

        try:
            doc = DocumentLoaderFactory.load(tmp_path)
            assert doc.content != ""
        finally:
            os.unlink(tmp_path)

    def test_invalid_extension_raises_error(self):
        with pytest.raises(ValueError):
            DocumentLoaderFactory.load("file.xyz")
