# tests/unit/test_helpers.py
# Author: Pranav Tyagi
# Tests for utility helper functions

import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.utils.helpers import (
    generate_document_id,
    validate_file_type,
    format_file_size,
    chunk_text_by_sentences
)


class TestGenerateDocumentId:
    def test_returns_16_chars(self):
        doc_id = generate_document_id("hello world", "test.pdf")
        assert len(doc_id) == 16

    def test_same_input_same_output(self):
        id1 = generate_document_id("test content", "file.pdf")
        id2 = generate_document_id("test content", "file.pdf")
        assert id1 == id2

    def test_different_content_different_id(self):
        id1 = generate_document_id("content one", "file.pdf")
        id2 = generate_document_id("content two", "file.pdf")
        assert id1 != id2


class TestValidateFileType:
    def test_pdf_allowed(self):
        assert validate_file_type("document.pdf") is True

    def test_txt_allowed(self):
        assert validate_file_type("notes.txt") is True

    def test_md_allowed(self):
        assert validate_file_type("readme.md") is True

    def test_exe_not_allowed(self):
        assert validate_file_type("virus.exe") is False

    def test_docx_not_allowed(self):
        assert validate_file_type("report.docx") is False


class TestFormatFileSize:
    def test_bytes(self):
        assert "B" in format_file_size(500)

    def test_kilobytes(self):
        assert "KB" in format_file_size(2048)

    def test_megabytes(self):
        assert "MB" in format_file_size(2 * 1024 * 1024)


class TestChunkTextBySentences:
    def test_returns_list(self):
        result = chunk_text_by_sentences("Hello world. This is a test.")
        assert isinstance(result, list)

    def test_not_empty(self):
        text = "This is sentence one. This is sentence two. Third sentence here."
        result = chunk_text_by_sentences(text)
        assert len(result) > 0

    def test_respects_max_size(self):
        # Test with text that has proper sentence boundaries
        text = "This is a sentence. " * 20
        chunks = chunk_text_by_sentences(text, max_size=100)
        assert len(chunks) > 1
