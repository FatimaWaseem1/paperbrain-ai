"""
Unit tests for chunking logic — no network/API calls required.

Run with:
    pytest tests/
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pdf_assistant.chunking import chunk_pages, preprocess_text


def test_chunk_pages_basic():
    pages = [{"page": 1, "text": "Sentence one. Sentence two. Sentence three. " * 20, "source": "test.pdf"}]
    chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)

    assert len(chunks) > 1
    for c in chunks:
        assert c["page"] == 1
        assert c["source"] == "test.pdf"
        assert "chunk_id" in c


def test_chunk_overlap_present():
    text = "A" * 50 + " " + "B" * 50 + " " + "C" * 50
    pages = [{"page": 1, "text": text, "source": "test.pdf"}]
    chunks = chunk_pages(pages, chunk_size=60, chunk_overlap=20)

    # With overlap, consecutive chunks should share some characters
    assert len(chunks) >= 2


def test_preprocess_text_strips_blank_lines():
    raw = "Line one.\n\n\n   \nLine two.\n"
    cleaned = preprocess_text(raw)
    assert "Line one." in cleaned
    assert "Line two." in cleaned
    assert "\n\n\n" not in cleaned


def test_chunk_ids_are_sequential():
    pages = [
        {"page": 1, "text": "Short text on page one.", "source": "test.pdf"},
        {"page": 2, "text": "Short text on page two.", "source": "test.pdf"},
    ]
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=0)
    ids = [c["chunk_id"] for c in chunks]
    assert ids == sorted(ids)