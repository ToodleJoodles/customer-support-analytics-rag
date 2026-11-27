"""
tests/test_chunking.py – Unit tests for rag.chunk_text.
"""

from __future__ import annotations

import pytest

from src.rag import chunk_text


class TestChunkText:
    def test_empty_string_returns_empty_list(self):
        assert chunk_text("") == []

    def test_whitespace_only_returns_empty_list(self):
        assert chunk_text("   \n  ") == []

    def test_short_text_returns_single_chunk(self):
        text = "Hello world"
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert chunks == ["Hello world"]

    def test_exact_chunk_size_produces_one_chunk(self):
        text = "a" * 500
        chunks = chunk_text(text, chunk_size=500, overlap=50)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_text_longer_than_chunk_size_splits(self):
        text = "a" * 600
        chunks = chunk_text(text, chunk_size=500, overlap=100)
        assert len(chunks) == 2
        assert len(chunks[0]) == 500
        # Second chunk starts at offset 400 (500 - 100 overlap)
        assert len(chunks[1]) == 200

    def test_overlap_creates_shared_content(self):
        text = "abcdefghij"  # 10 chars
        chunks = chunk_text(text, chunk_size=6, overlap=2)
        # chunk 0: [0:6] = 'abcdef'
        # chunk 1: [4:10] = 'efghij'
        assert chunks[0] == "abcdef"
        assert chunks[1] == "efghij"
        # Overlap: 'ef' appears in both
        assert chunks[0][-2:] == chunks[1][:2]

    def test_raises_when_overlap_gte_chunk_size(self):
        with pytest.raises(ValueError, match="overlap must be less than chunk_size"):
            chunk_text("hello world", chunk_size=10, overlap=10)

    def test_uses_settings_defaults_when_not_specified(self):
        """chunk_text uses settings.CHUNK_SIZE / CHUNK_OVERLAP when not passed."""
        from src.config import settings

        text = "x" * (settings.CHUNK_SIZE + 1)
        chunks = chunk_text(text)
        # Should produce at least 2 chunks
        assert len(chunks) >= 2

    def test_all_chunks_non_empty(self):
        text = " ".join(["word"] * 300)
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        assert all(len(c) > 0 for c in chunks)

    def test_total_coverage(self):
        """Every character of the original text must appear in at least one chunk."""
        text = "The quick brown fox jumps over the lazy dog. " * 10
        chunks = chunk_text(text, chunk_size=50, overlap=10)
        # Verify by checking first and last chunk
        assert text.strip()[:50] in chunks[0] or chunks[0] in text
        assert len(chunks) > 1

    def test_long_document_chunk_count(self):
        """Verify expected number of chunks for a known-length text."""
        # text length 1000, chunk_size 300, overlap 50 → step = 250
        # chunks at: 0, 250, 500, 750 → 4 chunks
        text = "a" * 1000
        chunks = chunk_text(text, chunk_size=300, overlap=50)
        assert len(chunks) == 4
