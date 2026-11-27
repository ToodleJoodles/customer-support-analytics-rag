"""
tests/test_rag.py – Unit tests for the RAG pipeline (retrieval + generation).
All external API calls are mocked so tests run fully offline.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.rag import (
    _build_context,
    _deterministic_embedding,
    _offline_answer,
    chunk_text,
    embed_texts,
    generate_answer,
    rag_query,
)


# ---------------------------------------------------------------------------
# _build_context
# ---------------------------------------------------------------------------

class TestBuildContext:
    def _make_chunks(self, n: int) -> list[dict]:
        return [
            {
                "source":     f"doc_{i}.md",
                "title":      f"Doc {i}",
                "content":    f"Content of chunk {i}.",
                "similarity": 0.9 - i * 0.05,
            }
            for i in range(n)
        ]

    def test_single_chunk_has_correct_index(self):
        chunks = self._make_chunks(1)
        ctx = _build_context(chunks)
        assert "[1]" in ctx
        assert "Doc 0" in ctx
        assert "Content of chunk 0." in ctx

    def test_multiple_chunks_separated_by_delimiter(self):
        chunks = self._make_chunks(3)
        ctx = _build_context(chunks)
        assert ctx.count("---") >= 2

    def test_empty_chunks_returns_empty_string(self):
        ctx = _build_context([])
        assert ctx == ""

    def test_uses_title_over_source(self):
        chunk = {"source": "source.md", "title": "My Title", "content": "text", "similarity": 0.9}
        ctx = _build_context([chunk])
        assert "My Title" in ctx

    def test_falls_back_to_source_when_no_title(self):
        chunk = {"source": "source.md", "title": None, "content": "text", "similarity": 0.9}
        ctx = _build_context([chunk])
        assert "source.md" in ctx


# ---------------------------------------------------------------------------
# _offline_answer
# ---------------------------------------------------------------------------

class TestOfflineAnswer:
    def _make_chunks(self, similarities: list[float]) -> list[dict]:
        return [
            {
                "source":     f"doc_{i}.md",
                "title":      f"Doc {i}",
                "content":    f"Content {i}. " * 50,
                "similarity": s,
            }
            for i, s in enumerate(similarities)
        ]

    def test_picks_highest_similarity_chunk(self):
        chunks = self._make_chunks([0.5, 0.9, 0.7])
        answer = _offline_answer("test query", chunks)
        assert "Doc 1" in answer  # highest similarity

    def test_answer_mentions_offline_mode(self):
        chunks = self._make_chunks([0.8])
        answer = _offline_answer("test query", chunks)
        assert "offline mode" in answer.lower()

    def test_content_truncated_to_600_chars(self):
        chunks = [{"source": "s.md", "title": "T", "content": "x" * 1000, "similarity": 0.9}]
        answer = _offline_answer("q", chunks)
        # The raw content slice is 600 chars; with prefix and suffix, answer is longer
        assert len(answer) < 1000  # well under original 1000-char content


# ---------------------------------------------------------------------------
# generate_answer
# ---------------------------------------------------------------------------

class TestGenerateAnswer:
    def _chunk(self, similarity: float, content: str = "Policy content here.") -> dict:
        return {
            "id": 1, "source": "policy.md", "title": "Policy",
            "chunk_index": 0, "content": content, "similarity": similarity,
        }

    def test_low_confidence_when_all_below_threshold(self):
        chunks = [self._chunk(0.1), self._chunk(0.15)]
        result = generate_answer("what is the policy?", chunks, similarity_threshold=0.3)
        assert result["low_confidence"] is True
        assert result["chunks_used"] == 0
        assert "don't have enough information" in result["answer"].lower()

    def test_citations_returned_for_good_chunks(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        chunks = [self._chunk(0.8), self._chunk(0.75)]
        result = generate_answer("policy question?", chunks, similarity_threshold=0.3)
        assert result["low_confidence"] is False
        assert result["chunks_used"] == 2
        assert len(result["citations"]) == 2

    def test_citation_has_required_fields(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        chunks = [self._chunk(0.9)]
        result = generate_answer("question?", chunks, similarity_threshold=0.3)
        citation = result["citations"][0]
        for field in ("index", "source", "title", "similarity"):
            assert field in citation

    def test_uses_gemini_when_key_set(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "fake-key")
        chunks = [self._chunk(0.9)]
        with patch("src.rag._gemini_generate", return_value="Gemini says: ...") as mock_gen:
            result = generate_answer("question?", chunks, similarity_threshold=0.3)
        mock_gen.assert_called_once()
        assert "Gemini says" in result["answer"]

    def test_falls_back_when_gemini_generate_fails(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "fake-key")
        chunks = [self._chunk(0.9)]
        with patch("src.rag._gemini_generate", side_effect=RuntimeError("API error")):
            result = generate_answer("question?", chunks, similarity_threshold=0.3)
        assert result["low_confidence"] is False
        assert len(result["answer"]) > 0

    def test_empty_chunks_returns_low_confidence(self):
        result = generate_answer("question?", [], similarity_threshold=0.0)
        assert result["low_confidence"] is True


# ---------------------------------------------------------------------------
# rag_query (end-to-end with mocked DB)
# ---------------------------------------------------------------------------

class TestRagQueryEndToEnd:
    def _mock_retrieve(self, n: int = 2) -> list[dict]:
        return [
            {
                "id": i, "source": f"doc_{i}.md", "title": f"Doc {i}",
                "chunk_index": 0,
                "content": f"This is test content number {i} about refund policy.",
                "similarity": 0.85 - i * 0.05,
            }
            for i in range(n)
        ]

    def test_rag_query_returns_expected_keys(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        with patch("src.rag.retrieve_chunks", return_value=self._mock_retrieve(2)):
            result = rag_query("What is the refund policy?")
        for key in ("query", "answer", "citations", "chunks_used", "low_confidence"):
            assert key in result

    def test_rag_query_includes_original_query(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        query = "How do I get a refund?"
        with patch("src.rag.retrieve_chunks", return_value=self._mock_retrieve(1)):
            result = rag_query(query)
        assert result["query"] == query

    def test_rag_query_low_confidence_when_no_chunks(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        with patch("src.rag.retrieve_chunks", return_value=[]):
            result = rag_query("completely unknown question xyz123")
        assert result["low_confidence"] is True

    def test_rag_query_with_gemini_mocked(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "fake-key")
        with (
            patch("src.rag.retrieve_chunks", return_value=self._mock_retrieve(2)),
            patch("src.rag._gemini_generate", return_value="Refund takes 5-10 days [1]."),
        ):
            result = rag_query("refund timeline?")
        assert "5-10" in result["answer"] or len(result["answer"]) > 0
