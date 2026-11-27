"""
tests/test_embeddings.py – Unit tests for the embedding layer.
"""

from __future__ import annotations

import hashlib
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.rag import _deterministic_embedding, embed_texts


class TestDeterministicEmbedding:
    def test_returns_correct_dimension(self):
        vec = _deterministic_embedding("hello", dim=768)
        assert len(vec) == 768

    def test_is_unit_vector(self):
        vec = np.array(_deterministic_embedding("test text", dim=768))
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-6

    def test_deterministic_same_input(self):
        v1 = _deterministic_embedding("same text")
        v2 = _deterministic_embedding("same text")
        assert v1 == v2

    def test_different_inputs_produce_different_vectors(self):
        v1 = _deterministic_embedding("text one")
        v2 = _deterministic_embedding("text two")
        assert v1 != v2

    def test_custom_dimension(self):
        vec = _deterministic_embedding("hello", dim=128)
        assert len(vec) == 128


class TestEmbedTexts:
    def test_empty_list_returns_empty(self):
        result = embed_texts([])
        assert result == []

    def test_uses_offline_fallback_when_no_key(self, monkeypatch):
        """With no API key, embed_texts should use the deterministic fallback."""
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        result = embed_texts(["hello", "world"])
        assert len(result) == 2
        assert len(result[0]) == 768

    def test_multiple_texts_return_multiple_vectors(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        texts = ["alpha", "beta", "gamma"]
        result = embed_texts(texts)
        assert len(result) == len(texts)

    def test_offline_vectors_are_deterministic(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        r1 = embed_texts(["consistent text"])
        r2 = embed_texts(["consistent text"])
        assert r1 == r2

    def test_uses_gemini_when_key_set(self, monkeypatch):
        """When a key is set, embed_texts should call _gemini_embed."""
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "fake-key-abc")
        fake_emb = [[0.1] * 768]
        with patch("src.rag._gemini_embed", return_value=fake_emb) as mock_embed:
            result = embed_texts(["test"])
        mock_embed.assert_called_once_with(["test"], "fake-key-abc")
        assert result == fake_emb

    def test_falls_back_when_gemini_raises(self, monkeypatch):
        """If _gemini_embed raises, embed_texts should fall back to deterministic."""
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "fake-key-abc")
        with patch("src.rag._gemini_embed", side_effect=RuntimeError("API down")):
            result = embed_texts(["fallback test"])
        assert len(result) == 1
        assert len(result[0]) == 768
