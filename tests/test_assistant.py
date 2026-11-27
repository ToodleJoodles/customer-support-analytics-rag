"""
tests/test_assistant.py – Unit tests for the query router (src/assistant.py).
"""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from src.assistant import ask, classify_query


# ---------------------------------------------------------------------------
# classify_query
# ---------------------------------------------------------------------------

class TestClassifyQuery:
    # Analytics queries
    @pytest.mark.parametrize("query,expected_mode", [
        ("How many tickets were created last week?", "analytics"),
        ("Show me the CSAT score breakdown", "analytics"),
        # "What is the SLA breach rate?" triggers both RAG ("what is") and analytics → hybrid
        ("Show SLA breach rate by priority", "analytics"),
        ("Give me a summary report of ticket trends", "analytics"),
        # "What is the average resolution time?" same situation → test pure analytics phrasing
        ("Show average resolution time per category", "analytics"),
        ("Show ticket volume by category", "analytics"),
        ("What are the p90 resolution times?", "analytics"),
    ])
    def test_analytics_queries(self, query, expected_mode):
        mode = classify_query(query)
        assert mode == expected_mode

    # RAG queries
    @pytest.mark.parametrize("query,expected_mode", [
        ("What is the refund policy?", "rag"),
        ("How do I return an item?", "rag"),
        ("How can I reset my password?", "rag"),
        ("Explain the shipping policy", "rag"),
        ("How do I cancel my subscription?", "rag"),
        ("What are the steps to initiate a return?", "rag"),
    ])
    def test_rag_queries(self, query, expected_mode):
        mode = classify_query(query)
        assert mode == expected_mode

    def test_unrecognised_query_defaults_to_rag(self):
        mode = classify_query("random xyz question")
        assert mode == "rag"


# ---------------------------------------------------------------------------
# ask() – end-to-end with mocked backends
# ---------------------------------------------------------------------------

def _mock_rag_result(query: str = "test", low_conf: bool = False) -> dict:
    return {
        "query":          query,
        "answer":         "Mocked RAG answer.",
        "citations":      [{"index": 1, "source": "policy.md", "title": "Policy",
                            "similarity": 0.85}],
        "chunks_used":    1,
        "low_confidence": low_conf,
    }


def _mock_analytics_result() -> dict:
    import pandas as pd
    return {
        "total_tickets_90d":      1000,
        "overall_avg_csat":       4.2,
        "overall_sla_breach_pct": 12.5,
        "trends":                 pd.DataFrame(),
        "sla_stats":              pd.DataFrame(),
        "csat":                   {"distribution": pd.DataFrame(),
                                   "by_category": pd.DataFrame(),
                                   "monthly_trend": pd.DataFrame()},
        "category_performance":   pd.DataFrame(),
    }


class TestAsk:
    def test_rag_mode_returns_correct_keys(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        with patch("src.assistant.rag_query", return_value=_mock_rag_result()):
            result = ask("What is the refund policy?")
        assert result["mode"] == "rag"
        for key in ("query", "answer", "citations"):
            assert key in result

    def test_analytics_mode_returns_correct_keys(self):
        with patch("src.assistant.build_summary_report", return_value=_mock_analytics_result()):
            result = ask("How many tickets this week?", force_mode="analytics")
        assert result["mode"] == "analytics"
        assert "answer" in result
        assert "1,000" in result["answer"] or "1000" in result["answer"]

    def test_hybrid_mode_combines_both(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        with (
            patch("src.assistant.build_summary_report", return_value=_mock_analytics_result()),
            patch("src.assistant.rag_query", return_value=_mock_rag_result()),
        ):
            result = ask("SLA breach trends and refund policy", force_mode="hybrid")
        assert result["mode"] == "hybrid"
        assert "From Analytics" in result["answer"]
        assert "From Knowledge Base" in result["answer"]

    def test_force_mode_overrides_classifier(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        # Force analytics mode even on a RAG-looking query
        with patch("src.assistant.build_summary_report", return_value=_mock_analytics_result()):
            result = ask("What is the refund policy?", force_mode="analytics")
        assert result["mode"] == "analytics"

    def test_analytics_error_handled_gracefully(self):
        with patch("src.assistant.build_summary_report", side_effect=RuntimeError("DB error")):
            result = ask("ticket trends?", force_mode="analytics")
        assert result.get("error") is True
        assert "failed" in result["answer"].lower()

    def test_low_confidence_propagated(self, monkeypatch):
        import src.config as cfg
        monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
        with patch("src.assistant.rag_query", return_value=_mock_rag_result(low_conf=True)):
            result = ask("unknown xyz", force_mode="rag")
        assert result.get("low_confidence") is True
