"""
tests/test_ingest.py – Unit tests for synthetic data generation and loaders.
"""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from src.ingest import (
    FAQ_DOCS,
    CATEGORIES,
    PRIORITIES,
    STATUSES,
    _rand_id,
    _rand_datetime,
    generate_tickets,
)


class TestRandHelpers:
    def test_rand_id_has_correct_prefix(self):
        result = _rand_id("TKT", 6)
        assert result.startswith("TKT")
        assert len(result) == 9  # 3 + 6

    def test_rand_id_digits_only_suffix(self):
        result = _rand_id("X", 10)
        assert result[1:].isdigit()

    def test_rand_datetime_in_range(self):
        from datetime import datetime, timezone, timedelta
        dt = _rand_datetime(days_back=30)
        now = datetime.now(timezone.utc)
        assert now - timedelta(days=31) < dt <= now


class TestGenerateTickets:
    def test_returns_correct_count(self):
        tickets = generate_tickets(10)
        assert len(tickets) == 10

    def test_all_required_fields_present(self):
        tickets = generate_tickets(5)
        required = {
            "ticket_id", "customer_id", "customer_name", "customer_email",
            "category", "priority", "status", "subject", "description",
        }
        for t in tickets:
            assert required.issubset(t.keys()), f"Missing keys in {t}"

    def test_category_values_valid(self):
        tickets = generate_tickets(50)
        for t in tickets:
            assert t["category"] in CATEGORIES

    def test_priority_values_valid(self):
        tickets = generate_tickets(50)
        for t in tickets:
            assert t["priority"] in PRIORITIES

    def test_status_values_valid(self):
        tickets = generate_tickets(50)
        for t in tickets:
            assert t["status"] in STATUSES

    def test_resolved_tickets_have_resolved_at(self):
        tickets = generate_tickets(100)
        for t in tickets:
            if t["status"] in ("resolved", "closed"):
                assert t["resolved_at"] is not None
                assert t["resolution_time_hours"] is not None

    def test_open_tickets_have_no_resolved_at(self):
        tickets = generate_tickets(100)
        open_tickets = [t for t in tickets if t["status"] == "open"]
        for t in open_tickets:
            assert t["resolved_at"] is None

    def test_ticket_ids_are_unique(self):
        tickets = generate_tickets(200)
        ids = [t["ticket_id"] for t in tickets]
        assert len(ids) == len(set(ids))

    def test_csat_scores_in_valid_range(self):
        tickets = generate_tickets(100)
        for t in tickets:
            if t["csat_score"] is not None:
                assert 1 <= t["csat_score"] <= 5

    def test_resolution_time_positive(self):
        tickets = generate_tickets(100)
        for t in tickets:
            if t["resolution_time_hours"] is not None:
                assert t["resolution_time_hours"] > 0

    def test_large_generation_performance(self):
        """Generate 500 tickets – should complete quickly."""
        import time
        start = time.time()
        tickets = generate_tickets(500)
        elapsed = time.time() - start
        assert len(tickets) == 500
        assert elapsed < 5.0, f"generation took {elapsed:.2f}s"


class TestFaqDocs:
    def test_faq_docs_non_empty(self):
        assert len(FAQ_DOCS) > 0

    def test_faq_docs_have_required_fields(self):
        for doc in FAQ_DOCS:
            assert "source" in doc
            assert "content" in doc
            assert len(doc["content"]) > 50

    def test_faq_docs_have_valid_doc_types(self):
        valid_types = {"faq", "policy", "guide"}
        for doc in FAQ_DOCS:
            assert doc.get("doc_type", "policy") in valid_types
