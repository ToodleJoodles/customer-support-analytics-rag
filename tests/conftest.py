"""
tests/conftest.py – Shared fixtures for the test suite.

Provides:
- in-memory SQLite engine (via SQLAlchemy) for unit tests that need a DB
- pre-populated DataFrames for analytics tests
- mock patches for Gemini API calls
"""

from __future__ import annotations

import hashlib
import types
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _det_emb(text_content: str, dim: int = 768) -> list[float]:
    """Deterministic pseudo-embedding (mirrors rag._deterministic_embedding)."""
    digest = hashlib.sha256(text_content.encode()).hexdigest()
    seed   = int(digest[:8], 16)
    rng    = np.random.default_rng(seed)
    vec    = rng.standard_normal(dim)
    norm   = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


# ---------------------------------------------------------------------------
# SQLite engine for unit tests (no pgvector)
# ---------------------------------------------------------------------------

SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS support_tickets (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id             TEXT NOT NULL UNIQUE,
    customer_id           TEXT NOT NULL,
    customer_name         TEXT NOT NULL,
    customer_email        TEXT NOT NULL,
    category              TEXT NOT NULL,
    priority              TEXT NOT NULL DEFAULT 'medium',
    status                TEXT NOT NULL DEFAULT 'open',
    subject               TEXT NOT NULL,
    description           TEXT NOT NULL,
    agent_id              TEXT,
    agent_name            TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    resolved_at           TEXT,
    first_response_at     TEXT,
    resolution_time_hours REAL,
    csat_score            INTEGER
);

CREATE TABLE IF NOT EXISTS sla_targets (
    priority          TEXT PRIMARY KEY,
    response_hours    REAL NOT NULL,
    resolution_hours  REAL NOT NULL
);

INSERT OR IGNORE INTO sla_targets VALUES ('low',      24,  168);
INSERT OR IGNORE INTO sla_targets VALUES ('medium',    8,   72);
INSERT OR IGNORE INTO sla_targets VALUES ('high',      4,   24);
INSERT OR IGNORE INTO sla_targets VALUES ('critical',  1,    8);

CREATE TABLE IF NOT EXISTS policy_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    doc_type    TEXT NOT NULL DEFAULT 'policy',
    title       TEXT,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    token_count INTEGER,
    embedding   TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@pytest.fixture(scope="session")
def sqlite_engine():
    """Session-scoped in-memory SQLite engine with the support schema."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    with engine.begin() as conn:
        for stmt in SQLITE_DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.execute(text(stmt))
    yield engine
    engine.dispose()


@pytest.fixture()
def db_session(sqlite_engine):
    """Function-scoped SQLAlchemy session; rolls back after each test."""
    SessionLocal = sessionmaker(bind=sqlite_engine)
    session = SessionLocal()
    yield session
    session.rollback()
    session.close()


# ---------------------------------------------------------------------------
# Sample tickets DataFrame
# ---------------------------------------------------------------------------

SAMPLE_TICKETS = [
    # (ticket_id, category, priority, status, resolution_time_hours, csat_score, created_at)
    ("TKT-000001", "billing",   "high",     "resolved", 12.5, 5, "2026-10-01T10:00:00+00:00"),
    ("TKT-000002", "technical", "critical", "resolved",  5.0, 4, "2026-10-02T10:00:00+00:00"),
    ("TKT-000003", "shipping",  "medium",   "resolved", 48.0, 3, "2026-10-03T10:00:00+00:00"),
    ("TKT-000004", "billing",   "low",      "open",     None, None, "2026-10-04T10:00:00+00:00"),
    ("TKT-000005", "returns",   "medium",   "closed",   65.0, 4, "2026-10-05T10:00:00+00:00"),
    ("TKT-000006", "account",   "high",     "resolved", 20.0, 2, "2026-10-06T10:00:00+00:00"),
    ("TKT-000007", "general",   "low",      "resolved", 100.0, 5, "2026-10-07T10:00:00+00:00"),
    ("TKT-000008", "technical", "medium",   "in_progress", None, None, "2026-10-08T10:00:00+00:00"),
]


@pytest.fixture()
def sample_tickets_df() -> pd.DataFrame:
    cols = [
        "ticket_id", "category", "priority", "status",
        "resolution_time_hours", "csat_score", "created_at",
    ]
    df = pd.DataFrame(SAMPLE_TICKETS, columns=cols)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    return df


@pytest.fixture()
def populated_sqlite(sqlite_engine, sample_tickets_df):
    """Insert sample tickets into the SQLite engine for integration tests."""
    with sqlite_engine.begin() as conn:
        conn.execute(text("DELETE FROM support_tickets"))
        for _, row in sample_tickets_df.iterrows():
            conn.execute(
                text("""
                    INSERT OR IGNORE INTO support_tickets
                        (ticket_id, customer_id, customer_name, customer_email,
                         category, priority, status, subject, description,
                         created_at, updated_at, resolved_at, first_response_at,
                         resolution_time_hours, csat_score)
                    VALUES
                        (:ticket_id, 'CUST001', 'Test User', 'test@example.com',
                         :category, :priority, :status, 'Test subject', 'Test description',
                         :created_at, :created_at, :resolved_at, :created_at,
                         :resolution_time_hours, :csat_score)
                """),
                {
                    "ticket_id":             row["ticket_id"],
                    "category":              row["category"],
                    "priority":              row["priority"],
                    "status":                row["status"],
                    "created_at":            str(row["created_at"]),
                    "resolved_at":           str(row["created_at"])
                                             if row["status"] in ("resolved", "closed")
                                             else None,
                    "resolution_time_hours": row["resolution_time_hours"],
                    "csat_score":            row["csat_score"],
                },
            )
    yield sqlite_engine


# ---------------------------------------------------------------------------
# Gemini mock helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_gemini_embed():
    """Patch embed_texts to use the deterministic fallback."""
    with patch("src.rag.embed_texts", side_effect=lambda texts: [_det_emb(t) for t in texts]):
        yield


@pytest.fixture()
def mock_gemini_generate():
    """Patch _gemini_generate to return a canned answer."""
    with patch(
        "src.rag._gemini_generate",
        return_value="Mocked LLM answer based on context [1].",
    ):
        yield


@pytest.fixture()
def no_api_key(monkeypatch):
    """Ensure GEMINI_API_KEY is empty so tests run in offline mode."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    # Also patch the settings singleton
    import src.config as cfg
    monkeypatch.setattr(cfg.settings, "GEMINI_API_KEY", "")
    yield
