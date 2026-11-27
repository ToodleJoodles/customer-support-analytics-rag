"""
src/db.py – Database connection pool & schema initialisation.

Provides a SQLAlchemy engine backed by a connection pool and a helper
to run the DDL schema file against the target database.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings

logger = logging.getLogger(__name__)

_engine: Engine | None = None


def get_engine(*, echo: bool = False) -> Engine:
    """Return (and lazily create) the shared SQLAlchemy engine."""
    global _engine
    if _engine is None:
        logger.info("Creating SQLAlchemy engine: %s", settings.database_url_safe)
        _engine = create_engine(
            settings.DATABASE_URL,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            echo=echo,
        )
        # Register pgvector type at the connection level
        try:
            from pgvector.sqlalchemy import Vector  # noqa: F401 – side-effect import

            @event.listens_for(_engine, "connect")
            def _register_vector(dbapi_conn, _conn_record):  # type: ignore[misc]
                from pgvector.psycopg2 import register_vector

                register_vector(dbapi_conn)

        except Exception as exc:  # pragma: no cover
            logger.warning("pgvector SQLAlchemy integration unavailable: %s", exc)

    return _engine


def get_session() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and ensure it is closed afterwards."""
    engine = get_engine()
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_schema(schema_path: Path | None = None) -> None:
    """Execute the DDL schema file against the connected database."""
    if schema_path is None:
        schema_path = Path(__file__).parent.parent / "sql" / "schema.sql"

    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    ddl = schema_path.read_text(encoding="utf-8")
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(ddl))
    logger.info("Schema initialised from %s", schema_path)


def dispose_engine() -> None:
    """Dispose the shared engine (useful in tests)."""
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None
