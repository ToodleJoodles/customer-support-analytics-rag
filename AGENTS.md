# Project Guidelines: Customer Support Analytics & Query Assistant

## Stack & Architecture
- Language: Python 3.11+
- Database: PostgreSQL 16 with pgvector extension (via Docker Compose)
- Analytics & Data Processing: SQL (CTEs, window functions, aggregations) + Pandas
- RAG Pipeline: Document chunking, dense vector embeddings, pgvector similarity search (cosine / HNSW or IVFFlat), grounded response generation with source citations

## Modular Structure
- docker-compose.yml: PostgreSQL + pgvector service with healthcheck and persistent volume
- sql/schema.sql & sql/analytics_queries.sql: Normalized support ticket schema, pgvector table, and analytical SQL queries (ticket trends, resolution time/SLA, CSAT, category performance)
- src/db.py: Connection pool / SQLAlchemy engine & schema initialization
- src/ingest.py: Generates realistic synthetic customer support tickets + FAQ/policy documents (and loads CSV/Markdown/JSON inputs)
- src/analytics.py: Executes SQL queries + Pandas transformations, anomaly/trend metrics, and summary reports
- src/rag.py: Chunks FAQ & support policy docs, computes embeddings, indexes in pgvector, retrieves top-k chunks, and generates grounded answers with citations
- src/assistant.py: Unified query router handling analytics questions, RAG policy/FAQ questions, or hybrid queries
- src/cli.py: Clean CLI entrypoint for ingesting data, running analytics reports, and asking support queries
- tests/: Unit and integration tests using pytest (mocking external LLM/embedding calls when offline so tests run deterministically)

## Engineering Rules
- Use type hints, docstrings, and structured logging.
- Never hardcode secrets; load configuration via environment variables / Pydantic settings.
- Parameterize all SQL queries to prevent SQL injection.
- Ensure all pytest suites pass with 100% pass rate.
