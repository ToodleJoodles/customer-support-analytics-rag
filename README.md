# Customer Support Analytics & Query Assistant

A production-ready Python application combining **SQL analytics**, **Pandas data processing**, and a **Retrieval-Augmented Generation (RAG)** pipeline to analyse customer support tickets and answer policy/FAQ queries — all backed by **PostgreSQL 16 + pgvector**.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Data Ingestion"]
        A[Synthetic Ticket Generator] -->|500 tickets| DB[(PostgreSQL 16\n+ pgvector)]
        B[FAQ & Policy Docs] -->|5 documents| DB
        C[CSV / JSON / MD Files] -->|load_*_file| DB
    end

    subgraph Analytics["Analytics Engine"]
        DB -->|SQL CTEs\nWindow Functions| AN[analytics.py]
        AN -->|Pandas\nTransformations| RP[Reports\nTrends · SLA · CSAT · Category]
    end

    subgraph RAG["RAG Pipeline"]
        B -->|chunk_text| CH[Overlapping\nChunks]
        CH -->|embed_texts\nGemini / offline fallback| VEC[768-dim Vectors]
        VEC -->|HNSW Index\nvector_cosine_ops| DB
        DB -->|retrieve_chunks\ncosine similarity| RET[Top-K Chunks]
        RET -->|generate_answer\ncitations| ANS[Grounded Answer\n+ Source Citations]
    end

    subgraph Router["Query Router"]
        Q[User Query] --> CL[classify_query\nregex pattern matching]
        CL -->|analytics| AN
        CL -->|rag| RET
        CL -->|hybrid| AN & RET
    end

    subgraph CLI["CLI"]
        CMD[python -m src.cli] --> ING[ingest]
        CMD --> IDX[index-docs]
        CMD --> ARPT[analytics]
        CMD --> ASK[ask]
    end
```

---

## Project Structure

```
customer-support-analytics-rag/
├── docker-compose.yml          # PostgreSQL 16 + pgvector service
├── sql/
│   ├── schema.sql              # DDL: tickets, policy_chunks, SLA targets, HNSW index
│   └── analytics_queries.sql   # Standalone analytical SQL (CTEs, window functions)
├── src/
│   ├── config.py               # Pydantic settings (env vars / .env)
│   ├── db.py                   # SQLAlchemy engine, session, schema init
│   ├── ingest.py               # Synthetic data generator + CSV/JSON/MD loaders
│   ├── analytics.py            # SQL + Pandas metrics, percentiles, anomaly detection
│   ├── rag.py                  # Chunking, embeddings, pgvector retrieval, generation
│   ├── assistant.py            # Query router (analytics / rag / hybrid)
│   └── cli.py                  # CLI entry-point
├── tests/
│   ├── conftest.py             # Shared fixtures (SQLite in-memory, Gemini mocks)
│   ├── test_chunking.py        # 11 chunking unit tests
│   ├── test_embeddings.py      # 11 embedding unit tests
│   ├── test_analytics.py       # 18 analytics unit tests
│   ├── test_rag.py             # 24 RAG unit tests
│   ├── test_ingest.py          # 14 ingest unit tests
│   └── test_assistant.py       # 17 assistant/router unit tests
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Docker & Docker Compose (for the database)
- _(Optional)_ A Gemini API key for live embeddings and generation

### 2. Clone & Configure

```bash
git clone <repo-url>
cd customer-support-analytics-rag

# Create your .env from the example
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (optional – offline fallback works without it)
```

### 3. Create the Virtual Environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Start PostgreSQL + pgvector

```bash
docker compose up -d
# Wait for the healthcheck to pass (~30 s)
docker compose ps
```

### 5. Ingest Data

```bash
# Generate 500 synthetic tickets + 5 FAQ/policy documents
python -m src.cli ingest --tickets 500 --docs

# Chunk, embed, and index the policy documents into pgvector
python -m src.cli index-docs
```

### 6. Run Analytics Reports

```bash
python -m src.cli analytics --report full      # all reports
python -m src.cli analytics --report summary   # headline numbers
python -m src.cli analytics --report trends    # 90-day daily trends
python -m src.cli analytics --report sla       # resolution time & SLA breach rates
python -m src.cli analytics --report csat      # CSAT breakdown
python -m src.cli analytics --report category  # per-category performance
```

### 7. Ask Questions

```bash
# Policy / FAQ questions (RAG mode)
python -m src.cli ask "What is the refund policy?"
python -m src.cli ask "How do I reset my password?"
python -m src.cli ask "How do I return a damaged item?"

# Analytics questions
python -m src.cli ask "Show SLA breach rate by priority"
python -m src.cli ask "Show ticket volume trends"

# Force a mode
python -m src.cli ask "ticket volume" --mode analytics
python -m src.cli ask "shipping rules" --mode rag
```

### 8. Load External Files

```bash
# CSV file with ticket columns
python -m src.cli ingest --file data/tickets.csv

# JSON file (list of ticket or document dicts)
python -m src.cli ingest --file data/extra_policy.json

# Markdown policy document
python -m src.cli ingest --file docs/warranty_policy.md
```

---

## Running Tests

All tests run **entirely offline** – no database or API key required.

```bash
pytest tests/ -v
```

Expected output:

```
============================= test session info ===============================
platform ... Python 3.11.x ...
collected 95 items

tests/test_analytics.py    .................. [ 18%]
tests/test_assistant.py    ................. [ 34%]
tests/test_chunking.py     ........... [ 48%]
tests/test_embeddings.py   ........... [ 60%]
tests/test_ingest.py       .............. [ 78%]
tests/test_rag.py          ........................ [100%]

======================== 95 passed in X.XXs ==============================
```

Run with coverage:

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Configuration Reference

All settings are loaded from environment variables or the `.env` file via Pydantic Settings.

| Variable             | Default                                      | Description                              |
|----------------------|----------------------------------------------|------------------------------------------|
| `POSTGRES_HOST`      | `localhost`                                  | Database host                            |
| `POSTGRES_PORT`      | `5432`                                       | Database port                            |
| `POSTGRES_DB`        | `support_analytics`                          | Database name                            |
| `POSTGRES_USER`      | `support_admin`                              | Database user                            |
| `POSTGRES_PASSWORD`  | `change_me_local_dev`                        | Database password (**change in prod!**)  |
| `DATABASE_URL`       | `postgresql://...`                           | Full SQLAlchemy connection URL           |
| `GEMINI_API_KEY`     | _(empty)_                                    | Gemini API key; offline fallback if empty|
| `EMBEDDING_MODEL`    | `text-embedding-004`                         | Gemini embedding model                   |
| `LLM_MODEL`          | `gemini-2.5-flash`                           | Gemini generation model                  |
| `CHUNK_SIZE`         | `500`                                        | Characters per chunk                     |
| `CHUNK_OVERLAP`      | `100`                                        | Overlap characters between chunks        |
| `TOP_K`              | `5`                                          | Number of RAG chunks to retrieve         |
| `SIMILARITY_THRESHOLD` | `0.3`                                      | Minimum cosine similarity to use a chunk |

> [!IMPORTANT]
> Never commit your `.env` file. It is listed in `.gitignore`. Use `.env.example` as the template.

---

## Analytics SQL

The `sql/analytics_queries.sql` file contains standalone, copy-pasteable queries for:

1. **Ticket Volume Trends** – Daily counts + 7-day rolling average + resolution rate
2. **Resolution Time & SLA Breach Rates** – p50/p90/p95 by priority, breach counts and rates
3. **CSAT Breakdown** – Score distribution, per-category, monthly trend with lag
4. **Category Performance** – Volume, resolution speed, SLA, CSAT, plus CSAT & SLA rank columns

All queries use **CTEs** and **window functions** (no subquery nesting) and are parameterised via SQLAlchemy in `analytics.py`.

---

## RAG Pipeline Details

| Step | Implementation |
|------|---------------|
| **Chunking** | Character-level sliding window with configurable `CHUNK_SIZE` / `CHUNK_OVERLAP` |
| **Embeddings** | Gemini `text-embedding-004` (768-dim) when API key set; deterministic SHA-256 unit-vector fallback offline |
| **Indexing** | `pgvector` HNSW index (`vector_cosine_ops`, m=16, ef_construction=64) |
| **Retrieval** | `embedding <=> query_vector` cosine distance, `LIMIT TOP_K` |
| **Low-similarity guard** | Returns "insufficient information" if no chunk exceeds `SIMILARITY_THRESHOLD` |
| **Generation** | Gemini `gemini-2.5-flash` with context-grounded prompt; offline mode returns best-chunk excerpt |
| **Citations** | Each answer includes `[N]` markers with source, title, and similarity score |

---

## Security & Best Practices

> [!CAUTION]
> Change `POSTGRES_PASSWORD` and all default credentials before any non-local deployment.

- All SQL queries are **parameterised** via SQLAlchemy `text()` with named bind parameters — no string interpolation of user input.
- Secrets are loaded via **Pydantic Settings** from environment variables; never hardcoded.
- The `.env` file is excluded from Git via `.gitignore`.
- The Gemini API key falls back gracefully so the entire test suite runs without any credentials.

---

## License

MIT
