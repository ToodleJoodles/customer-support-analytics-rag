"""
src/rag.py – RAG pipeline:
  - Chunk documents with configurable size + overlap
  - Embed via Gemini API (with deterministic offline fallback)
  - Index chunks into pgvector
  - Retrieve top-k chunks by cosine similarity
  - Generate grounded answers with source citations
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

import numpy as np
from sqlalchemy import text

from src.config import settings
from src.db import get_engine

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768  # text-embedding-004 output dimension


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text_content: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """
    Split *text_content* into overlapping character-level chunks.

    Parameters
    ----------
    text_content : str
        The raw text to split.
    chunk_size : int
        Maximum characters per chunk (default: settings.CHUNK_SIZE).
    overlap : int
        Number of characters to overlap between adjacent chunks
        (default: settings.CHUNK_OVERLAP).

    Returns
    -------
    list[str]
        Non-empty chunks.
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap    = overlap    or settings.CHUNK_OVERLAP

    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    text_content = text_content.strip()
    if not text_content:
        return []

    chunks: list[str] = []
    start = 0
    step  = chunk_size - overlap

    while start < len(text_content):
        end   = min(start + chunk_size, len(text_content))
        chunk = text_content[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text_content):
            break
        start += step

    return chunks


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def _deterministic_embedding(text_content: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """
    Deterministic pseudo-embedding for offline / test use.
    Hashes the text to a fixed-seed random unit vector.
    This is NOT for production – only for offline testing.
    """
    digest = hashlib.sha256(text_content.encode()).hexdigest()
    seed   = int(digest[:8], 16)
    rng    = np.random.default_rng(seed)
    vec    = rng.standard_normal(dim)
    norm   = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts.

    Uses the Gemini API when GEMINI_API_KEY is set, otherwise falls back to
    the deterministic offline embedding.

    Returns
    -------
    list of float vectors, one per input text.
    """
    if not texts:
        return []

    api_key = settings.GEMINI_API_KEY
    if api_key and api_key != "your_gemini_api_key_here":
        try:
            return _gemini_embed(texts, api_key)
        except Exception as exc:
            logger.warning("Gemini embedding failed (%s); using offline fallback.", exc)

    return [_deterministic_embedding(t) for t in texts]


def _gemini_embed(texts: list[str], api_key: str) -> list[list[float]]:
    """Call the Gemini text-embedding-004 API."""
    from google import genai  # type: ignore
    from google.genai import types as genai_types  # type: ignore

    client = genai.Client(api_key=api_key)
    result = client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=texts,
        config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return [list(e.values) for e in result.embeddings]


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def index_document(
    source: str,
    content: str,
    doc_type: str = "policy",
    title: str | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> int:
    """
    Chunk *content*, embed each chunk, and upsert into policy_chunks.

    Returns
    -------
    int
        Number of chunks inserted.
    """
    chunks = chunk_text(content, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        logger.warning("No chunks produced for source=%s", source)
        return 0

    embeddings = embed_texts(chunks)
    engine     = get_engine()

    inserted = 0
    with engine.begin() as conn:
        # Remove old chunks for this source to allow re-indexing
        conn.execute(
            text("DELETE FROM policy_chunks WHERE source = :source"),
            {"source": source},
        )
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            conn.execute(
                text("""
                    INSERT INTO policy_chunks
                        (source, doc_type, title, chunk_index, content,
                         token_count, embedding)
                    VALUES
                        (:source, :doc_type, :title, :chunk_index, :content,
                         :token_count, :embedding)
                """),
                {
                    "source":      source,
                    "doc_type":    doc_type,
                    "title":       title,
                    "chunk_index": idx,
                    "content":     chunk,
                    "token_count": len(chunk.split()),
                    "embedding":   str(emb),  # pgvector accepts '[0.1,0.2,...]' text
                },
            )
            inserted += 1

    logger.info("Indexed %d chunks for source=%s", inserted, source)
    return inserted


def index_all_docs(docs: list[dict[str, str]], **kwargs: Any) -> int:
    """Index a list of document dicts (keys: source, content, doc_type, title)."""
    total = 0
    for doc in docs:
        total += index_document(
            source   = doc["source"],
            content  = doc["content"],
            doc_type = doc.get("doc_type", "policy"),
            title    = doc.get("title"),
            **kwargs,
        )
    return total


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_chunks(
    query: str,
    top_k: int | None = None,
    doc_type: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-k most relevant chunks for *query* using cosine similarity.

    Parameters
    ----------
    query : str
        The user's question.
    top_k : int
        Maximum number of chunks to return.
    doc_type : str | None
        If provided, filter to this doc_type only.

    Returns
    -------
    list of dicts with keys: id, source, doc_type, title, chunk_index,
    content, similarity
    """
    top_k    = top_k or settings.TOP_K
    q_emb    = embed_texts([query])[0]
    q_emb_str = str(q_emb)

    engine = get_engine()

    filter_clause = "AND doc_type = :doc_type" if doc_type else ""
    sql = f"""
        SELECT
            id,
            source,
            doc_type,
            title,
            chunk_index,
            content,
            1 - (embedding <=> :embedding::vector) AS similarity
        FROM policy_chunks
        WHERE embedding IS NOT NULL
        {filter_clause}
        ORDER BY embedding <=> :embedding::vector
        LIMIT :top_k
    """
    params: dict[str, Any] = {"embedding": q_emb_str, "top_k": top_k}
    if doc_type:
        params["doc_type"] = doc_type

    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).fetchall()
        keys = ["id", "source", "doc_type", "title", "chunk_index", "content", "similarity"]
        return [dict(zip(keys, row)) for row in rows]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _build_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a context block for the LLM."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("title") or chunk.get("source", "Unknown")
        parts.append(f"[{i}] Source: {source}\n{chunk['content']}")
    return "\n\n---\n\n".join(parts)


def _gemini_generate(prompt: str, api_key: str) -> str:
    """Call Gemini to generate a grounded answer."""
    from google import genai  # type: ignore

    client   = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model    = settings.LLM_MODEL,
        contents = prompt,
    )
    return response.text.strip()


def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    similarity_threshold: float | None = None,
) -> dict[str, Any]:
    """
    Generate a grounded answer from retrieved chunks.

    If no chunk meets *similarity_threshold*, returns a canned
    "I don't know" response rather than hallucinating.

    Returns
    -------
    dict with keys: answer, citations, chunks_used, low_confidence
    """
    threshold = similarity_threshold if similarity_threshold is not None \
                else settings.SIMILARITY_THRESHOLD

    # Filter to chunks above the similarity threshold
    good_chunks = [c for c in chunks if float(c.get("similarity", 0)) >= threshold]

    if not good_chunks:
        return {
            "answer":       (
                "I'm sorry, I don't have enough information in the knowledge base "
                "to answer that question accurately. Please contact support directly."
            ),
            "citations":    [],
            "chunks_used":  0,
            "low_confidence": True,
        }

    context = _build_context(good_chunks)
    prompt  = (
        "You are a customer support assistant. Answer the following question using "
        "ONLY the provided context. If the context does not contain enough information, "
        "say so. Cite the source numbers (e.g. [1], [2]) where relevant.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    api_key = settings.GEMINI_API_KEY
    if api_key and api_key != "your_gemini_api_key_here":
        try:
            answer_text = _gemini_generate(prompt, api_key)
        except Exception as exc:
            logger.warning("Gemini generation failed (%s); using context summary.", exc)
            answer_text = _offline_answer(query, good_chunks)
    else:
        answer_text = _offline_answer(query, good_chunks)

    citations = [
        {
            "index":    i + 1,
            "source":   c["source"],
            "title":    c.get("title"),
            "similarity": round(float(c["similarity"]), 4),
        }
        for i, c in enumerate(good_chunks)
    ]

    return {
        "answer":         answer_text,
        "citations":      citations,
        "chunks_used":    len(good_chunks),
        "low_confidence": False,
    }


def _offline_answer(query: str, chunks: list[dict[str, Any]]) -> str:
    """Simple offline answer: return the most relevant chunk content."""
    best = max(chunks, key=lambda c: float(c.get("similarity", 0)))
    source = best.get("title") or best.get("source", "knowledge base")
    return (
        f"Based on the {source}: {best['content'][:600]}"
        + ("\n\n[This answer was generated without the LLM API – offline mode.]")
    )


# ---------------------------------------------------------------------------
# Convenience: query the RAG pipeline end-to-end
# ---------------------------------------------------------------------------

def rag_query(
    query: str,
    top_k: int | None = None,
    doc_type: str | None = None,
    similarity_threshold: float | None = None,
) -> dict[str, Any]:
    """
    Full RAG pipeline: embed query → retrieve → generate → return result.

    Returns
    -------
    dict with keys: query, answer, citations, chunks_used, low_confidence
    """
    chunks = retrieve_chunks(query, top_k=top_k, doc_type=doc_type)
    result = generate_answer(query, chunks, similarity_threshold=similarity_threshold)
    result["query"] = query
    return result
