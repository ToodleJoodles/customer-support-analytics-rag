"""
src/assistant.py – Unified query router.

Routes incoming natural-language queries to:
  - Analytics engine (if the query asks about metrics / trends / numbers)
  - RAG pipeline   (if the query asks about policies / FAQs)
  - Hybrid mode    (both, then synthesise)
"""

from __future__ import annotations

import logging
import re
from typing import Any

from src.analytics import build_summary_report
from src.rag import rag_query

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

_ANALYTICS_PATTERNS = re.compile(
    r"\b(trend|volume|count|how many|ticket|sla|breach|resolution time|"
    r"csat|score|rating|performance|category|monthly|daily|weekly|"
    r"average|percentile|p50|p90|p95|anomal|summary|report|metric)\b",
    re.IGNORECASE,
)

_RAG_PATTERNS = re.compile(
    r"\b(policy|faq|how (do|can|to)|refund|return|shipping|password|"
    r"cancel|payment|billing|account|login|two-?factor|privacy|gdpr|"
    r"what is|explain|help me|guide|procedure|steps|rule)\b",
    re.IGNORECASE,
)


def classify_query(query: str) -> str:
    """
    Classify *query* as 'analytics', 'rag', or 'hybrid'.

    Returns
    -------
    str : one of {'analytics', 'rag', 'hybrid'}
    """
    has_analytics = bool(_ANALYTICS_PATTERNS.search(query))
    has_rag       = bool(_RAG_PATTERNS.search(query))

    if has_analytics and has_rag:
        return "hybrid"
    if has_analytics:
        return "analytics"
    if has_rag:
        return "rag"
    return "rag"  # default to RAG for general questions


# ---------------------------------------------------------------------------
# Analytics answer formatter
# ---------------------------------------------------------------------------

def _format_analytics_answer(query: str) -> dict[str, Any]:
    """Run analytics and return a structured summary."""
    try:
        report = build_summary_report()
    except Exception as exc:
        logger.error("Analytics query failed: %s", exc)
        return {
            "mode":   "analytics",
            "answer": f"Analytics query failed: {exc}",
            "data":   {},
            "error":  True,
        }

    # Format a human-readable answer from the summary
    total   = report["total_tickets_90d"]
    csat    = report["overall_avg_csat"]
    breach  = report["overall_sla_breach_pct"]

    lines = [
        f"**Analytics Summary (last 90 days)**",
        f"- Total tickets: {total:,}",
        f"- Overall CSAT:  {csat:.2f}/5.00" if csat else "- Overall CSAT:  N/A",
        f"- SLA breach rate: {breach:.1f}%" if breach else "- SLA breach rate: N/A",
    ]

    cat_perf = report.get("category_performance")
    if cat_perf is not None and not cat_perf.empty:
        top_cat = cat_perf.iloc[0]
        lines.append(
            f"- Busiest category: {top_cat['category']} "
            f"({int(top_cat['total_tickets'])} tickets)"
        )

    return {
        "mode":   "analytics",
        "answer": "\n".join(lines),
        "data":   {
            k: v.to_dict(orient="records") if hasattr(v, "to_dict") else v
            for k, v in report.items()
            if k not in ("trends", "sla_stats", "csat", "category_performance")
        },
        "error":  False,
    }


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def ask(
    query: str,
    *,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
    force_mode: str | None = None,
) -> dict[str, Any]:
    """
    Main entry point for the assistant.

    Parameters
    ----------
    query : str
        The user's natural-language question.
    top_k : int | None
        Override the default number of RAG chunks to retrieve.
    similarity_threshold : float | None
        Override the minimum cosine similarity for RAG retrieval.
    force_mode : str | None
        One of 'analytics', 'rag', 'hybrid' – skip classification.

    Returns
    -------
    dict with at minimum keys: query, mode, answer
    """
    mode = force_mode or classify_query(query)
    logger.info("Query mode=%s | query=%r", mode, query[:80])

    if mode == "analytics":
        result = _format_analytics_answer(query)
        result["query"] = query
        return result

    if mode == "rag":
        rag_result = rag_query(
            query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        return {"mode": "rag", **rag_result}

    # hybrid: run both and combine
    analytics_result = _format_analytics_answer(query)
    rag_result       = rag_query(
        query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )

    combined_answer = (
        "**From Analytics:**\n"
        + analytics_result["answer"]
        + "\n\n**From Knowledge Base:**\n"
        + rag_result.get("answer", "")
    )

    return {
        "mode":           "hybrid",
        "query":          query,
        "answer":         combined_answer,
        "citations":      rag_result.get("citations", []),
        "chunks_used":    rag_result.get("chunks_used", 0),
        "low_confidence": rag_result.get("low_confidence", False),
        "analytics_data": analytics_result.get("data", {}),
        "error":          analytics_result.get("error", False),
    }
