"""
src/cli.py – CLI entry-point for the Customer Support Analytics & Query Assistant.

Usage examples:
    python -m src.cli ingest --tickets 500 --docs
    python -m src.cli ingest --file data/tickets.csv
    python -m src.cli analytics --report full
    python -m src.cli ask "What is the refund policy?"
    python -m src.cli ask "How many tickets breached SLA last month?"
    python -m src.cli index-docs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_ingest(args: argparse.Namespace) -> None:
    """Ingest synthetic data or an external file."""
    from src.db import init_schema
    from src.ingest import ingest_all, load_csv_file, load_json_file, load_markdown_file

    logger.info("Initialising DB schema …")
    init_schema()

    if args.file:
        path = Path(args.file)
        if not path.exists():
            logger.error("File not found: %s", path)
            sys.exit(1)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            n = load_csv_file(path)
        elif suffix == ".json":
            n = load_json_file(path)
        elif suffix in (".md", ".markdown"):
            n = load_markdown_file(path)
        else:
            logger.error("Unsupported file type: %s", suffix)
            sys.exit(1)
        print(f"Loaded {n} records from {path}")
        return

    result = ingest_all(n_tickets=args.tickets, include_docs=args.docs)
    print(json.dumps(result, indent=2))


def cmd_index_docs(args: argparse.Namespace) -> None:
    """Chunk + embed all FAQ/policy docs and load into pgvector."""
    from src.ingest import FAQ_DOCS
    from src.rag import index_all_docs

    logger.info("Indexing %d documents …", len(FAQ_DOCS))
    total = index_all_docs(FAQ_DOCS)
    print(f"Indexed {total} chunks into pgvector.")


def cmd_analytics(args: argparse.Namespace) -> None:
    """Run analytics reports and print results."""
    from src.analytics import (
        build_summary_report,
        get_category_performance,
        get_csat_breakdown,
        get_resolution_sla_stats,
        get_ticket_trends,
    )

    report_type = args.report

    if report_type in ("trends", "full"):
        print("\n── Ticket Volume Trends (90 days) ──")
        df = get_ticket_trends()
        if df.empty:
            print("  No data.")
        else:
            print(df.tail(14).to_string(index=False))

    if report_type in ("sla", "full"):
        print("\n── Resolution Time & SLA Breach Rates ──")
        df = get_resolution_sla_stats()
        if df.empty:
            print("  No data.")
        else:
            print(df.to_string(index=False))

    if report_type in ("csat", "full"):
        print("\n── CSAT Breakdown ──")
        csat = get_csat_breakdown()
        for key, df in csat.items():
            print(f"\n  {key}:")
            if df.empty:
                print("    No data.")
            else:
                print(df.to_string(index=False))

    if report_type in ("category", "full"):
        print("\n── Category Performance ──")
        df = get_category_performance()
        if df.empty:
            print("  No data.")
        else:
            print(df.to_string(index=False))

    if report_type == "summary":
        report = build_summary_report()
        print(f"\nTotal tickets (90d): {report['total_tickets_90d']:,}")
        print(f"Overall CSAT:        {report['overall_avg_csat']}")
        print(f"SLA breach rate:     {report['overall_sla_breach_pct']}%")


def cmd_ask(args: argparse.Namespace) -> None:
    """Ask a question via the assistant."""
    from src.assistant import ask

    query = " ".join(args.query)
    result = ask(
        query,
        top_k=args.top_k,
        force_mode=args.mode or None,
    )

    print(f"\nMode: {result.get('mode', 'unknown')}")
    print(f"\n{result.get('answer', '')}")

    citations = result.get("citations", [])
    if citations:
        print("\nSources:")
        for c in citations:
            sim = c.get("similarity", "")
            title = c.get("title") or c.get("source", "")
            print(f"  [{c['index']}] {title}  (similarity={sim:.4f})")

    if result.get("low_confidence"):
        print("\n⚠️  Low confidence – insufficient knowledge-base coverage.")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="support-assistant",
        description="Customer Support Analytics & Query Assistant",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Ingest data into the database")
    p_ingest.add_argument("--tickets", type=int, default=500,
                          help="Number of synthetic tickets to generate (default: 500)")
    p_ingest.add_argument("--docs", action="store_true", default=True,
                          help="Include FAQ/policy documents")
    p_ingest.add_argument("--no-docs", dest="docs", action="store_false")
    p_ingest.add_argument("--file", type=str, default=None,
                          help="Path to a CSV / JSON / Markdown file to load")

    # index-docs
    sub.add_parser("index-docs", help="Chunk, embed, and index policy/FAQ documents")

    # analytics
    p_analytics = sub.add_parser("analytics", help="Run analytics reports")
    p_analytics.add_argument(
        "--report",
        choices=["full", "summary", "trends", "sla", "csat", "category"],
        default="summary",
    )

    # ask
    p_ask = sub.add_parser("ask", help="Ask a natural-language question")
    p_ask.add_argument("query", nargs="+", help="The question to ask")
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument(
        "--mode",
        choices=["analytics", "rag", "hybrid"],
        default=None,
        help="Force a routing mode (default: auto-detect)",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    command_map = {
        "ingest":     cmd_ingest,
        "index-docs": cmd_index_docs,
        "analytics":  cmd_analytics,
        "ask":        cmd_ask,
    }
    handler = command_map.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)
    handler(args)


if __name__ == "__main__":
    main()
