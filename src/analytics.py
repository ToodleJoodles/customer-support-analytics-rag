"""
src/analytics.py – SQL + Pandas analytics: ticket trends, resolution time,
SLA breach rates, CSAT breakdown, and category-level performance.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sqlalchemy import text

from src.db import get_engine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Low-level SQL helpers
# ---------------------------------------------------------------------------

def _query_df(sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Execute a parameterised SQL query and return a DataFrame."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text(sql), params or {})
        rows = result.fetchall()
        columns = list(result.keys())
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# 1. Ticket Volume Trends
# ---------------------------------------------------------------------------

def get_ticket_trends(days: int = 90) -> pd.DataFrame:
    """
    Daily ticket counts with 7-day rolling average and resolution rate.

    Returns
    -------
    DataFrame with columns:
        ticket_date, ticket_count, resolved_count,
        rolling_7d_avg, resolution_rate_pct
    """
    sql = """
        WITH daily_counts AS (
            SELECT
                DATE_TRUNC('day', created_at)::DATE AS ticket_date,
                COUNT(*)                             AS ticket_count,
                COUNT(*) FILTER (WHERE status IN ('resolved','closed')) AS resolved_count
            FROM support_tickets
            WHERE created_at >= NOW() - INTERVAL ':days days'
            GROUP BY ticket_date
        )
        SELECT
            ticket_date,
            ticket_count,
            resolved_count
        FROM daily_counts
        ORDER BY ticket_date
    """
    # Use string substitution only for interval (not user input) – safe here
    sql = sql.replace(":days days", f"{int(days)} days")
    df = _query_df(sql)

    if df.empty:
        return df

    df["ticket_date"] = pd.to_datetime(df["ticket_date"])
    df = df.sort_values("ticket_date").reset_index(drop=True)

    # Compute rolling average in Pandas for correctness with arbitrary windows
    df["rolling_7d_avg"] = (
        df["ticket_count"]
        .rolling(window=7, min_periods=1)
        .mean()
        .round(2)
    )
    df["resolution_rate_pct"] = (
        (df["resolved_count"] / df["ticket_count"].replace(0, pd.NA) * 100)
        .round(2)
    )
    return df


# ---------------------------------------------------------------------------
# 2. Resolution Time & SLA Breach Rates
# ---------------------------------------------------------------------------

def get_resolution_sla_stats() -> pd.DataFrame:
    """
    Per-priority resolution time percentiles and SLA breach rates.

    Returns
    -------
    DataFrame with columns:
        priority, total_resolved, avg_resolution_hours,
        p50_hours, p90_hours, p95_hours,
        sla_breaches, breach_rate_pct,
        response_breaches, response_breach_pct
    """
    sql = """
        SELECT
            t.priority,
            t.resolution_time_hours,
            s.resolution_hours AS sla_hours,
            CASE
                WHEN t.resolution_time_hours > s.resolution_hours THEN 1
                ELSE 0
            END AS sla_breached,
            CASE
                WHEN t.first_response_at IS NOT NULL
                     AND EXTRACT(EPOCH FROM (t.first_response_at - t.created_at)) / 3600.0
                         > s.response_hours
                THEN 1 ELSE 0
            END AS response_sla_breached
        FROM support_tickets t
        JOIN sla_targets s ON s.priority = t.priority
        WHERE t.status IN ('resolved','closed')
          AND t.resolved_at IS NOT NULL
          AND t.resolution_time_hours IS NOT NULL
    """
    df = _query_df(sql)
    if df.empty:
        return df

    result = (
        df.groupby("priority")
        .apply(_priority_agg, include_groups=False)
        .reset_index()
    )
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    result["_order"] = result["priority"].map(priority_order)
    result = result.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return result


def _priority_agg(group: pd.DataFrame) -> pd.Series:
    """Aggregation function for a single priority group."""
    return pd.Series({
        "total_resolved":       len(group),
        "avg_resolution_hours": round(group["resolution_time_hours"].mean(), 2),
        "p50_hours":            round(group["resolution_time_hours"].quantile(0.50), 2),
        "p90_hours":            round(group["resolution_time_hours"].quantile(0.90), 2),
        "p95_hours":            round(group["resolution_time_hours"].quantile(0.95), 2),
        "sla_breaches":         int(group["sla_breached"].sum()),
        "breach_rate_pct":      round(group["sla_breached"].mean() * 100, 2),
        "response_breaches":    int(group["response_sla_breached"].sum()),
        "response_breach_pct":  round(group["response_sla_breached"].mean() * 100, 2),
    })


# ---------------------------------------------------------------------------
# 3. CSAT Breakdown
# ---------------------------------------------------------------------------

def get_csat_breakdown() -> dict[str, pd.DataFrame]:
    """
    CSAT analysis: score distribution, per-category, monthly trend.

    Returns
    -------
    dict with keys: 'distribution', 'by_category', 'monthly_trend'
    """
    rated_sql = """
        SELECT
            category,
            csat_score,
            created_at
        FROM support_tickets
        WHERE csat_score IS NOT NULL
    """
    df = _query_df(rated_sql)
    if df.empty:
        return {
            "distribution":  pd.DataFrame(),
            "by_category":   pd.DataFrame(),
            "monthly_trend": pd.DataFrame(),
        }

    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    df["month"] = df["created_at"].dt.to_period("M").dt.to_timestamp()

    # Score distribution
    dist = (
        df.groupby("csat_score")
        .size()
        .reset_index(name="response_count")
    )
    dist["pct"] = (dist["response_count"] / dist["response_count"].sum() * 100).round(2)

    # By category
    by_cat = (
        df.groupby("category")
        .agg(
            rated_tickets=("csat_score", "count"),
            avg_csat=("csat_score", "mean"),
            satisfied_count=("csat_score", lambda s: (s >= 4).sum()),
        )
        .reset_index()
    )
    by_cat["avg_csat"] = by_cat["avg_csat"].round(3)
    by_cat["satisfaction_rate_pct"] = (
        by_cat["satisfied_count"] / by_cat["rated_tickets"] * 100
    ).round(2)
    by_cat = by_cat.sort_values("avg_csat", ascending=False).reset_index(drop=True)

    # Monthly trend with lag
    monthly = (
        df.groupby("month")
        .agg(
            rated_count=("csat_score", "count"),
            avg_csat=("csat_score", "mean"),
        )
        .reset_index()
        .sort_values("month")
    )
    monthly["avg_csat"] = monthly["avg_csat"].round(3)
    monthly["prev_month_csat"] = monthly["avg_csat"].shift(1)

    return {
        "distribution":  dist,
        "by_category":   by_cat,
        "monthly_trend": monthly,
    }


# ---------------------------------------------------------------------------
# 4. Category-Level Performance
# ---------------------------------------------------------------------------

def get_category_performance() -> pd.DataFrame:
    """
    Per-category: ticket volume, resolution speed, SLA adherence, CSAT.
    Includes CSAT and SLA rank columns.

    Returns
    -------
    DataFrame with columns:
        category, total_tickets, resolved_count, open_count,
        in_progress_count, resolution_rate_pct, avg_resolution_hours,
        p90_resolution_hours, sla_breaches, breach_rate_pct,
        avg_csat, rated_count, csat_rank, sla_rank
    """
    sql = """
        SELECT
            t.category,
            t.status,
            t.resolution_time_hours,
            t.csat_score,
            s.resolution_hours AS sla_hours,
            CASE
                WHEN t.resolution_time_hours > s.resolution_hours
                     AND t.status IN ('resolved','closed') THEN 1
                ELSE 0
            END AS sla_breach
        FROM support_tickets t
        JOIN sla_targets s ON s.priority = t.priority
    """
    df = _query_df(sql)
    if df.empty:
        return df

    resolved_mask = df["status"].isin(["resolved", "closed"])

    agg = df.groupby("category").apply(
        lambda g: pd.Series({
            "total_tickets":         len(g),
            "resolved_count":        resolved_mask[g.index].sum(),
            "open_count":            (g["status"] == "open").sum(),
            "in_progress_count":     (g["status"] == "in_progress").sum(),
            "avg_resolution_hours":  round(
                g.loc[resolved_mask[g.index], "resolution_time_hours"].mean(), 2
            ) if resolved_mask[g.index].any() else None,
            "p90_resolution_hours":  round(
                g.loc[resolved_mask[g.index], "resolution_time_hours"].quantile(0.90), 2
            ) if resolved_mask[g.index].any() else None,
            "sla_breaches":          int(
                g.loc[resolved_mask[g.index], "sla_breach"].sum()
            ),
            "avg_csat":              round(
                g["csat_score"].dropna().mean(), 3
            ) if not g["csat_score"].dropna().empty else None,
            "rated_count":           int(g["csat_score"].notna().sum()),
        }),
        include_groups=False,
    ).reset_index()

    agg["resolution_rate_pct"] = (
        agg["resolved_count"] / agg["total_tickets"] * 100
    ).round(2)
    agg["breach_rate_pct"] = (
        agg["sla_breaches"] / agg["resolved_count"].replace(0, pd.NA) * 100
    ).round(2)
    agg["csat_rank"] = agg["avg_csat"].rank(ascending=False, method="min", na_option="bottom").astype(int)
    agg["sla_rank"]  = agg["breach_rate_pct"].rank(ascending=True, method="min", na_option="bottom").astype(int)

    return agg.sort_values("total_tickets", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Anomaly / trend detection (bonus)
# ---------------------------------------------------------------------------

def detect_volume_anomalies(df: pd.DataFrame, z_threshold: float = 2.0) -> pd.DataFrame:
    """
    Flag days where ticket volume is more than *z_threshold* standard
    deviations above the rolling 7-day mean.
    """
    if df.empty or "ticket_count" not in df.columns:
        return df
    roll = df["ticket_count"].rolling(7, min_periods=1)
    df = df.copy()
    df["roll_mean"] = roll.mean()
    df["roll_std"]  = roll.std().fillna(0)
    df["z_score"]   = (
        (df["ticket_count"] - df["roll_mean"]) / df["roll_std"].replace(0, 1)
    ).round(3)
    df["is_anomaly"] = df["z_score"] > z_threshold
    return df


# ---------------------------------------------------------------------------
# 6. Summary report
# ---------------------------------------------------------------------------

def build_summary_report() -> dict[str, Any]:
    """
    Pull all analytics and return a structured summary dict.
    Suitable for rendering in the CLI or as an API response.
    """
    trends    = get_ticket_trends()
    sla_stats = get_resolution_sla_stats()
    csat      = get_csat_breakdown()
    cat_perf  = get_category_performance()

    total_tickets = int(trends["ticket_count"].sum()) if not trends.empty else 0
    overall_csat  = None
    if not csat["distribution"].empty:
        d = csat["distribution"]
        overall_csat = round(
            (d["csat_score"] * d["response_count"]).sum() / d["response_count"].sum(), 3
        )

    overall_breach = None
    if not sla_stats.empty:
        overall_breach = round(
            sla_stats["breach_rate_pct"].mean(), 2
        )

    return {
        "total_tickets_90d":      total_tickets,
        "overall_avg_csat":       overall_csat,
        "overall_sla_breach_pct": overall_breach,
        "trends":                 trends,
        "sla_stats":              sla_stats,
        "csat":                   csat,
        "category_performance":   cat_perf,
    }
