"""
tests/test_analytics.py – Unit tests for src/analytics.py using Pandas.

These tests run entirely in-process against sample DataFrames or a SQLite
in-memory database (via conftest fixtures). No live PostgreSQL required.
"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.analytics import (
    _priority_agg,
    detect_volume_anomalies,
    get_csat_breakdown,
    get_resolution_sla_stats,
    get_ticket_trends,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_trends_df(n_days: int = 14) -> pd.DataFrame:
    dates = pd.date_range("2026-10-01", periods=n_days, freq="D", tz="UTC")
    return pd.DataFrame({
        "ticket_date":    dates,
        "ticket_count":   [10, 12, 8, 15, 20, 11, 9, 14, 13, 10, 16, 18, 7, 11],
        "resolved_count": [8,  10, 6, 12, 18, 9,  7, 11, 10, 8,  13, 15, 5,  9],
    })


# ---------------------------------------------------------------------------
# detect_volume_anomalies
# ---------------------------------------------------------------------------

class TestDetectVolumeAnomalies:
    def test_returns_dataframe_unchanged_if_empty(self):
        df = pd.DataFrame()
        result = detect_volume_anomalies(df)
        assert result.empty

    def test_adds_expected_columns(self):
        df = _make_trends_df()
        result = detect_volume_anomalies(df)
        for col in ("roll_mean", "roll_std", "z_score", "is_anomaly"):
            assert col in result.columns

    def test_no_anomalies_in_flat_series(self):
        df = pd.DataFrame({
            "ticket_date":  pd.date_range("2026-10-01", periods=10, freq="D"),
            "ticket_count": [10] * 10,
        })
        result = detect_volume_anomalies(df, z_threshold=2.0)
        # Perfectly flat → std ≈ 0, z_score should be 0
        assert not result["is_anomaly"].any()

    def test_spike_detected_as_anomaly(self):
        counts = [10, 10, 10, 10, 10, 10, 100]  # spike on last day
        df = pd.DataFrame({
            "ticket_date":  pd.date_range("2026-10-01", periods=7, freq="D"),
            "ticket_count": counts,
        })
        result = detect_volume_anomalies(df, z_threshold=2.0)
        assert result["is_anomaly"].iloc[-1]

    def test_missing_ticket_count_column(self):
        df = pd.DataFrame({"other_col": [1, 2, 3]})
        result = detect_volume_anomalies(df)
        # Should return unchanged if column is missing
        assert "is_anomaly" not in result.columns


# ---------------------------------------------------------------------------
# _priority_agg
# ---------------------------------------------------------------------------

class TestPriorityAgg:
    def _make_group(self, resolution_times, sla_breached, response_breached):
        return pd.DataFrame({
            "resolution_time_hours": resolution_times,
            "sla_breached":          sla_breached,
            "response_sla_breached": response_breached,
        })

    def test_basic_aggregation(self):
        g = self._make_group([10.0, 20.0, 30.0], [0, 1, 0], [1, 0, 0])
        result = _priority_agg(g)
        assert result["total_resolved"] == 3
        assert result["avg_resolution_hours"] == 20.0
        assert result["p50_hours"] == 20.0
        assert result["sla_breaches"] == 1
        assert result["breach_rate_pct"] == pytest.approx(33.33, abs=0.1)
        assert result["response_breaches"] == 1

    def test_all_breached(self):
        g = self._make_group([5.0, 5.0], [1, 1], [1, 1])
        result = _priority_agg(g)
        assert result["breach_rate_pct"] == 100.0

    def test_no_breaches(self):
        g = self._make_group([1.0, 2.0, 3.0], [0, 0, 0], [0, 0, 0])
        result = _priority_agg(g)
        assert result["breach_rate_pct"] == 0.0
        assert result["sla_breaches"] == 0

    def test_percentiles_correct(self):
        g = self._make_group(list(range(1, 101)), [0] * 100, [0] * 100)
        result = _priority_agg(g)
        assert result["p50_hours"] == pytest.approx(50.5, abs=0.1)
        assert result["p90_hours"] == pytest.approx(90.1, abs=0.5)
        assert result["p95_hours"] == pytest.approx(95.05, abs=0.5)


# ---------------------------------------------------------------------------
# Integration-style tests (patch _query_df to avoid real DB)
# ---------------------------------------------------------------------------

class TestGetTicketTrendsOffline:
    def test_returns_empty_df_when_no_rows(self):
        empty_df = pd.DataFrame(columns=["ticket_date", "ticket_count", "resolved_count"])
        with patch("src.analytics._query_df", return_value=empty_df):
            result = get_ticket_trends()
        assert result.empty

    def test_adds_rolling_avg_and_resolution_rate(self):
        raw = pd.DataFrame({
            "ticket_date":    pd.date_range("2026-10-01", periods=10, freq="D"),
            "ticket_count":   [10] * 10,
            "resolved_count": [8] * 10,
        })
        with patch("src.analytics._query_df", return_value=raw):
            result = get_ticket_trends()
        assert "rolling_7d_avg" in result.columns
        assert "resolution_rate_pct" in result.columns
        # resolution rate = 8/10 * 100 = 80
        assert (result["resolution_rate_pct"] == 80.0).all()

    def test_rolling_avg_window_of_7(self):
        counts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        raw = pd.DataFrame({
            "ticket_date":    pd.date_range("2026-10-01", periods=10, freq="D"),
            "ticket_count":   counts,
            "resolved_count": [0] * 10,
        })
        with patch("src.analytics._query_df", return_value=raw):
            result = get_ticket_trends()
        # Day 7 (index 6) rolling avg of [1..7] = 4.0
        assert result["rolling_7d_avg"].iloc[6] == pytest.approx(4.0, abs=0.01)
        # Day 10 (index 9) rolling avg of [4..10] = 7.0
        assert result["rolling_7d_avg"].iloc[9] == pytest.approx(7.0, abs=0.01)


class TestGetCsatBreakdownOffline:
    def test_returns_empty_dicts_when_no_data(self):
        with patch("src.analytics._query_df", return_value=pd.DataFrame(
            columns=["category", "csat_score", "created_at"]
        )):
            result = get_csat_breakdown()
        assert result["distribution"].empty
        assert result["by_category"].empty
        assert result["monthly_trend"].empty

    def test_distribution_sums_to_100_pct(self):
        raw = pd.DataFrame({
            "category":   ["billing"] * 5 + ["technical"] * 5,
            "csat_score": [5, 5, 4, 4, 3, 3, 2, 1, 5, 4],
            "created_at": pd.date_range("2026-10-01", periods=10, freq="D", tz="UTC"),
        })
        with patch("src.analytics._query_df", return_value=raw):
            result = get_csat_breakdown()
        total_pct = result["distribution"]["pct"].sum()
        assert total_pct == pytest.approx(100.0, abs=0.01)

    def test_by_category_satisfaction_rate(self):
        raw = pd.DataFrame({
            "category":   ["billing", "billing", "billing", "billing"],
            "csat_score": [5, 4, 3, 2],
            "created_at": pd.date_range("2026-10-01", periods=4, freq="D", tz="UTC"),
        })
        with patch("src.analytics._query_df", return_value=raw):
            result = get_csat_breakdown()
        by_cat = result["by_category"]
        billing_row = by_cat[by_cat["category"] == "billing"].iloc[0]
        # Scores >= 4: [5, 4] → 2 out of 4 = 50%
        assert billing_row["satisfaction_rate_pct"] == pytest.approx(50.0, abs=0.01)

    def test_monthly_trend_lag(self):
        dates = (
            pd.date_range("2026-09-01", periods=5, freq="D", tz="UTC").tolist()
            + pd.date_range("2026-10-01", periods=5, freq="D", tz="UTC").tolist()
        )
        raw = pd.DataFrame({
            "category":   ["billing"] * 10,
            "csat_score": [4, 4, 4, 4, 4, 5, 5, 5, 5, 5],
            "created_at": dates,
        })
        with patch("src.analytics._query_df", return_value=raw):
            result = get_csat_breakdown()
        monthly = result["monthly_trend"].reset_index(drop=True)
        assert len(monthly) == 2
        # October's prev_month_csat should be September's avg (4.0)
        assert monthly["prev_month_csat"].iloc[1] == pytest.approx(4.0, abs=0.01)


class TestGetResolutionSlaStats:
    def test_returns_empty_when_no_data(self):
        with patch("src.analytics._query_df", return_value=pd.DataFrame(
            columns=["priority", "resolution_time_hours", "sla_hours",
                     "sla_breached", "response_sla_breached"]
        )):
            result = get_resolution_sla_stats()
        assert result.empty

    def test_priority_order(self):
        raw = pd.DataFrame({
            "priority":              ["low", "critical", "medium", "high"] * 3,
            "resolution_time_hours": [100.0, 5.0, 50.0, 10.0] * 3,
            "sla_hours":             [168.0, 8.0, 72.0, 24.0] * 3,
            "sla_breached":          [0, 0, 0, 0] * 3,
            "response_sla_breached": [0, 0, 0, 0] * 3,
        })
        with patch("src.analytics._query_df", return_value=raw):
            result = get_resolution_sla_stats()
        assert list(result["priority"]) == ["critical", "high", "medium", "low"]
