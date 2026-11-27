-- =============================================================================
-- Analytics Queries – Customer Support Analytics & Query Assistant
-- Uses CTEs, window functions, and aggregations over support_tickets.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- 1. TICKET VOLUME TRENDS
--    Daily / weekly ticket counts with 7-day rolling average.
-- ---------------------------------------------------------------------------
WITH daily_counts AS (
    SELECT
        DATE_TRUNC('day', created_at)::DATE AS ticket_date,
        COUNT(*)                             AS ticket_count,
        COUNT(*) FILTER (WHERE status IN ('resolved', 'closed')) AS resolved_count
    FROM support_tickets
    WHERE created_at >= NOW() - INTERVAL '90 days'
    GROUP BY ticket_date
),
rolling AS (
    SELECT
        ticket_date,
        ticket_count,
        resolved_count,
        ROUND(
            AVG(ticket_count) OVER (
                ORDER BY ticket_date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ), 2
        ) AS rolling_7d_avg
    FROM daily_counts
)
SELECT
    ticket_date,
    ticket_count,
    resolved_count,
    rolling_7d_avg,
    ROUND(
        100.0 * resolved_count / NULLIF(ticket_count, 0), 2
    ) AS resolution_rate_pct
FROM rolling
ORDER BY ticket_date;


-- ---------------------------------------------------------------------------
-- 2. RESOLUTION TIME & SLA BREACH RATES
--    Per-priority breakdown with percentile resolution times.
-- ---------------------------------------------------------------------------
WITH ticket_times AS (
    SELECT
        t.ticket_id,
        t.priority,
        t.category,
        t.created_at,
        t.resolved_at,
        t.resolution_time_hours,
        s.response_hours     AS sla_response_hours,
        s.resolution_hours   AS sla_resolution_hours,
        CASE
            WHEN t.resolution_time_hours > s.resolution_hours THEN TRUE
            ELSE FALSE
        END AS sla_breached,
        CASE
            WHEN t.first_response_at IS NOT NULL
                 AND EXTRACT(EPOCH FROM (t.first_response_at - t.created_at)) / 3600.0
                     > s.response_hours
            THEN TRUE
            ELSE FALSE
        END AS response_sla_breached
    FROM support_tickets t
    JOIN sla_targets s ON s.priority = t.priority
    WHERE t.status IN ('resolved', 'closed')
      AND t.resolved_at IS NOT NULL
),
priority_stats AS (
    SELECT
        priority,
        COUNT(*)                                                    AS total_resolved,
        ROUND(AVG(resolution_time_hours), 2)                        AS avg_resolution_hours,
        ROUND(PERCENTILE_CONT(0.5)
              WITHIN GROUP (ORDER BY resolution_time_hours)::NUMERIC, 2) AS p50_hours,
        ROUND(PERCENTILE_CONT(0.9)
              WITHIN GROUP (ORDER BY resolution_time_hours)::NUMERIC, 2) AS p90_hours,
        ROUND(PERCENTILE_CONT(0.95)
              WITHIN GROUP (ORDER BY resolution_time_hours)::NUMERIC, 2) AS p95_hours,
        SUM(sla_breached::INT)                                      AS sla_breaches,
        ROUND(100.0 * SUM(sla_breached::INT) / NULLIF(COUNT(*), 0), 2) AS breach_rate_pct,
        SUM(response_sla_breached::INT)                             AS response_breaches
    FROM ticket_times
    GROUP BY priority
)
SELECT
    priority,
    total_resolved,
    avg_resolution_hours,
    p50_hours,
    p90_hours,
    p95_hours,
    sla_breaches,
    breach_rate_pct,
    response_breaches,
    ROUND(100.0 * response_breaches / NULLIF(total_resolved, 0), 2) AS response_breach_pct
FROM priority_stats
ORDER BY
    CASE priority
        WHEN 'critical' THEN 1
        WHEN 'high'     THEN 2
        WHEN 'medium'   THEN 3
        WHEN 'low'      THEN 4
    END;


-- ---------------------------------------------------------------------------
-- 3. CSAT BREAKDOWN
--    Overall + per-category + per-agent + monthly trend.
-- ---------------------------------------------------------------------------
-- 3a. Overall CSAT distribution
SELECT
    csat_score,
    COUNT(*)                                             AS response_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)  AS pct
FROM support_tickets
WHERE csat_score IS NOT NULL
GROUP BY csat_score
ORDER BY csat_score;


-- 3b. CSAT by category
SELECT
    category,
    COUNT(*)                           AS rated_tickets,
    ROUND(AVG(csat_score), 3)          AS avg_csat,
    COUNT(*) FILTER (WHERE csat_score >= 4) AS satisfied_count,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE csat_score >= 4)
        / NULLIF(COUNT(*), 0), 2
    )                                  AS satisfaction_rate_pct
FROM support_tickets
WHERE csat_score IS NOT NULL
GROUP BY category
ORDER BY avg_csat DESC;


-- 3c. Monthly CSAT trend
SELECT
    DATE_TRUNC('month', created_at)::DATE AS month,
    COUNT(*) FILTER (WHERE csat_score IS NOT NULL) AS rated_count,
    ROUND(AVG(csat_score) FILTER (WHERE csat_score IS NOT NULL), 3) AS avg_csat,
    LAG(ROUND(AVG(csat_score) FILTER (WHERE csat_score IS NOT NULL), 3))
        OVER (ORDER BY DATE_TRUNC('month', created_at)) AS prev_month_csat
FROM support_tickets
GROUP BY month
ORDER BY month;


-- ---------------------------------------------------------------------------
-- 4. CATEGORY-LEVEL PERFORMANCE
--    Ticket volume, resolution speed, SLA adherence, and CSAT per category.
-- ---------------------------------------------------------------------------
WITH base AS (
    SELECT
        t.category,
        t.priority,
        t.status,
        t.resolution_time_hours,
        t.csat_score,
        s.resolution_hours AS sla_hours,
        CASE
            WHEN t.resolution_time_hours > s.resolution_hours THEN 1
            ELSE 0
        END AS sla_breach
    FROM support_tickets t
    JOIN sla_targets s ON s.priority = t.priority
),
category_stats AS (
    SELECT
        category,
        COUNT(*)                                                   AS total_tickets,
        COUNT(*) FILTER (WHERE status IN ('resolved', 'closed'))   AS resolved_count,
        COUNT(*) FILTER (WHERE status = 'open')                    AS open_count,
        COUNT(*) FILTER (WHERE status = 'in_progress')             AS in_progress_count,
        ROUND(AVG(resolution_time_hours)
              FILTER (WHERE status IN ('resolved', 'closed')), 2)  AS avg_resolution_hours,
        ROUND(
            PERCENTILE_CONT(0.9)
            WITHIN GROUP (ORDER BY resolution_time_hours)
            FILTER (WHERE status IN ('resolved', 'closed'))::NUMERIC, 2
        )                                                          AS p90_resolution_hours,
        SUM(sla_breach)
            FILTER (WHERE status IN ('resolved', 'closed'))        AS sla_breaches,
        ROUND(
            100.0 * SUM(sla_breach) FILTER (WHERE status IN ('resolved', 'closed'))
            / NULLIF(COUNT(*) FILTER (WHERE status IN ('resolved', 'closed')), 0), 2
        )                                                          AS breach_rate_pct,
        ROUND(AVG(csat_score) FILTER (WHERE csat_score IS NOT NULL), 3) AS avg_csat,
        COUNT(*) FILTER (WHERE csat_score IS NOT NULL)             AS rated_count
    FROM base
    GROUP BY category
)
SELECT
    category,
    total_tickets,
    resolved_count,
    open_count,
    in_progress_count,
    ROUND(100.0 * resolved_count / NULLIF(total_tickets, 0), 2) AS resolution_rate_pct,
    avg_resolution_hours,
    p90_resolution_hours,
    sla_breaches,
    breach_rate_pct,
    avg_csat,
    rated_count,
    -- Rank categories by combined performance score
    RANK() OVER (ORDER BY avg_csat DESC NULLS LAST)                AS csat_rank,
    RANK() OVER (ORDER BY breach_rate_pct ASC NULLS LAST)          AS sla_rank
FROM category_stats
ORDER BY total_tickets DESC;
