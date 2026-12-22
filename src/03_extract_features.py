"""Step 3: Extract and cache the page-level modeling dataset via DuckDB.

Scans only the 3 monthly partitions ('2026-04', '2026-05', '2026-06') from
fact_content_daily_performance, deduplicates daily grain, aggregates into
strictly non-overlapping feature (2026-04-02..2026-05-31) and target
(2026-06-01..2026-06-30) windows, joins dim_content and dim_clients,
and caches the compact result to data/processed/page_decay_dataset.parquet.
"""

from pathlib import Path
import time

import duckdb

from config import DATA_PROCESSED_DIR, WAREHOUSE_TABLES, ensure_project_dirs, get_hf_token

OUTPUT_PATH = DATA_PROCESSED_DIR / "page_decay_dataset.parquet"


EXTRACTION_SQL = f"""
WITH eligible_clients AS (
    SELECT
        client_hash_id,
        gsc_data_start,
        ga4_data_start,
        has_ga4_access
    FROM {WAREHOUSE_TABLES['dim_clients']}
    WHERE has_gsc_access = TRUE
      AND gsc_data_start <= DATE '2026-04-02'
),
daily_dedup AS (
    -- Partition pruning on month + daily grain deduplication (fixes duplicate rows e.g. 2026-06-18)
    SELECT
        f.report_date,
        f.client_hash_id,
        f.content_hash_id,
        MAX(CASE WHEN f.gsc_data_available THEN 1 ELSE 0 END) AS gsc_avail,
        MAX(CASE WHEN f.ga4_data_available THEN 1 ELSE 0 END) AS ga4_avail,
        MAX(COALESCE(f.gsc_impressions, 0)) AS gsc_impressions,
        MAX(COALESCE(f.gsc_clicks, 0)) AS gsc_clicks,
        MAX(CASE WHEN f.gsc_avg_position > 0 THEN f.gsc_avg_position ELSE NULL END) AS gsc_avg_position,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.ga4_pageviews, 0) ELSE NULL END) AS ga4_pageviews,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.ga4_sessions, 0) ELSE NULL END) AS ga4_sessions,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.ga4_engaged_sessions, 0) ELSE NULL END) AS ga4_engaged_sessions,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.ga4_total_engagement_sec, 0) ELSE NULL END) AS ga4_total_engagement_sec,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.sessions_organic, 0) ELSE NULL END) AS sessions_organic,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.sessions_ai, 0) ELSE NULL END) AS sessions_ai,
        MAX(CASE WHEN f.ga4_data_available THEN COALESCE(f.scroll_events, 0) ELSE NULL END) AS scroll_events
    FROM {WAREHOUSE_TABLES['fact_daily']} f
    INNER JOIN eligible_clients ec
        ON f.client_hash_id = ec.client_hash_id
    WHERE f.month IN ('2026-04', '2026-05', '2026-06')
      AND f.report_date BETWEEN DATE '2026-04-02' AND DATE '2026-06-30'
      AND f.content_hash_id IS NOT NULL
    GROUP BY f.report_date, f.client_hash_id, f.content_hash_id
),
page_agg AS (
    SELECT
        client_hash_id,
        content_hash_id,

        -- Coverage checks
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-01' AND gsc_avail = 1 THEN 1 ELSE 0 END) AS gsc_days_avail_early,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' AND gsc_avail = 1 THEN 1 ELSE 0 END) AS gsc_days_avail_prior,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-06-01' AND DATE '2026-06-30' AND gsc_avail = 1 THEN 1 ELSE 0 END) AS gsc_days_avail_target,

        -- Early 30d GSC features (2026-04-02 .. 2026-05-01)
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-01' THEN gsc_impressions ELSE 0 END) AS imp_early_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-01' THEN gsc_clicks ELSE 0 END) AS clicks_early_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-01' AND gsc_impressions > 0 THEN 1 ELSE 0 END) AS active_days_early_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-01' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
            / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-01' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_early_30d,

        -- Prior 30d GSC features (2026-05-02 .. 2026-05-31)
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' THEN gsc_impressions ELSE 0 END) AS imp_prior_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' THEN gsc_clicks ELSE 0 END) AS clicks_prior_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' AND gsc_impressions > 0 THEN 1 ELSE 0 END) AS active_days_prior_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' AND gsc_clicks > 0 THEN 1 ELSE 0 END) AS click_days_prior_30d,
        STDDEV_SAMP(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' THEN gsc_impressions ELSE NULL END) AS imp_std_prior_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
            / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-31' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_prior_30d,

        -- Last 7 days before cutoff (2026-05-25 .. 2026-05-31) and first 7 days of prior (2026-05-02 .. 2026-05-08)
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-25' AND DATE '2026-05-31' THEN gsc_impressions ELSE 0 END) AS imp_last_7d_prior,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-02' AND DATE '2026-05-08' THEN gsc_impressions ELSE 0 END) AS imp_first_7d_prior,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-05-25' AND DATE '2026-05-31' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
            / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '2026-05-25' AND DATE '2026-05-31' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_last_7d_prior,

        -- GA4 features over full 60d feature window (2026-04-02 .. 2026-05-31), guarded by ga4_avail
        MAX(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' THEN ga4_avail ELSE 0 END) AS has_ga4_in_window,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN ga4_pageviews ELSE NULL END) AS ga4_pageviews_60d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN ga4_sessions ELSE NULL END) AS ga4_sessions_60d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN ga4_engaged_sessions ELSE NULL END) AS ga4_engaged_sessions_60d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN ga4_total_engagement_sec ELSE NULL END) AS ga4_engagement_sec_60d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN sessions_organic ELSE NULL END) AS sessions_organic_60d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN sessions_ai ELSE NULL END) AS sessions_ai_60d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-04-02' AND DATE '2026-05-31' AND ga4_avail = 1 THEN scroll_events ELSE NULL END) AS scroll_events_60d,

        -- TARGET WINDOW ONLY (2026-06-01 .. 2026-06-30) - NEVER USE AS FEATURES
        SUM(CASE WHEN report_date BETWEEN DATE '2026-06-01' AND DATE '2026-06-30' THEN gsc_impressions ELSE 0 END) AS imp_target_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-06-01' AND DATE '2026-06-30' THEN gsc_clicks ELSE 0 END) AS clicks_target_30d,
        SUM(CASE WHEN report_date BETWEEN DATE '2026-06-01' AND DATE '2026-06-30' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
            / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '2026-06-01' AND DATE '2026-06-30' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_target_30d
    FROM daily_dedup
    GROUP BY client_hash_id, content_hash_id
)
SELECT
    p.client_hash_id,
    p.content_hash_id,

    -- Static / Metadata features from dim_content (knowable as of 2026-05-31)
    dc.content_type,
    dc.main_intent,
    dc.competition_level,
    dc.provider_used,
    dc.model_used,
    dc.search_volume,
    dc.competition,
    dc.cpc,
    dc.backlinks,
    dc.category_count,
    dc.word_count,
    dc.char_count,
    dc.keyword_char_count,
    dc.keyword_token_count,
    dc.url_char_count,
    DATE_DIFF('day', dc.content_created_date, DATE '2026-05-31') AS content_age_days,
    CASE
        WHEN dc.content_updated_date IS NOT NULL AND dc.content_updated_date <= DATE '2026-05-31'
        THEN DATE_DIFF('day', dc.content_updated_date, DATE '2026-05-31')
        ELSE NULL
    END AS days_since_update_cutoff,
    CASE
        WHEN dc.last_optimized_date IS NOT NULL AND dc.last_optimized_date <= DATE '2026-05-31'
        THEN DATE_DIFF('day', dc.last_optimized_date, DATE '2026-05-31')
        ELSE NULL
    END AS days_since_optimized_cutoff,

    -- Explicit missingness indicators (preventing category leakage via fillna(0))
    CASE WHEN dc.search_volume IS NOT NULL THEN 1 ELSE 0 END AS has_keyword_data,
    CASE WHEN dc.word_count IS NOT NULL THEN 1 ELSE 0 END AS has_word_count,
    CASE WHEN dc.backlinks IS NOT NULL THEN 1 ELSE 0 END AS has_backlinks,

    -- Prior & Early GSC features
    p.imp_early_30d,
    p.clicks_early_30d,
    p.active_days_early_30d,
    p.avg_pos_early_30d,
    CASE WHEN p.imp_early_30d > 0 THEN 100.0 * p.clicks_early_30d / p.imp_early_30d ELSE NULL END AS ctr_early_30d,

    p.imp_prior_30d,
    p.clicks_prior_30d,
    p.active_days_prior_30d,
    p.click_days_prior_30d,
    p.imp_std_prior_30d,
    p.avg_pos_prior_30d,
    CASE WHEN p.imp_prior_30d > 0 THEN 100.0 * p.clicks_prior_30d / p.imp_prior_30d ELSE NULL END AS ctr_prior_30d,
    p.imp_last_7d_prior,
    p.imp_first_7d_prior,
    p.avg_pos_last_7d_prior,

    -- Derived trajectory / momentum features (all <= 2026-05-31)
    p.imp_prior_30d - p.imp_early_30d AS imp_diff_prior_vs_early,
    CASE
        WHEN p.imp_early_30d > 0 THEN (p.imp_prior_30d - p.imp_early_30d) * 1.0 / p.imp_early_30d
        ELSE NULL
    END AS imp_momentum_pct,
    p.avg_pos_prior_30d - p.avg_pos_early_30d AS pos_change_prior_vs_early,
    p.avg_pos_last_7d_prior - p.avg_pos_prior_30d AS pos_change_last7d_vs_prior,
    (p.imp_last_7d_prior / 7.0) / NULLIF(p.imp_prior_30d / 30.0, 0) AS late_vs_prior_runrate,
    (p.imp_last_7d_prior + 1.0) / (p.imp_first_7d_prior + 1.0) AS within_month_7d_ratio,

    -- GA4 features
    p.has_ga4_in_window,
    p.ga4_pageviews_60d,
    p.ga4_sessions_60d,
    p.ga4_engaged_sessions_60d,
    p.ga4_engagement_sec_60d,
    p.sessions_organic_60d,
    p.sessions_ai_60d,
    p.scroll_events_60d,
    CASE WHEN p.ga4_sessions_60d > 0 THEN 100.0 * p.ga4_engaged_sessions_60d / p.ga4_sessions_60d ELSE NULL END AS ga4_engagement_rate_60d,
    CASE WHEN p.ga4_sessions_60d > 0 THEN p.ga4_engagement_sec_60d * 1.0 / p.ga4_sessions_60d ELSE NULL END AS ga4_avg_engagement_sec_60d,
    CASE WHEN p.ga4_pageviews_60d > 0 THEN 100.0 * p.scroll_events_60d / p.ga4_pageviews_60d ELSE NULL END AS scroll_rate_60d,

    -- Target & audit columns (2026-06-01 .. 2026-06-30)
    p.gsc_days_avail_early,
    p.gsc_days_avail_prior,
    p.gsc_days_avail_target,
    p.imp_target_30d,
    p.clicks_target_30d,
    p.avg_pos_target_30d,
    (p.imp_target_30d - p.imp_prior_30d) * 1.0 / p.imp_prior_30d AS pct_change_target_vs_prior,
    CASE WHEN p.imp_target_30d <= 0.70 * p.imp_prior_30d THEN 1 ELSE 0 END AS y_fail

FROM page_agg p
INNER JOIN {WAREHOUSE_TABLES['dim_content']} dc
    ON p.client_hash_id = dc.client_hash_id
   AND p.content_hash_id = dc.content_hash_id
WHERE dc.is_published = TRUE
  AND dc.content_created_date <= DATE '2026-04-02'
  AND p.imp_prior_30d >= 100
  AND p.gsc_days_avail_target >= 25
"""


def main() -> None:
    ensure_project_dirs()
    token = get_hf_token(allow_prompt=False)
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{token}')")

    print("Running DuckDB feature + target extraction across 2026-04..2026-06...", flush=True)
    t0 = time.time()
    df = con.sql(EXTRACTION_SQL).df()
    elapsed = time.time() - t0

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Done in {elapsed:.1f}s -> saved {len(df):,} rows x {df.shape[1]} cols to {OUTPUT_PATH}", flush=True)
    print(f"Clients in dataset: {df['client_hash_id'].nunique()}", flush=True)
    print(f"Target base rate (y_fail = 1): {df['y_fail'].mean():.3%} ({df['y_fail'].sum():,} / {len(df):,})", flush=True)


if __name__ == "__main__":
    main()
