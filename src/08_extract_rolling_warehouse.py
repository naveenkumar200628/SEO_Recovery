"""Step 8: Extract 3-month rolling page-level dataset (target months 2026-04, 2026-05, 2026-06)
with 90-day lookback and spike/mean-reversion features.

Runs one streaming, partition-pruned DuckDB query per cohort (no MEDIAN / no CROSS JOIN)
and caches each cohort separately before combining into rolling_3m_dataset.parquet.
"""

import time

import duckdb
import pandas as pd

from config import DATA_PROCESSED_DIR, WAREHOUSE_TABLES, ensure_project_dirs, get_hf_token

OUTPUT_PATH = DATA_PROCESSED_DIR / "rolling_3m_dataset.parquet"

COHORTS = [
    {
        "target_month": "2026-04",
        "months": ("2026-01", "2026-02", "2026-03", "2026-04"),
        "early_start": "2026-01-01",
        "early_end": "2026-01-30",
        "mid_start": "2026-01-31",
        "mid_end": "2026-03-01",
        "prior_start": "2026-03-02",
        "cutoff_date": "2026-03-31",
        "last7_start": "2026-03-25",
        "first7_end": "2026-03-08",
        "target_start": "2026-04-01",
        "target_end": "2026-04-30",
    },
    {
        "target_month": "2026-05",
        "months": ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05"),
        "early_start": "2026-01-31",
        "early_end": "2026-03-01",
        "mid_start": "2026-03-02",
        "mid_end": "2026-03-31",
        "prior_start": "2026-04-01",
        "cutoff_date": "2026-04-30",
        "last7_start": "2026-04-24",
        "first7_end": "2026-04-07",
        "target_start": "2026-05-01",
        "target_end": "2026-05-30",
    },
    {
        "target_month": "2026-06",
        "months": ("2026-03", "2026-04", "2026-05", "2026-06"),
        "early_start": "2026-03-03",
        "early_end": "2026-04-01",
        "mid_start": "2026-04-02",
        "mid_end": "2026-05-01",
        "prior_start": "2026-05-02",
        "cutoff_date": "2026-05-31",
        "last7_start": "2026-05-25",
        "first7_end": "2026-05-08",
        "target_start": "2026-06-01",
        "target_end": "2026-06-30",
    },
]


def build_cohort_sql(c: dict) -> str:
    """Build a streaming, partition-pruned DuckDB query for one rolling cohort."""
    months_sql = ", ".join(f"'{m}'" for m in c["months"])
    return f"""
    WITH eligible_clients AS (
        SELECT client_hash_id
        FROM {WAREHOUSE_TABLES['dim_clients']}
        WHERE has_gsc_access = TRUE
          AND gsc_data_start <= DATE '{c['early_start']}'
    ),
    daily_dedup AS (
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
        WHERE f.month IN ({months_sql})
          AND f.report_date BETWEEN DATE '{c['early_start']}' AND DATE '{c['target_end']}'
          AND f.content_hash_id IS NOT NULL
        GROUP BY f.report_date, f.client_hash_id, f.content_hash_id
    ),
    page_agg AS (
        SELECT
            client_hash_id,
            content_hash_id,

            SUM(CASE WHEN report_date BETWEEN DATE '{c['target_start']}' AND DATE '{c['target_end']}' AND gsc_avail = 1 THEN 1 ELSE 0 END) AS gsc_days_avail_target,

            -- Early 30d
            SUM(CASE WHEN report_date BETWEEN DATE '{c['early_start']}' AND DATE '{c['early_end']}' THEN gsc_impressions ELSE 0 END) AS imp_early_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['early_start']}' AND DATE '{c['early_end']}' THEN gsc_clicks ELSE 0 END) AS clicks_early_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['early_start']}' AND DATE '{c['early_end']}' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
                / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '{c['early_start']}' AND DATE '{c['early_end']}' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_early_30d,

            -- Mid 30d
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['mid_end']}' THEN gsc_impressions ELSE 0 END) AS imp_mid_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['mid_end']}' THEN gsc_clicks ELSE 0 END) AS clicks_mid_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['mid_end']}' AND gsc_impressions > 0 THEN 1 ELSE 0 END) AS active_days_mid_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['mid_end']}' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
                / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['mid_end']}' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_mid_30d,

            -- Prior 30d
            SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' THEN gsc_impressions ELSE 0 END) AS imp_prior_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' THEN gsc_clicks ELSE 0 END) AS clicks_prior_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' AND gsc_impressions > 0 THEN 1 ELSE 0 END) AS active_days_prior_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' AND gsc_clicks > 0 THEN 1 ELSE 0 END) AS click_days_prior_30d,
            STDDEV_SAMP(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' THEN gsc_impressions ELSE NULL END) AS imp_std_prior_30d,
            MAX(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' THEN gsc_impressions ELSE NULL END) AS imp_max_daily_prior_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
                / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['cutoff_date']}' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_prior_30d,

            -- 7d sub-windows
            SUM(CASE WHEN report_date BETWEEN DATE '{c['last7_start']}' AND DATE '{c['cutoff_date']}' THEN gsc_impressions ELSE 0 END) AS imp_last_7d_prior,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['prior_start']}' AND DATE '{c['first7_end']}' THEN gsc_impressions ELSE 0 END) AS imp_first_7d_prior,
            MAX(CASE WHEN report_date BETWEEN DATE '{c['last7_start']}' AND DATE '{c['cutoff_date']}' THEN gsc_impressions ELSE NULL END) AS imp_max_last_7d_prior,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['last7_start']}' AND DATE '{c['cutoff_date']}' AND gsc_avg_position IS NOT NULL THEN gsc_avg_position * gsc_impressions ELSE 0 END)
                / NULLIF(SUM(CASE WHEN report_date BETWEEN DATE '{c['last7_start']}' AND DATE '{c['cutoff_date']}' AND gsc_avg_position IS NOT NULL THEN gsc_impressions ELSE 0 END), 0) AS avg_pos_last_7d_prior,

            -- GA4 60d window
            MAX(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' THEN ga4_avail ELSE 0 END) AS has_ga4_in_window,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN ga4_pageviews ELSE NULL END) AS ga4_pageviews_60d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN ga4_sessions ELSE NULL END) AS ga4_sessions_60d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN ga4_engaged_sessions ELSE NULL END) AS ga4_engaged_sessions_60d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN ga4_total_engagement_sec ELSE NULL END) AS ga4_engagement_sec_60d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN sessions_organic ELSE NULL END) AS sessions_organic_60d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN sessions_ai ELSE NULL END) AS sessions_ai_60d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['mid_start']}' AND DATE '{c['cutoff_date']}' AND ga4_avail = 1 THEN scroll_events ELSE NULL END) AS scroll_events_60d,

            -- Target 30d window
            SUM(CASE WHEN report_date BETWEEN DATE '{c['target_start']}' AND DATE '{c['target_end']}' THEN gsc_impressions ELSE 0 END) AS imp_target_30d,
            SUM(CASE WHEN report_date BETWEEN DATE '{c['target_start']}' AND DATE '{c['target_end']}' THEN gsc_clicks ELSE 0 END) AS clicks_target_30d
        FROM daily_dedup
        GROUP BY client_hash_id, content_hash_id
    )
    SELECT
        '{c['target_month']}' AS target_month,
        DATE '{c['cutoff_date']}' AS cutoff_date,
        p.client_hash_id,
        p.content_hash_id,

        dc.content_type,
        dc.main_intent,
        dc.provider_used,
        dc.model_used,
        dc.category_count,
        dc.word_count,
        dc.char_count,
        dc.keyword_char_count,
        dc.keyword_token_count,
        dc.url_char_count,
        CASE WHEN dc.word_count IS NOT NULL THEN 1 ELSE 0 END AS has_word_count,
        DATE_DIFF('day', dc.content_created_date, DATE '{c['cutoff_date']}') AS content_age_days,
        CASE
            WHEN dc.content_updated_date IS NOT NULL AND dc.content_updated_date <= DATE '{c['cutoff_date']}'
            THEN DATE_DIFF('day', dc.content_updated_date, DATE '{c['cutoff_date']}')
            ELSE NULL
        END AS days_since_update_cutoff,
        CASE
            WHEN dc.last_optimized_date IS NOT NULL AND dc.last_optimized_date <= DATE '{c['cutoff_date']}'
            THEN DATE_DIFF('day', dc.last_optimized_date, DATE '{c['cutoff_date']}')
            ELSE NULL
        END AS days_since_optimized_cutoff,

        p.imp_early_30d,
        p.clicks_early_30d,
        p.avg_pos_early_30d,
        CASE WHEN p.imp_early_30d > 0 THEN 100.0 * p.clicks_early_30d / p.imp_early_30d ELSE NULL END AS ctr_early_30d,

        p.imp_mid_30d,
        p.clicks_mid_30d,
        p.active_days_mid_30d,
        p.avg_pos_mid_30d,
        CASE WHEN p.imp_mid_30d > 0 THEN 100.0 * p.clicks_mid_30d / p.imp_mid_30d ELSE NULL END AS ctr_mid_30d,

        p.imp_prior_30d,
        p.clicks_prior_30d,
        p.active_days_prior_30d,
        p.click_days_prior_30d,
        p.imp_std_prior_30d,
        p.imp_max_daily_prior_30d,
        p.avg_pos_prior_30d,
        CASE WHEN p.imp_prior_30d > 0 THEN 100.0 * p.clicks_prior_30d / p.imp_prior_30d ELSE NULL END AS ctr_prior_30d,

        p.imp_last_7d_prior,
        p.imp_first_7d_prior,
        p.imp_max_last_7d_prior,
        p.avg_pos_last_7d_prior,

        p.imp_early_30d + p.imp_mid_30d + p.imp_prior_30d AS imp_90d_total,
        p.imp_prior_30d - p.imp_mid_30d AS imp_diff_prior_vs_mid,
        CASE WHEN p.imp_mid_30d > 0 THEN (p.imp_prior_30d - p.imp_mid_30d) * 1.0 / p.imp_mid_30d ELSE NULL END AS imp_momentum_30d_pct,
        CASE WHEN p.imp_early_30d > 0 THEN (p.imp_prior_30d - p.imp_early_30d) * 1.0 / p.imp_early_30d ELSE NULL END AS imp_momentum_60d_pct,
        p.avg_pos_prior_30d - p.avg_pos_mid_30d AS pos_change_prior_vs_mid,
        p.avg_pos_last_7d_prior - p.avg_pos_prior_30d AS pos_change_last7d_vs_prior,
        (p.imp_last_7d_prior / 7.0) / NULLIF(p.imp_prior_30d / 30.0, 0) AS late_vs_prior_runrate,
        (p.imp_last_7d_prior / 7.0) / NULLIF((p.imp_early_30d + p.imp_mid_30d + p.imp_prior_30d) / 90.0, 0) AS late_vs_90d_runrate,
        p.imp_prior_30d / NULLIF((p.imp_early_30d + p.imp_mid_30d + p.imp_prior_30d) / 3.0, 0) AS prior30_vs_90d_avg,
        (p.imp_last_7d_prior + 1.0) / (p.imp_first_7d_prior + 1.0) AS within_month_7d_ratio,
        p.imp_std_prior_30d / NULLIF(p.imp_prior_30d / 30.0, 0) AS imp_cv_prior_30d,
        p.imp_max_daily_prior_30d / NULLIF((p.imp_prior_30d / 30.0) + 1.0, 0) AS spike_ratio_prior_30d,
        p.imp_max_last_7d_prior / NULLIF(((p.imp_early_30d + p.imp_mid_30d + p.imp_prior_30d) / 90.0) + 1.0, 0) AS spike_last7d_vs_90d_avg,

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

        p.imp_target_30d,
        p.clicks_target_30d,
        (p.imp_target_30d - p.imp_prior_30d) * 1.0 / p.imp_prior_30d AS pct_change_target_vs_prior,
        CASE WHEN p.imp_target_30d <= 0.70 * p.imp_prior_30d THEN 1 ELSE 0 END AS y_fail

    FROM page_agg p
    INNER JOIN {WAREHOUSE_TABLES['dim_content']} dc
        ON p.client_hash_id = dc.client_hash_id
       AND p.content_hash_id = dc.content_hash_id
    WHERE dc.is_published = TRUE
      AND dc.content_created_date <= DATE '{c['mid_start']}'
      AND p.imp_prior_30d >= 100
      AND p.gsc_days_avail_target >= 25
    """


def main() -> None:
    ensure_project_dirs()
    token = get_hf_token(allow_prompt=False)
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{token}')")

    frames = []
    for c in COHORTS:
        tm = c["target_month"]
        cache_file = DATA_PROCESSED_DIR / f"cohort_{tm.replace('-', '_')}.parquet"
        if cache_file.exists():
            print(f"[{tm}] Loaded from cache: {cache_file}", flush=True)
            df_c = pd.read_parquet(cache_file)
        else:
            print(f"[{tm}] Querying DuckDB ({c['early_start']}..{c['target_end']})...", flush=True)
            t0 = time.time()
            df_c = con.sql(build_cohort_sql(c)).df()
            df_c.to_parquet(cache_file, index=False)
            print(f"[{tm}] Done in {time.time() - t0:.1f}s -> {len(df_c):,} rows, fail_rate={df_c['y_fail'].mean():.3%}", flush=True)
        frames.append(df_c)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nCombined rolling dataset saved: {len(combined):,} rows x {combined.shape[1]} cols -> {OUTPUT_PATH}", flush=True)
    summary = (
        combined.groupby("target_month")
        .agg(n_pages=("y_fail", "size"), n_clients=("client_hash_id", "nunique"), fail_rate=("y_fail", "mean"))
        .reset_index()
    )
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
