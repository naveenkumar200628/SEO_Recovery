"""Step 2: Verify Data Contract claims with DuckDB queries before extracting features.

Checks:
1. Grain uniqueness on dim_clients, dim_content, and fact_daily_sample.
2. Client panel eligibility for our 90-day window (2026-04-02 to 2026-06-30):
   - Feature window: 2026-04-02 .. 2026-05-31 (60 days: early 30d + prior 30d)
   - Target window:  2026-06-01 .. 2026-06-30 (30 days)
3. fact_query_90d exact window_start / window_end alignment.
4. Missingness by content_type in dim_content.
"""

import duckdb

from config import WAREHOUSE_TABLES, get_hf_token


def main() -> None:
    token = get_hf_token(allow_prompt=False)
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{token}')")

    print("=== 1. Grain Checks (expect 0 rows for duplicates) ===", flush=True)
    grain_queries = {
        "dim_clients (client_hash_id)": f"""
            SELECT client_hash_id, COUNT(*) AS c
            FROM {WAREHOUSE_TABLES['dim_clients']}
            GROUP BY client_hash_id HAVING c > 1 LIMIT 5
        """,
        "dim_content (client_hash_id, content_hash_id)": f"""
            SELECT client_hash_id, content_hash_id, COUNT(*) AS c
            FROM {WAREHOUSE_TABLES['dim_content']}
            GROUP BY client_hash_id, content_hash_id HAVING c > 1 LIMIT 5
        """,
        "fact_daily_sample (report_date, client_hash_id, content_hash_id)": f"""
            SELECT report_date, client_hash_id, content_hash_id, COUNT(*) AS c
            FROM {WAREHOUSE_TABLES['fact_daily_sample']}
            GROUP BY report_date, client_hash_id, content_hash_id HAVING c > 1 LIMIT 5
        """,
    }
    for label, sql in grain_queries.items():
        dups = con.sql(sql).df()
        print(f"  {label}: {len(dups)} duplicate keys", flush=True)

    print("\n=== 2. Eligible Clients for 2026-04-02 .. 2026-06-30 Window ===", flush=True)
    eligible = con.sql(
        f"""
        SELECT
            COUNT(*) AS total_clients,
            SUM(CASE WHEN has_gsc_access AND gsc_data_start <= DATE '2026-04-02' THEN 1 ELSE 0 END) AS eligible_gsc_clients,
            SUM(CASE WHEN has_gsc_access AND gsc_data_start <= DATE '2026-04-02'
                      AND has_ga4_access AND ga4_data_start <= DATE '2026-04-02' THEN 1 ELSE 0 END) AS eligible_gsc_and_ga4_clients
        FROM {WAREHOUSE_TABLES['dim_clients']}
        """
    ).df()
    print(eligible.to_string(index=False), flush=True)

    print("\n=== 3. fact_query_90d Window Alignment ===", flush=True)
    q_bounds = con.sql(
        f"""
        SELECT MIN(window_start) AS min_ws, MAX(window_start) AS max_ws,
               MIN(window_end) AS min_we, MAX(window_end) AS max_we
        FROM {WAREHOUSE_TABLES['fact_query_90d']}
        """
    ).df()
    print(q_bounds.to_string(index=False), flush=True)

    print("\n=== 4. dim_content Missingness by content_type ===", flush=True)
    miss = con.sql(
        f"""
        SELECT
            COALESCE(content_type, '<NULL>') AS content_type,
            COUNT(*) AS n_rows,
            ROUND(AVG(CASE WHEN search_volume IS NULL THEN 1.0 ELSE 0 END), 3) AS miss_search_vol,
            ROUND(AVG(CASE WHEN competition IS NULL THEN 1.0 ELSE 0 END), 3) AS miss_competition,
            ROUND(AVG(CASE WHEN main_intent IS NULL THEN 1.0 ELSE 0 END), 3) AS miss_main_intent,
            ROUND(AVG(CASE WHEN word_count IS NULL THEN 1.0 ELSE 0 END), 3) AS miss_word_count,
            ROUND(AVG(CASE WHEN model_used IS NULL THEN 1.0 ELSE 0 END), 3) AS miss_model_used,
            ROUND(AVG(CASE WHEN backlinks IS NULL THEN 1.0 ELSE 0 END), 3) AS miss_backlinks
        FROM {WAREHOUSE_TABLES['dim_content']}
        GROUP BY 1
        ORDER BY n_rows DESC
        """
    ).df()
    print(miss.to_string(index=False), flush=True)

    print("\n=== 5. Zero avg_position check on fact_daily_sample ===", flush=True)
    pos_check = con.sql(
        f"""
        SELECT
            COUNT(*) AS n_rows,
            SUM(CASE WHEN gsc_impressions > 0 THEN 1 ELSE 0 END) AS rows_with_imp,
            SUM(CASE WHEN gsc_impressions > 0 AND (gsc_avg_position IS NULL OR gsc_avg_position = 0) THEN 1 ELSE 0 END) AS imp_pos_zero_or_null,
            SUM(CASE WHEN gsc_impressions = 0 AND gsc_avg_position = 0 THEN 1 ELSE 0 END) AS no_imp_pos_zero
        FROM {WAREHOUSE_TABLES['fact_daily_sample']}
        """
    ).df()
    print(pos_check.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
