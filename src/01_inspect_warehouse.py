"""Step 1: Verify DuckDB connection to FlyRank/internship-warehouse and inspect schemas.

Touches only Parquet metadata / lightweight DESCRIBE + COUNT(*) + date bounds
so we know exact column names and panel ranges before writing our Data Contract.
"""

import duckdb

from config import WAREHOUSE_TABLES, ensure_project_dirs, get_hf_token


def connect_warehouse() -> duckdb.DuckDBPyConnection:
    """Create an authenticated DuckDB connection for hf:// Parquet reads."""
    print("Loading HF token...", flush=True)
    token = get_hf_token(allow_prompt=False)
    print("Connecting DuckDB and registering HF secret...", flush=True)
    con = duckdb.connect()
    con.execute(f"CREATE OR REPLACE SECRET hf (TYPE huggingface, TOKEN '{token}')")
    print("DuckDB HF secret ready.", flush=True)
    return con


def inspect_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Print row counts, column schemas, and date boundaries for all warehouse tables."""
    print("=== 1. Table Row Counts ===", flush=True)
    for name, src in WAREHOUSE_TABLES.items():
        row_count = con.sql(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
        print(f"  {name:<20} {row_count:>12,} rows", flush=True)

    print("\n=== 2. Table Schemas (DESCRIBE) ===", flush=True)
    for name, src in WAREHOUSE_TABLES.items():
        print(f"\n--- {name} ---", flush=True)
        schema_df = con.sql(f"DESCRIBE SELECT * FROM {src}").df()
        for _, row in schema_df.iterrows():
            print(f"  {row['column_name']:<32} {row['column_type']}", flush=True)

    print("\n=== 3. Date Boundaries & Client Panel Coverage ===", flush=True)
    bounds = con.sql(
        f"""
        SELECT
            MIN(report_date) AS min_date,
            MAX(report_date) AS max_date,
            COUNT(DISTINCT client_hash_id) AS n_clients,
            COUNT(DISTINCT content_hash_id) AS n_content
        FROM {WAREHOUSE_TABLES['fact_daily_sample']}
        """
    ).df()
    print("fact_daily_sample summary:", flush=True)
    print(bounds.to_string(index=False), flush=True)

    clients_summary = con.sql(
        f"""
        SELECT
            access_profile,
            COUNT(*) AS n_clients,
            MIN(gsc_data_start) AS earliest_gsc,
            MAX(gsc_data_start) AS latest_gsc,
            MIN(ga4_data_start) AS earliest_ga4,
            MAX(ga4_data_start) AS latest_ga4
        FROM {WAREHOUSE_TABLES['dim_clients']}
        GROUP BY access_profile
        ORDER BY n_clients DESC
        """
    ).df()
    print("\ndim_clients access_profile summary:", flush=True)
    print(clients_summary.to_string(index=False), flush=True)


def main() -> None:
    ensure_project_dirs()
    con = connect_warehouse()
    inspect_tables(con)


if __name__ == "__main__":
    main()
