"""Step 4: Honest EDA & Signal Audit on the cached page-level dataset.

Follows auditing-signals principles:
- Distributions first (median / IQR / p95 for heavy-tailed traffic metrics)
- Client-level concentration & base-rate variation
- Spearman rank correlations & grouped bucket tests with explicit sample sizes (n >= 50)
- Check for any suspicious correlations or leakage flags
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, OUTPUTS_DIR, ensure_project_dirs

INPUT_PATH = DATA_PROCESSED_DIR / "page_decay_dataset.parquet"
FIGURES_DIR = OUTPUTS_DIR / "figures"

AUDIT_EXCLUDED_COLS = {
    "client_hash_id",
    "content_hash_id",
    "gsc_days_avail_early",
    "gsc_days_avail_prior",
    "gsc_days_avail_target",
    "imp_target_30d",
    "clicks_target_30d",
    "avg_pos_target_30d",
    "pct_change_target_vs_prior",
    "y_fail",
}


def bucket_test(df: pd.DataFrame, col: str, bins: list, labels: list[str]) -> pd.DataFrame:
    """Compute sample size, fail rate, and median prior impressions per bucket."""
    s = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    grouped = (
        df.assign(_bucket=s.astype(object).fillna("Missing"))
        .groupby("_bucket", dropna=False)
        .agg(
            n=("y_fail", "size"),
            fail_rate=("y_fail", "mean"),
            median_imp_prior=("imp_prior_30d", "median"),
            median_pct_change=("pct_change_target_vs_prior", "median"),
        )
        .reset_index()
        .rename(columns={"_bucket": col})
    )
    return grouped


def main() -> None:
    ensure_project_dirs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_PATH)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} cols | Base y_fail rate: {df['y_fail'].mean():.3%}")

    print("\n=== 1. Heavy-Tail Distributions (p10 / p50 / p90 / max) ===")
    dist_cols = [
        "imp_prior_30d",
        "imp_early_30d",
        "clicks_prior_30d",
        "avg_pos_prior_30d",
        "ctr_prior_30d",
        "imp_momentum_pct",
        "late_vs_prior_runrate",
        "search_volume",
        "word_count",
        "backlinks",
        "content_age_days",
    ]
    print(
        df[dist_cols]
        .quantile([0.1, 0.5, 0.9, 0.99])
        .T.rename(columns={0.1: "p10", 0.5: "p50", 0.9: "p90", 0.99: "p99"})
        .round(2)
        .to_string()
    )

    print("\n=== 2. Client Concentration & Client-Level Fail Rates (Top 15 by volume) ===")
    client_stats = (
        df.groupby("client_hash_id")
        .agg(
            n_pages=("y_fail", "size"),
            share_of_rows=("y_fail", lambda s: len(s) / len(df)),
            fail_rate=("y_fail", "mean"),
            median_imp=("imp_prior_30d", "median"),
        )
        .sort_values("n_pages", ascending=False)
        .reset_index()
    )
    print(client_stats.head(15).round(3).to_string(index=False))
    print(
        f"Clients with n >= 50: {(client_stats['n_pages'] >= 50).sum()} / {len(client_stats)} | "
        f"Client fail-rate range (n>=50): "
        f"{client_stats.loc[client_stats['n_pages'] >= 50, 'fail_rate'].min():.3f} .. "
        f"{client_stats.loc[client_stats['n_pages'] >= 50, 'fail_rate'].max():.3f}"
    )

    print("\n=== 3. Signal Mini-Tests (All Buckets Check n >= 50) ===")

    print("\n[Test A] Prior 30d-over-30d Momentum (imp_momentum_pct):")
    print(
        bucket_test(
            df,
            "imp_momentum_pct",
            bins=[-1.01, -0.30, -0.10, 0.10, 0.50, 1e9],
            labels=["<= -30% (falling)", "-30% to -10%", "-10% to +10% (flat)", "+10% to +50%", "> +50% (surging)"],
        )
        .round(3)
        .to_string(index=False)
    )

    print("\n[Test B] End-of-Month Run-Rate (late_vs_prior_runrate = last7d_daily / prior30d_daily):")
    print(
        bucket_test(
            df,
            "late_vs_prior_runrate",
            bins=[0.0, 0.70, 0.90, 1.10, 1.30, 1e9],
            labels=["<0.70 (cooling fast)", "0.70-0.90 (cooling)", "0.90-1.10 (steady)", "1.10-1.30 (warming)", ">1.30 (hot)"],
        )
        .round(3)
        .to_string(index=False)
    )

    print("\n[Test C] Prior Position Tier (avg_pos_prior_30d):")
    print(
        bucket_test(
            df,
            "avg_pos_prior_30d",
            bins=[0.0, 3.0, 10.0, 20.0, 50.0, 1e9],
            labels=["1-3 (top_3)", "3-10 (page_1)", "10-20 (striking)", "20-50 (page_3_5)", "50+ (deep)"],
        )
        .round(3)
        .to_string(index=False)
    )

    print("\n[Test D] Content Type:")
    print(
        df.assign(content_type=df["content_type"].fillna("Missing"))
        .groupby("content_type")
        .agg(
            n=("y_fail", "size"),
            fail_rate=("y_fail", "mean"),
            median_imp_prior=("imp_prior_30d", "median"),
            median_pct_change=("pct_change_target_vs_prior", "median"),
        )
        .sort_values("n", ascending=False)
        .round(3)
        .to_string()
    )

    print("\n[Test E] Content Age at Cutoff (content_age_days):")
    print(
        bucket_test(
            df,
            "content_age_days",
            bins=[0, 90, 180, 365, 1e9],
            labels=["59-90d", "91-180d", "181-365d", "365d+"],
        )
        .round(3)
        .to_string(index=False)
    )

    print("\n[Test F] Prior Impression Volume Tier (imp_prior_30d):")
    print(
        bucket_test(
            df,
            "imp_prior_30d",
            bins=[100, 250, 1000, 5000, 1e9],
            labels=["100-250", "250-1k", "1k-5k", "5k+"],
        )
        .round(3)
        .to_string(index=False)
    )

    print("\n[Test G] Word Count Buckets (word_count):")
    print(
        bucket_test(
            df,
            "word_count",
            bins=[0, 1000, 2000, 3500, 1e9],
            labels=["<1000", "1000-2000", "2000-3500", "3500+"],
        )
        .round(3)
        .to_string(index=False)
    )

    print("\n=== 4. Top Spearman Correlations with y_fail (Numeric Safe Features) ===")
    feature_cols = [c for c in df.columns if c not in AUDIT_EXCLUDED_COLS]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    corrs = (
        df[num_cols]
        .corrwith(df["y_fail"], method="spearman")
        .dropna()
        .to_frame("spearman_with_y_fail")
    )
    corrs["abs_corr"] = corrs["spearman_with_y_fail"].abs()
    corrs = corrs.sort_values("abs_corr", ascending=False).drop(columns="abs_corr")
    print(corrs.head(20).round(4).to_string())

    # Save a quick diagnostic chart of the strongest signals
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    runrate_tbl = bucket_test(
        df,
        "late_vs_prior_runrate",
        bins=[0.0, 0.70, 0.90, 1.10, 1.30, 1e9],
        labels=["<0.70", "0.70-0.90", "0.90-1.10", "1.10-1.30", ">1.30"],
    )
    runrate_tbl = runrate_tbl[runrate_tbl["late_vs_prior_runrate"] != "Missing"]
    axes[0].bar(runrate_tbl["late_vs_prior_runrate"].astype(str), runrate_tbl["fail_rate"] * 100, color="#2563eb")
    axes[0].axhline(df["y_fail"].mean() * 100, color="#dc2626", linestyle="--", label=f"Base rate ({df['y_fail'].mean()*100:.1f}%)")
    axes[0].set_title("June Fail Rate by Late-May Run-Rate")
    axes[0].set_xlabel("last_7d daily avg / prior_30d daily avg")
    axes[0].set_ylabel("Fail Rate (%)")
    axes[0].legend()

    top_c = corrs.head(10).iloc[::-1]
    colors = ["#dc2626" if v > 0 else "#16a34a" for v in top_c["spearman_with_y_fail"]]
    axes[1].barh(top_c.index, top_c["spearman_with_y_fail"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Top 10 Spearman Correlations with y_fail")
    axes[1].set_xlabel("Spearman r")

    plt.tight_layout()
    chart_path = FIGURES_DIR / "signal_audit_summary.png"
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved signal audit chart -> {chart_path}")


if __name__ == "__main__":
    main()
