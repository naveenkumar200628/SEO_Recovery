"""Step 6: Score a prepared page-level Parquet table with the saved LightGBM model.

Produces a ranked SEO refresh priority queue CSV sorted by either:
- expected_imp_at_risk = P(fail) * imp_prior_30d (impact-first, default)
- p_fail (pure decay risk)
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from config import DATA_PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, ensure_project_dirs

DEFAULT_INPUT = DATA_PROCESSED_DIR / "page_decay_dataset.parquet"
DEFAULT_MODEL = MODELS_DIR / "lgbm_page_decay.joblib"
DEFAULT_OUTPUT = OUTPUTS_DIR / "scored_priority_queue.csv"


def prepare_inference_matrix(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Apply the exact preprocessing expected by the saved pipeline."""
    import numpy as np

    log1p_cols = {
        "search_volume", "cpc", "backlinks", "word_count", "char_count",
        "imp_early_30d", "clicks_early_30d", "imp_prior_30d", "clicks_prior_30d",
        "imp_std_prior_30d", "imp_last_7d_prior", "imp_first_7d_prior",
        "ga4_pageviews_60d", "ga4_sessions_60d", "ga4_engaged_sessions_60d",
        "ga4_engagement_sec_60d", "sessions_organic_60d", "sessions_ai_60d",
        "scroll_events_60d",
    }
    X = df[feature_cols].copy()
    cat_set = set(cat_cols)
    for col in feature_cols:
        if col in cat_set:
            X[col] = X[col].fillna("Missing").astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
            if col in log1p_cols:
                X[col] = np.log1p(np.clip(X[col], a_min=0.0, a_max=None))
    return X


def main() -> None:
    parser = argparse.ArgumentParser(description="Score pages and output SEO refresh priority queue.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sort-by", choices=["impact", "risk"], default="impact")
    parser.add_argument("--top-k", type=int, default=500)
    args = parser.parse_args()

    ensure_project_dirs()
    bundle = joblib.load(args.model)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    cat_cols = bundle["cat_cols"]

    df = pd.read_parquet(args.input)
    X = prepare_inference_matrix(df, feature_cols, cat_cols)
    probs = model.predict_proba(X)[:, 1]

    out = df[
        [
            "client_hash_id",
            "content_hash_id",
            "content_type",
            "imp_prior_30d",
            "clicks_prior_30d",
            "avg_pos_prior_30d",
            "late_vs_prior_runrate",
            "pos_change_last7d_vs_prior",
            "content_age_days",
        ]
    ].copy()
    out["p_fail"] = probs
    out["expected_imp_at_risk"] = out["p_fail"] * out["imp_prior_30d"]
    out["priority_tier"] = pd.cut(
        out["p_fail"],
        bins=[0.0, 0.40, 0.65, 1.0],
        labels=["low_risk", "watch", "high_risk"],
        include_lowest=True,
    )

    sort_col = "expected_imp_at_risk" if args.sort_by == "impact" else "p_fail"
    out = out.sort_values(sort_col, ascending=False).head(args.top_k)
    out.to_csv(args.output, index=False)
    print(f"Saved top {len(out):,} prioritized pages (sorted by {sort_col}) -> {args.output}")


if __name__ == "__main__":
    main()
