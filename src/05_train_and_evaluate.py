"""Step 5 & 6: Rule baseline, honest client-grouped models, leakage checks, and SEO priority queue.

Evaluates all methods on the exact same 5-fold StratifiedGroupKFold (grouped by client_hash_id):
  1. Dummy baseline (majority class)
  2. Transparent rule baseline (no fitted weights, with human-readable reason codes)
  3. Logistic Regression (log1p heavy tails + median imputation + missing indicators)
  4. Random Forest Classifier
  5. LightGBM Classifier

Also runs:
  - Random-split vs client-grouped-split gap check (memorization audit)
  - Snapshot-attribute ablation (removing dim_content fields that could reflect export-date state)
  - Deliberate leakage harness check (verifying ROC-AUC jumps to ~1.0 when leaky col added)
  - Out-of-fold error analysis and top-K SEO priority queue export
"""

import json
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import DATA_PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, ensure_project_dirs

RANDOM_SEED = 42
INPUT_PATH = DATA_PROCESSED_DIR / "page_decay_dataset.parquet"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Explicitly classified feature sets (strictly <= 2026-05-31)
CAT_COLS = [
    "content_type",
    "main_intent",
    "competition_level",
    "provider_used",
    "model_used",
]

LOG1P_NUM_COLS = [
    "search_volume",
    "cpc",
    "backlinks",
    "word_count",
    "char_count",
    "imp_early_30d",
    "clicks_early_30d",
    "imp_prior_30d",
    "clicks_prior_30d",
    "imp_std_prior_30d",
    "imp_last_7d_prior",
    "imp_first_7d_prior",
    "ga4_pageviews_60d",
    "ga4_sessions_60d",
    "ga4_engaged_sessions_60d",
    "ga4_engagement_sec_60d",
    "sessions_organic_60d",
    "sessions_ai_60d",
    "scroll_events_60d",
]

RAW_NUM_COLS = [
    "competition",
    "category_count",
    "keyword_char_count",
    "keyword_token_count",
    "url_char_count",
    "content_age_days",
    "days_since_update_cutoff",
    "days_since_optimized_cutoff",
    "has_keyword_data",
    "has_word_count",
    "has_backlinks",
    "active_days_early_30d",
    "avg_pos_early_30d",
    "ctr_early_30d",
    "active_days_prior_30d",
    "click_days_prior_30d",
    "avg_pos_prior_30d",
    "ctr_prior_30d",
    "avg_pos_last_7d_prior",
    "imp_diff_prior_vs_early",
    "imp_momentum_pct",
    "pos_change_prior_vs_early",
    "pos_change_last7d_vs_prior",
    "late_vs_prior_runrate",
    "within_month_7d_ratio",
    "has_ga4_in_window",
    "ga4_engagement_rate_60d",
    "ga4_avg_engagement_sec_60d",
    "scroll_rate_60d",
]

ALL_FEATURE_COLS = CAT_COLS + LOG1P_NUM_COLS + RAW_NUM_COLS


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of top-K highest-scored pages that actually failed."""
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    return float(np.asarray(y_true)[order[:k]].mean())


def rule_baseline_score_and_reasons(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Transparent, unfitted rule baseline with human-readable reason codes.

    Rule in plain English:
      Assign risk points if late-May 7d run-rate is cooling (<0.90, +2 if <0.70),
      ranking is outside top 3 / on page 2+ (>10), content is >=180 days old,
      or recent 7d rank is slipping (>0.5 spots worse than 30d avg).
      Tie-break within the same point bucket by stronger cooling (1 - runrate).
    """
    runrate = df["late_vs_prior_runrate"].fillna(1.0).to_numpy()
    pos = df["avg_pos_prior_30d"].fillna(50.0).to_numpy()
    age = df["content_age_days"].fillna(0.0).to_numpy()
    pos_slip = df["pos_change_last7d_vs_prior"].fillna(0.0).to_numpy()

    pts = (
        (runrate < 0.70).astype(float) * 2.0
        + ((runrate >= 0.70) & (runrate < 0.90)).astype(float) * 1.0
        + (pos > 10.0).astype(float) * 1.0
        + (age >= 180.0).astype(float) * 1.0
        + (pos_slip > 0.5).astype(float) * 1.0
    )
    # Continuous score in [0, 1] scale for ranking + ROC/PR comparison (no fitted weights)
    tie_breaker = np.clip(1.0 - runrate, -1.0, 1.0) * 0.1
    raw_score = np.clip((pts + tie_breaker + 0.1) / 5.2, 0.0, 1.0)

    reasons: list[str] = []
    for r, p, a, s in zip(runrate, pos, age, pos_slip):
        tags = []
        if r < 0.70:
            tags.append("cooling_fast")
        elif r < 0.90:
            tags.append("cooling_moderate")
        if p > 10.0:
            tags.append("fragile_rank_p2+")
        if a >= 180.0:
            tags.append("stale_180d+")
        if s > 0.5:
            tags.append("rank_slipping")
        reasons.append("|".join(tags) if tags else "no_rule_flags")
    return raw_score, reasons


def prepare_matrix(df: pd.DataFrame, feature_cols: list[str] = ALL_FEATURE_COLS) -> pd.DataFrame:
    """Apply safe log1p transforms to heavy-tailed counts and coerce numeric dtypes to float64."""
    X = df[feature_cols].copy()
    for col in feature_cols:
        if col in CAT_COLS:
            X[col] = X[col].fillna("Missing").astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
            if col in LOG1P_NUM_COLS:
                X[col] = np.log1p(np.clip(X[col], a_min=0.0, a_max=None))
    return X


def build_pipelines(cat_cols: list[str], num_cols: list[str]) -> dict[str, Pipeline]:
    """Create scikit-learn pipelines for linear and tree models."""
    linear_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat_cols),
        ]
    )

    tree_prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
        ]
    )

    lgb_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
        ]
    )

    return {
        "Dummy (Majority)": Pipeline([("prep", tree_prep), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline(
            [
                ("prep", linear_prep),
                ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_SEED)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", tree_prep),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=50,
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("prep", lgb_prep),
                (
                    "clf",
                    lgb.LGBMClassifier(
                        n_estimators=350,
                        learning_rate=0.04,
                        num_leaves=31,
                        max_depth=6,
                        min_child_samples=60,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_oof(name: str, y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute classification and ranking metrics on out-of-fold predictions."""
    preds = (probs >= threshold).astype(int)
    return {
        "model": name,
        "base_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds)),
        "brier": float(brier_score_loss(y_true, probs)),
        "p@50": precision_at_k(y_true, probs, 50),
        "p@200": precision_at_k(y_true, probs, 200),
        "p@500": precision_at_k(y_true, probs, 500),
        "p@1000": precision_at_k(y_true, probs, 1000),
    }


def cross_val_oof(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, splitter, groups=None) -> np.ndarray:
    """Return out-of-fold positive-class probabilities across CV folds."""
    oof = np.zeros(len(y), dtype=float)
    splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for train_idx, val_idx in splits:
        est = clone(pipe)
        est.fit(X.iloc[train_idx], y[train_idx])
        oof[val_idx] = est.predict_proba(X.iloc[val_idx])[:, 1]
    return oof


def explain_row_drivers(row: pd.Series) -> str:
    """Attach concise human-readable driver tags for an analyst reviewing a queued page."""
    drivers = []
    if pd.notna(row["late_vs_prior_runrate"]) and row["late_vs_prior_runrate"] < 0.75:
        drivers.append(f"late7d_runrate={row['late_vs_prior_runrate']:.2f}x")
    elif pd.notna(row["late_vs_prior_runrate"]) and row["late_vs_prior_runrate"] < 0.90:
        drivers.append(f"cooling_runrate={row['late_vs_prior_runrate']:.2f}x")
    if pd.notna(row["pos_change_last7d_vs_prior"]) and row["pos_change_last7d_vs_prior"] > 0.5:
        drivers.append(f"pos_slip=+{row['pos_change_last7d_vs_prior']:.1f}")
    if pd.notna(row["avg_pos_prior_30d"]) and row["avg_pos_prior_30d"] > 10:
        drivers.append(f"avg_pos={row['avg_pos_prior_30d']:.1f}")
    if pd.notna(row["content_age_days"]) and row["content_age_days"] >= 180:
        drivers.append(f"age={int(row['content_age_days'])}d")
    if pd.notna(row["imp_momentum_pct"]) and row["imp_momentum_pct"] < -0.20:
        drivers.append(f"30d_momentum={row['imp_momentum_pct']:+.0%}")
    return "; ".join(drivers[:4]) if drivers else "multi_signal_risk"


def main() -> None:
    ensure_project_dirs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_PATH)
    y = df["y_fail"].to_numpy()
    groups = df["client_hash_id"].to_numpy()
    X = prepare_matrix(df, ALL_FEATURE_COLS)

    num_cols = [c for c in ALL_FEATURE_COLS if c not in CAT_COLS]
    pipelines = build_pipelines(CAT_COLS, num_cols)
    sgkf = StratifiedGroupKFold(n_splits=5)

    print(f"Dataset: {len(df):,} pages | {df['client_hash_id'].nunique()} clients | Base fail rate: {y.mean():.3%}")

    # 1. Rule baseline (no fitting)
    rule_scores, rule_reasons = rule_baseline_score_and_reasons(df)
    results = [evaluate_oof("Rule Baseline (Frozen)", y, rule_scores, threshold=0.5)]
    oof_preds = {"Rule Baseline (Frozen)": rule_scores}

    # 2. Cross-validated models on identical StratifiedGroupKFold splits
    for name, pipe in pipelines.items():
        print(f"Running 5-fold StratifiedGroupKFold for {name}...", flush=True)
        oof = cross_val_oof(pipe, X, y, sgkf, groups=groups)
        oof_preds[name] = oof
        results.append(evaluate_oof(name, y, oof, threshold=0.5))

    comp_df = pd.DataFrame(results)
    print("\n=== 1. Model Comparison (5-Fold Client-Grouped CV, Out-of-Fold) ===")
    print(comp_df.round(4).to_string(index=False))

    # 3. Leakage & Split Integrity Audit
    print("\n=== 2. Leakage & Generalization Audit (LightGBM) ===")
    skf_random = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_random = cross_val_oof(pipelines["LightGBM"], X, y, skf_random)
    random_auc = roc_auc_score(y, oof_random)
    grouped_auc = comp_df.loc[comp_df["model"] == "LightGBM", "roc_auc"].iloc[0]
    print(f"  Random 5-fold CV ROC-AUC:         {random_auc:.4f}")
    print(f"  Client-Grouped 5-fold CV ROC-AUC: {grouped_auc:.4f}")
    print(f"  Memorization gap (Random - Group): {random_auc - grouped_auc:+.4f}")

    # Snapshot-attribute ablation (drop dim_content fields that could reflect export-date state)
    snapshot_suspects = {"backlinks", "search_volume", "competition", "competition_level", "cpc", "has_keyword_data", "has_backlinks"}
    ablation_cols = [c for c in ALL_FEATURE_COLS if c not in snapshot_suspects]
    ablation_cat = [c for c in CAT_COLS if c in ablation_cols]
    ablation_num = [c for c in ablation_cols if c not in ablation_cat]
    ablation_pipe = build_pipelines(ablation_cat, ablation_num)["LightGBM"]
    oof_ablation = cross_val_oof(ablation_pipe, prepare_matrix(df, ablation_cols), y, sgkf, groups=groups)
    print(f"  Ablation (no snapshot kw/backlinks) ROC-AUC: {roc_auc_score(y, oof_ablation):.4f}")

    # Deliberate leakage test (confirm harness catches label leakage)
    X_leaky = X.copy()
    X_leaky["LEAK_pct_change"] = df["pct_change_target_vs_prior"]
    leaky_pipe = build_pipelines(CAT_COLS, num_cols + ["LEAK_pct_change"])["LightGBM"]
    oof_leaky = cross_val_oof(leaky_pipe, X_leaky, y, sgkf, groups=groups)
    print(f"  Deliberate leakage check ROC-AUC:            {roc_auc_score(y, oof_leaky):.4f} (expected ~1.000)")

    # 4. Feature Importance & Error Analysis on LightGBM
    print("\n=== 3. Top Feature Importances (LightGBM Full-Data Permutation on Last Grouped Fold) ===")
    train_idx, val_idx = list(sgkf.split(X, y, groups))[-1]
    fold_model = clone(pipelines["LightGBM"])
    fold_model.fit(X.iloc[train_idx], y[train_idx])
    perm = permutation_importance(
        fold_model,
        X.iloc[val_idx],
        y[val_idx],
        n_repeats=5,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    imp_df = (
        pd.DataFrame(
            {
                "feature": ALL_FEATURE_COLS,
                "perm_auc_drop": perm.importances_mean,
                "std": perm.importances_std,
            }
        )
        .sort_values("perm_auc_drop", ascending=False)
        .head(15)
    )
    print(imp_df.round(5).to_string(index=False))

    # Error analysis on OOF LightGBM predictions
    lgb_oof = oof_preds["LightGBM"]
    df_err = df[["client_hash_id", "content_hash_id", "imp_prior_30d", "imp_target_30d", "pct_change_target_vs_prior", "late_vs_prior_runrate", "avg_pos_prior_30d", "y_fail"]].copy()
    df_err["p_fail"] = lgb_oof
    df_err["abs_err"] = np.abs(df_err["y_fail"] - df_err["p_fail"])
    print("\n=== 4. Error Analysis (Highest-Confidence Mistakes in OOF) ===")
    print("Top 3 False Positives (predicted high fail prob, actually grew/held):")
    print(df_err[df_err["y_fail"] == 0].sort_values("p_fail", ascending=False).head(3).round(3).to_string(index=False))
    print("\nTop 3 False Negatives (predicted very safe, actually crashed):")
    print(df_err[df_err["y_fail"] == 1].sort_values("p_fail", ascending=True).head(3).round(3).to_string(index=False))

    # Per-client OOF AUC check (on clients with >= 100 rows and both classes)
    client_aucs = []
    for cid, grp in df_err.groupby("client_hash_id"):
        if len(grp) >= 100 and grp["y_fail"].nunique() == 2:
            client_aucs.append(
                {
                    "client_hash_id": cid,
                    "n_pages": len(grp),
                    "fail_rate": grp["y_fail"].mean(),
                    "roc_auc": roc_auc_score(grp["y_fail"], grp["p_fail"]),
                    "p@50": precision_at_k(grp["y_fail"].to_numpy(), grp["p_fail"].to_numpy(), min(50, len(grp))),
                }
            )
    client_auc_df = pd.DataFrame(client_aucs).sort_values("n_pages", ascending=False)
    print("\n=== 5. Per-Client OOF Generalization (Clients with n >= 100) ===")
    print(client_auc_df.round(3).to_string(index=False))
    print(f"Median within-client OOF ROC-AUC: {client_auc_df['roc_auc'].median():.3f}")

    # 5. Fit final LightGBM model on all data + save artifact & SEO Analyst Priority Queue
    final_model = clone(pipelines["LightGBM"])
    final_model.fit(X, y)
    joblib.dump({"model": final_model, "feature_cols": ALL_FEATURE_COLS, "cat_cols": CAT_COLS}, MODELS_DIR / "lgbm_page_decay.joblib")

    # Export OOF-scored analyst queue (honest out-of-fold probabilities!)
    queue_df = df[
        [
            "client_hash_id",
            "content_hash_id",
            "content_type",
            "imp_prior_30d",
            "clicks_prior_30d",
            "avg_pos_prior_30d",
            "late_vs_prior_runrate",
            "pos_change_last7d_vs_prior",
            "imp_momentum_pct",
            "content_age_days",
            "y_fail",
            "imp_target_30d",
            "pct_change_target_vs_prior",
        ]
    ].copy()
    queue_df["p_fail_oof"] = lgb_oof
    queue_df["rule_score"] = rule_scores
    queue_df["rule_reasons"] = rule_reasons
    queue_df["expected_imp_at_risk"] = queue_df["p_fail_oof"] * queue_df["imp_prior_30d"]
    queue_df["top_drivers"] = queue_df.apply(explain_row_drivers, axis=1)

    # Sort by expected impressions at risk (or p_fail_oof for pure risk)
    queue_by_risk = queue_df.sort_values("p_fail_oof", ascending=False)
    queue_by_impact = queue_df.sort_values("expected_imp_at_risk", ascending=False)

    queue_by_risk.head(1000).to_csv(OUTPUTS_DIR / "seo_priority_queue_by_risk.csv", index=False)
    queue_by_impact.head(1000).to_csv(OUTPUTS_DIR / "seo_priority_queue_by_impact.csv", index=False)
    comp_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    summary_json = {
        "n_rows": int(len(df)),
        "n_clients": int(df["client_hash_id"].nunique()),
        "base_fail_rate": float(y.mean()),
        "random_cv_roc_auc_lgbm": float(random_auc),
        "grouped_cv_roc_auc_lgbm": float(grouped_auc),
        "ablation_no_snapshot_roc_auc": float(roc_auc_score(y, oof_ablation)),
        "deliberate_leakage_roc_auc": float(roc_auc_score(y, oof_leaky)),
        "median_within_client_roc_auc": float(client_auc_df["roc_auc"].median()),
        "models": results,
    }
    (OUTPUTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # 6. Plot comparison chart (ROC-AUC + Precision@K)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    plot_models = comp_df[comp_df["model"] != "Dummy (Majority)"]
    axes[0].barh(plot_models["model"], plot_models["roc_auc"], color=["#64748b", "#0ea5e9", "#10b981", "#2563eb"])
    axes[0].axvline(0.5, color="#dc2626", linestyle="--", label="Random (0.50)")
    axes[0].set_xlim(0.45, max(0.85, plot_models["roc_auc"].max() + 0.05))
    axes[0].set_title("Out-of-Fold ROC-AUC (5-Fold Client-Grouped CV)")
    axes[0].set_xlabel("ROC-AUC")
    axes[0].legend()

    ks = [50, 200, 500, 1000]
    for _, row in plot_models.iterrows():
        axes[1].plot(ks, [row[f"p@{k}"] for k in ks], marker="o", label=row["model"])
    axes[1].axhline(y.mean(), color="#dc2626", linestyle="--", label=f"Base rate ({y.mean():.2f})")
    axes[1].set_title("Analyst Queue Precision@K")
    axes[1].set_xlabel("Top-K Pages Reviewed")
    axes[1].set_ylabel("Precision@K (Actual Fail Rate)")
    axes[1].set_ylim(0.4, 1.02)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)
    print("\nSaved comparison CSV, JSON, model artifact, priority queues, and charts to outputs/ & models/.")


if __name__ == "__main__":
    main()
